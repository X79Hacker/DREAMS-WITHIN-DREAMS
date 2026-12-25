

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from torch.utils.data import (
    DataLoader,
    Dataset
)

from tqdm import tqdm

from dataset.loader import DreamDataset
from models.fourier_dream import FourierDream
from models.scaled_fourier_dream import (
    ScaledFourierDream
)
from losses.fourier_loss import FourierLoss


ROOT = Path(__file__).resolve().parent

DATA = ROOT / "processed_data" / "native_v1"

DEVICE = torch.device("cuda")

SEED = 42
HORIZON = 10
LR = 3e-4


def seed_everything():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


class PilotDataset(Dataset):

    def __init__(self, split, limit):

        self.base = DreamDataset(
            split=split,
            horizon=HORIZON,
            stride=1
        )

        self.groups = {}
        self.offsets = {}
        self.closed = {}

        for name in self.base.episodes:

            folder = DATA / name

            offsets = np.load(
                folder / "global_offsets.npy"
            )

            self.offsets[name] = offsets

            geometry = pd.read_csv(
                folder / "global_geometry.csv",
                dtype={"closed": str}
            )

            labels = (
                geometry["closed"]
                .str.strip()
                .str.lower()
                .map({
                    "true": 1,
                    "false": 0,
                    "1": 1,
                    "0": 0
                })
            )

            if labels.isna().any():
                raise ValueError(
                    f"Invalid labels: {name}"
                )

            self.closed[name] = labels.to_numpy(
                dtype=np.float32
            )

            self.groups[name] = []

        # Use windows with available initial
        # geometry and at least one future target.
        for index, (name, start) in enumerate(
            self.base.samples
        ):

            offsets = self.offsets[name]

            counts = np.diff(offsets)

            if counts[start] == 0:
                continue

            if counts[
                start+1:start+HORIZON+1
            ].sum() == 0:
                continue

            self.groups[name].append(index)

        rng = random.Random(SEED)

        names = list(self.groups)

        rng.shuffle(names)

        for indices in self.groups.values():
            rng.shuffle(indices)

        # Round-robin episode-balanced sampling.
        selected = []

        while len(selected) < limit:

            added = False

            for name in names:

                if self.groups[name]:

                    selected.append(
                        self.groups[name].pop()
                    )

                    added = True

                if len(selected) >= limit:
                    break

            if not added:
                break

        self.indices = selected

        if not self.indices:
            raise RuntimeError("No usable windows")

        used_episodes = {
            self.base.samples[i][0]
            for i in self.indices
        }

        print(
            f"{split}: {len(self.indices)} windows "
            f"from {len(used_episodes)} episodes"
        )


    def __len__(self):

        return len(self.indices)


    def __getitem__(self, index):

        sample = self.base[self.indices[index]]

        name = sample["episode"]
        start = sample["start_frame"]

        offsets = self.offsets[name]

        targets = []

        for t, frame in enumerate(
            sample["targets"]
        ):

            frame_index = start + t + 1

            a, b = offsets[
                frame_index:frame_index+2
            ]

            targets.append({
                "global_fourier":
                    frame["global_fourier"],

                "global_closed":
                    torch.from_numpy(
                        self.closed[name][a:b].copy()
                    )
            })

        # Initial geometry is retained exclusively
        # for the persistence evaluation baseline.
        coeff = np.load(
            DATA / name / "global_fourier.npy",
            mmap_mode="r"
        )

        a, b = offsets[start:start+2]

        initial_geometry = torch.from_numpy(
            coeff[a:b].copy()
        ).float()

        return {
            "rgb": sample["inputs"]["rgb"],
            "actions": sample["inputs"]["actions"],
            "dt": sample["inputs"]["dt"],
            "targets": targets,
            "initial_geometry": initial_geometry,
            "episode": name,
            "start_frame": start
        }


def collate(batch):

    return {
        "rgb": torch.stack([
            s["rgb"] for s in batch
        ]),

        "actions": torch.stack([
            s["actions"] for s in batch
        ]),

        "dt": torch.stack([
            s["dt"] for s in batch
        ]),

        "targets": [
            s["targets"] for s in batch
        ],

        "initial_geometry": [
            s["initial_geometry"] for s in batch
        ],

        "episodes": [
            s["episode"] for s in batch
        ]
    }


def determine_slots(dataset):

    maximum = max(
        int(np.diff(offsets).max())
        for offsets in dataset.offsets.values()
    )

    return max(
        8,
        ((maximum + 7) // 8) * 8 + 8
    )


def model_inputs(batch):

    return (
        batch["rgb"].to(DEVICE),
        batch["actions"].to(DEVICE),
        batch["dt"].to(DEVICE)
    )


def chamfer_pixels(pred, truth):

    # Both input point sets use pixel coordinates.
    if len(pred) == 0:

        # Explicit maximum-distance penalty
        # for missing predictions.
        return float(np.hypot(1920, 1080))

    distance = torch.cdist(
        pred.float(),
        truth.float()
    ).square()

    error = (
        distance.min(dim=1).values.mean()
        + distance.min(dim=0).values.mean()
    ) / 2.0

    return error.sqrt().item()


@torch.no_grad()
def evaluate(model, criterion, loader):

    model.eval()

    model_errors = []
    persistence_errors = []
    count_errors = []

    step10_errors = []
    step10_persistence = []

    skipped = 0
    capacity_exceeded = 0

    for batch in loader:

        prediction = model(
            *model_inputs(batch)
        )

        for b, sequence in enumerate(
            batch["targets"]
        ):

            initial = (
                batch["initial_geometry"][b]
                .to(DEVICE).float() / 1920.0
            )

            persistent_points = (
                criterion.reconstruct(initial)
                * 1920.0
            ).reshape(-1, 2)

            for t, frame in enumerate(sequence):

                actual = (
                    frame["global_fourier"]
                    .to(DEVICE).float() / 1920.0
                )

                if len(actual) == 0:

                    skipped += 1
                    continue

                if len(actual) > model.slots:

                    capacity_exceeded += 1

                active = (
                    prediction["presence"][b, t]
                    .sigmoid() >= 0.5
                )

                pred = prediction[
                    "coefficients"
                ][b, t][active]

                true_points = (
                    criterion.reconstruct(actual)
                    * 1920.0
                ).reshape(-1, 2)

                pred_points = (
                    criterion.reconstruct(pred)
                    * 1920.0
                ).reshape(-1, 2)

                error = chamfer_pixels(
                    pred_points,
                    true_points
                )

                persistence = chamfer_pixels(
                    persistent_points,
                    true_points
                )

                model_errors.append(error)

                persistence_errors.append(
                    persistence
                )

                count_errors.append(
                    abs(len(pred) - len(actual))
                )

                if t == HORIZON - 1:

                    step10_errors.append(error)

                    step10_persistence.append(
                        persistence
                    )

    if not model_errors:

        raise RuntimeError(
            "No validation targets"
        )

    return {
        "shape_error_px":
            float(np.mean(model_errors)),

        "persistence_error_px":
            float(np.mean(persistence_errors)),

        "count_mae":
            float(np.mean(count_errors)),

        "step10_error_px":
            float(np.mean(step10_errors))
            if step10_errors else None,

        "step10_persistence_px":
            float(np.mean(step10_persistence))
            if step10_persistence else None,

        "evaluated_frames": len(model_errors),

        "skipped_empty_frames": skipped,

        "capacity_exceeded_frames":
            capacity_exceeded
    }


@torch.no_grad()
def visualize(
    model,
    criterion,
    validation,
    output
):

    sample = validation[0]

    model.eval()

    prediction = model(
        sample["rgb"].unsqueeze(0).to(DEVICE),
        sample["actions"].unsqueeze(0).to(DEVICE),
        sample["dt"].unsqueeze(0).to(DEVICE)
    )

    fig, axes = plt.subplots(
        3, 3,
        figsize=(16, 11),
        layout="constrained"
    )

    initial = (
        sample["initial_geometry"]
        .to(DEVICE).float() / 1920.0
    )

    for col, t in enumerate([0, 4, 9]):

        truth = (
            sample["targets"][t]["global_fourier"]
            .to(DEVICE).float() / 1920.0
        )

        active = (
            prediction["presence"][0, t]
            .sigmoid() >= 0.5
        )

        pred = prediction[
            "coefficients"
        ][0, t][active]

        for row, coeff, label in [
            (0, truth, "Ground truth"),
            (1, initial, "Persistence"),
            (2, pred, "Dream")
        ]:

            points = (
                criterion.reconstruct(coeff)
                * 1920.0
            ).cpu().numpy()

            ax = axes[row, col]

            for curve in points:

                ax.plot(
                    curve[:, 0],
                    curve[:, 1],
                    color="black",
                    linewidth=1
                )

            ax.set_title(
                f"{label} | Step {t+1} "
                f"| {len(points)} contours"
            )

            ax.set_aspect(
                "equal", adjustable="box"
            )

            ax.set_xlim(0, 1920)
            ax.set_ylim(1080, 0)
            ax.set_autoscale_on(False)

    fig.suptitle(
        "DWD - Unseen Validation Episode\n"
        + sample["episode"]
    )

    fig.savefig(output, dpi=160)

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--windows", type=int, default=100
    )

    parser.add_argument(
        "--val-windows", type=int, default=44
    )

    parser.add_argument(
        "--epochs", type=int, default=20
    )

    parser.add_argument(
        "--batch-size", type=int, default=4
    )

    parser.add_argument(
        "--scaling",
        choices=["measured", "original"],
        default="measured"
    )

    args = parser.parse_args()

    seed_everything()

    train = PilotDataset(
        "train",
        args.windows
    )

    validation = PilotDataset(
        "validation",
        args.val_windows
    )

    train_loader = DataLoader(
        train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
        pin_memory=True
    )

    val_loader = DataLoader(
        validation,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )

    slots = determine_slots(train)

    model_class = (
        ScaledFourierDream
        if args.scaling == "measured"
        else FourierDream
    )

    model = model_class(
        slots=slots,
        latent_dim=128,
        order=100
    ).to(DEVICE)

    criterion = FourierLoss(
        order=100,
        samples=256
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR
    )

    scaler = torch.amp.GradScaler("cuda")

    run_name = (
        f"dwd_pilot_{args.scaling}"
        f"_{args.windows}w"
    )

    results = ROOT / "results" / run_name
    results.mkdir(parents=True, exist_ok=True)

    checkpoint = (
        ROOT / "checkpoints"
        / f"{run_name}_best.pt"
    )

    history = []
    best_error = float("inf")

    print("\nMULTI-EPISODE FOURIER TRAINING")
    print("=" * 60)

    print("Training windows:", len(train))
    print("Validation windows:", len(validation))
    print("Fourier scaling:", args.scaling)
    print("Prediction slots:", slots)
    print("Batch size:", args.batch_size)

    print("Parameters:", sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    ))

    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):

        model.train()

        losses = []

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{args.epochs}"
        )

        for batch in progress:

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                prediction = model(
                    *model_inputs(batch)
                )

            loss, stats = criterion(
                prediction,
                batch["targets"]
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite training loss"
                )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()

            losses.append(loss.item())

            progress.set_postfix(
                loss=f"{loss.item():.5f}"
            )

        metrics = evaluate(
            model,
            criterion,
            val_loader
        )

        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            **metrics
        }

        history.append(record)

        print(
            f"\nEpoch {epoch:02d} "
            f"| Train loss: "
            f"{record['train_loss']:.6f} "
            f"| Val shape: "
            f"{metrics['shape_error_px']:.2f} px "
            f"| Persistence: "
            f"{metrics['persistence_error_px']:.2f} px "
            f"| Count MAE: "
            f"{metrics['count_mae']:.3f}"
        )

        if metrics["shape_error_px"] < best_error:

            best_error = metrics[
                "shape_error_px"
            ]

            torch.save({
                "model": model.state_dict(),
                "slots": slots,
                "order": 100,
                "latent_dim": 128,
                "scaling": args.scaling,
                "epoch": epoch,
                "metrics": metrics,
                "optimizer": optimizer.state_dict()
            }, checkpoint)

            visualize(
                model,
                criterion,
                validation,
                results / "best_prediction.png"
            )

            print("New best checkpoint saved")

        (results / "history.json").write_text(
            json.dumps(
                history,
                indent=2,
                allow_nan=False
            ),
            encoding="utf-8"
        )

    epochs = [r["epoch"] for r in history]

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5)
    )

    axes[0].plot(
        epochs,
        [r["train_loss"] for r in history]
    )

    axes[0].set_title("Training loss")
    axes[0].set_xlabel("Epoch")

    axes[1].plot(
        epochs,
        [r["shape_error_px"] for r in history],
        label="Dream model"
    )

    axes[1].plot(
        epochs,
        [
            r["persistence_error_px"]
            for r in history
        ],
        label="Persistence"
    )

    axes[1].set_title("Validation shape error")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Pixels")
    axes[1].legend()

    fig.tight_layout()

    fig.savefig(
        results / "learning_curves.png",
        dpi=160
    )

    plt.close(fig)

    print("\nPILOT TRAINING COMPLETE")
    print("=" * 60)

    print("Best validation shape error:", best_error)

    print(
        "Persistence error:",
        history[-1]["persistence_error_px"]
    )

    print(
        "Peak allocated GPU memory (MiB):",
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    print("Checkpoint:", checkpoint)
    print("Results:", results)


if __name__ == "__main__":

    main()
