
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from dataset.loader import DreamDataset
from models.fourier_dream import FourierDream
from losses.phase_fourier_loss import PhaseFourierLoss


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "processed_data" / "native_v1"

DEVICE = torch.device("cuda")

STEPS = 300
LR = 3e-4


def determine_slots(dataset):

    maximum = 0

    for name in dataset.episodes:

        offsets = np.load(
            DATA / name / "global_offsets.npy"
        )

        maximum = max(
            maximum,
            int(np.diff(offsets).max())
        )

    # Round up to a multiple of eight,
    # with additional capacity.
    slots = max(
        8,
        ((maximum + 7) // 8) * 8 + 8
    )

    return maximum, slots


def add_closed_labels(sample):

    folder = DATA / sample["episode"]

    geometry = pd.read_csv(
        folder / "global_geometry.csv",
        dtype={"closed": str}
    )

    offsets = np.load(
        folder / "global_offsets.npy"
    )

    start = sample["start_frame"]

    for t, frame in enumerate(
        sample["targets"]
    ):

        index = start + t + 1

        a, b = offsets[index:index+2]

        labels = geometry.iloc[a:b][
            "closed"
        ].str.strip().str.lower()

        mapped = labels.map({
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0
        })

        if mapped.isna().any():
            raise ValueError(
                "Unknown closed contour label"
            )

        frame["global_closed"] = (
            torch.tensor(
                mapped.to_numpy(),
                dtype=torch.float32
            )
        )


def visualize(
    sample,
    prediction,
    criterion
):

    steps = [0, 4, 9]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 8),
        layout="constrained"
    )

    for col, t in enumerate(steps):

        frame = sample["targets"][t]

        truth = frame[
            "global_fourier"
        ].to(DEVICE).float() / 1920.0

        with torch.no_grad():

            actual_points = (
                criterion.reconstruct(truth)
                * 1920.0
            ).cpu().numpy()

            probability = prediction[
                "presence"
            ][0, t].sigmoid()

            active = probability >= 0.5

            pred_coeff = prediction[
                "coefficients"
            ][0, t][active]

            predicted_points = (
                criterion.reconstruct(
                    pred_coeff
                ) * 1920.0
            ).cpu().numpy()

        for contour in actual_points:

            axes[0, col].plot(
                contour[:, 0],
                contour[:, 1],
                color="black",
                linewidth=1.2
            )

        for contour in predicted_points:

            axes[1, col].plot(
                contour[:, 0],
                contour[:, 1],
                color="black",
                linewidth=1.2
            )

        axes[0, col].set_title(
            f"Truth | Step {t+1} "
            f"| {len(actual_points)} contours"
        )

        axes[1, col].set_title(
            f"Dream | Step {t+1} "
            f"| {len(predicted_points)} contours"
        )

    for ax in axes.flat:

        ax.set_xlim(0, 1920)
        ax.set_ylim(1080, 0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(0, 1920)
        ax.set_ylim(1080, 0)
        ax.set_autoscale_on(False)
        ax.set_facecolor("white")

    fig.suptitle(
        "DWD-03 - Phase Aligned Fourier Dreams"
    )

    path = ROOT / "results" / (
        "phase_debug_prediction.png"
    )

    fig.savefig(path, dpi=180)

    print("Prediction saved:", path)

    plt.show()


def main():

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    dataset = DreamDataset(
        split="train",
        horizon=10,
        stride=1
    )

    maximum, slots = determine_slots(dataset)

    sample = dataset[0]

    add_closed_labels(sample)

    rgb = sample["inputs"][
        "rgb"
    ].unsqueeze(0).to(DEVICE)

    actions = sample["inputs"][
        "actions"
    ].unsqueeze(0).to(DEVICE)

    dt = sample["inputs"][
        "dt"
    ].unsqueeze(0).to(DEVICE)

    targets = [sample["targets"]]

    model = FourierDream(
        slots=slots,
        latent_dim=128,
        order=100
    ).to(DEVICE)

    criterion = PhaseFourierLoss(
        order=100,
        samples=256
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR
    )

    scaler = torch.amp.GradScaler("cuda")

    history = []

    print("\nDWD-02 FOURIER TRAINING")
    print("=" * 60)
    print("Training contour maximum:", maximum)
    print("Prediction slots:", slots)
    print("Global harmonic order:", 100)
    print("RGB:", rgb.shape)

    print("Actual future contour counts:", [
        len(frame["global_fourier"])
        for frame in sample["targets"]
    ])

    print("Parameters:", sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    ))

    torch.cuda.reset_peak_memory_stats()

    model.train()

    for step in range(STEPS):

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            prediction = model(
                rgb, actions, dt
            )

        # Keep Fourier reconstruction and
        # geometric losses in float32.
        loss, stats = criterion(
            prediction,
            targets
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite Fourier loss"
            )

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()

        history.append({
            "step": step + 1,
            "total": loss.item(),
            **stats
        })

        if step == 0 or (step+1) % 10 == 0:

            print(
                f"Step {step+1:03d}/{STEPS} "
                f"| Total: {loss.item():.6f} "
                f"| Presence: {stats['presence']:.5f} "
                f"| Centre: {stats['centre']:.5f} "
                f"| Shape: {stats['shape']:.6f} "
                f"| Closed: {stats['closed']:.5f}"
            )

    model.eval()

    with torch.no_grad():

        prediction = model(
            rgb, actions, dt
        )

    torch.save({
        "model": model.state_dict(),
        "slots": slots,
        "order": 100,
        "latent_dim": 128
    }, ROOT / "checkpoints" / (
        "dwd_phase_debug.pt"
    ))

    (ROOT / "results" /
     "phase_debug_loss.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8"
    )

    print("\nFOURIER TRAINING SUMMARY")
    print("=" * 60)

    print("Initial loss:", history[0]["total"])
    print("Final loss:", history[-1]["total"])

    print("Peak GPU memory (MiB):",
          torch.cuda.max_memory_allocated()
          / 1024**2)

    print("Predicted contour counts:", (
        prediction["presence"].sigmoid() >= 0.5
    ).sum(dim=-1).cpu().tolist())

    visualize(
        sample,
        prediction,
        criterion
    )


if __name__ == "__main__":
    main()

