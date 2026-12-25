
import json
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from dataset.loader import DreamDataset
from models.baseline import DreamBaseline


DEVICE = torch.device("cuda")

STEPS = 200
LEARNING_RATE = 3e-4

ROOT = Path(__file__).resolve().parent


def create_target(sample):

    columns = sample["local_columns"]

    x_index = columns.index("x0_px")
    y_index = columns.index("y0_px")

    maps = []

    for frame in sample["targets"]:

        geometry = frame["local_geometry"]

        occupancy = torch.zeros(
            16, 16,
            dtype=torch.float32
        )

        if len(geometry):

            x = geometry[:, x_index]
            y = geometry[:, y_index]

            if not torch.isfinite(x).all():
                raise ValueError("Invalid patch X")

            if not torch.isfinite(y).all():
                raise ValueError("Invalid patch Y")

            col = torch.round(
                x * 16 / 1920
            ).long()

            row = torch.round(
                y * 16 / 1080
            ).long()

            valid = (
                (row >= 0)
                & (row < 16)
                & (col >= 0)
                & (col < 16)
            )

            if not valid.all():
                raise ValueError(
                    "Invalid patch position"
                )

            occupancy[row, col] = 1.0

        maps.append(occupancy)

    return torch.stack(maps).unsqueeze(0)


def main():

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    dataset = DreamDataset(
        split="train",
        horizon=10,
        stride=1
    )

    sample = dataset[0]

    rgb = sample["inputs"]["rgb"]
    rgb = rgb.unsqueeze(0).to(DEVICE)

    actions = sample["inputs"]["actions"]
    actions = actions.unsqueeze(0).to(DEVICE)

    dt = sample["inputs"]["dt"]
    dt = dt.unsqueeze(0).to(DEVICE)

    target = create_target(sample).to(DEVICE)

    model = DreamBaseline(
        latent_dim=128
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    positive = target.sum().item()
    negative = target.numel() - positive

    if positive == 0:
        raise ValueError("Empty occupancy target")

    weight = min(
        negative / positive,
        30.0
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            weight, device=DEVICE
        )
    )

    scaler = torch.amp.GradScaler("cuda")

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nDWD BASELINE - FIRST TRAINING")
    print("=" * 60)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Parameters:", parameters)
    print("RGB:", rgb.shape)
    print("Actions:", actions.shape)
    print("Target:", target.shape)
    print("Positive patches:", positive)

    history = []

    torch.cuda.reset_peak_memory_stats()

    model.train()

    for step in range(STEPS):

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            prediction = model(
                rgb, actions, dt
            )

            loss = criterion(
                prediction, target
            )

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()

        history.append(loss.item())

        if step == 0 or (step + 1) % 10 == 0:

            with torch.no_grad():

                binary = prediction.sigmoid() >= 0.5

                truth = target.bool()

                intersection = (
                    binary & truth
                ).sum().item()

                union = (
                    binary | truth
                ).sum().item()

                iou = intersection / max(union, 1)

            print(
                f"Step {step + 1:03d}/{STEPS} "
                f"| Loss: {loss.item():.6f} "
                f"| IoU: {iou:.4f}"
            )

    model.eval()

    with torch.no_grad():

        prediction = model(
            rgb, actions, dt
        ).sigmoid()

    checkpoints = ROOT / "checkpoints"
    results = ROOT / "results"

    checkpoints.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)

    torch.save(
        model.state_dict(),
        checkpoints / "dwd_baseline_debug.pt"
    )

    (results / "debug_loss.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8"
    )

    print("\nTRAINING SUMMARY")
    print("=" * 60)

    print("Initial loss:", history[0])
    print("Final loss:", history[-1])

    print(
        "Peak GPU memory (MiB):",
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    plt.figure(figsize=(10, 5))

    plt.plot(history)

    plt.xlabel("Optimization step")
    plt.ylabel("Weighted BCE loss")
    plt.title("DWD - Single Window Training")
    plt.grid(alpha=0.3)

    plt.savefig(
        results / "debug_loss.png",
        dpi=160
    )

    plt.close()

    fig, axes = plt.subplots(
        2, 10,
        figsize=(20, 5)
    )

    truth = target[0].cpu().numpy()
    pred = prediction[0].cpu().numpy()

    for t in range(10):

        axes[0, t].imshow(
            truth[t],
            cmap="gray_r",
            vmin=0, vmax=1
        )

        axes[1, t].imshow(
            pred[t],
            cmap="gray_r",
            vmin=0, vmax=1
        )

        axes[0, t].set_title(
            f"Step {t+1}"
        )

        axes[0, t].axis("off")
        axes[1, t].axis("off")

    axes[0, 0].set_ylabel("Ground truth")
    axes[1, 0].set_ylabel("Dream prediction")

    fig.suptitle(
        "Dreams Within Dream - First Prediction"
    )

    plt.tight_layout()

    plt.savefig(
        results / "debug_prediction.png",
        dpi=160
    )

    print("Checkpoint and figures saved.")

    plt.show()


if __name__ == "__main__":
    main()
