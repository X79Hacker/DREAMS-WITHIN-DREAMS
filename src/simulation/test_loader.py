
import torch
from torch.utils.data import DataLoader

from dataset.loader import (
    DreamDataset,
    dream_collate
)


def main():

    dataset = DreamDataset(
        split="train",
        horizon=10,
        stride=1
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=dream_collate
    )

    batch = next(iter(loader))

    print("\nDATA LOADER TEST")
    print("=" * 50)

    print("RGB:", batch["rgb"].shape)
    print("Actions:", batch["actions"].shape)
    print("Delta time:", batch["dt"].shape)
    print("Future frames:", len(batch["targets"][0]))

    print("Episode:", batch["episodes"][0])
    print("Start frame:", batch["start_frames"][0])

    target = batch["targets"][0][0]

    print("\nFIRST FUTURE FRAME")

    for key, value in target.items():

        print(key, ":", value.shape)

    torch.cuda.reset_peak_memory_stats()

    rgb = batch["rgb"].to("cuda")
    actions = batch["actions"].to("cuda")
    dt = batch["dt"].to("cuda")

    torch.cuda.synchronize()

    print("\nGPU TEST")
    print("RGB device:", rgb.device)
    print("Action device:", actions.device)
    print("Time device:", dt.device)

    print(
        "Allocated GPU memory (MB):",
        torch.cuda.memory_allocated() / 1024**2
    )

    print(
        "Peak allocated GPU memory (MB):",
        torch.cuda.max_memory_allocated() / 1024**2
    )

    print("\nDATA LOADER TEST PASSED")


if __name__ == "__main__":
    main()
