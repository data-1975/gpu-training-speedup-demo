import time
import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def create_dataloader(
    n_samples: int = 50_000,
    n_features: int = 100,
    batch_size: int = 512,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """
    Create a synthetic binary classification dataset and wrap it in a DataLoader.
    """
    # synthetic data on CPU
    X = torch.randn(n_samples, n_features)
    y = torch.randint(0, 2, (n_samples,))

    dataset = TensorDataset(X, y)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return loader


class SimpleNet(nn.Module):
    def __init__(self, n_features: int = 100, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x):
        return self.net(x)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
) -> float:
    """
    Train for a single epoch and return average loss.
    """
    model.train()
    running_loss = 0.0
    n_samples = 0

    for X, y in dataloader:
        # move batch to device
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(X)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = X.size(0)
        running_loss += loss.item() * batch_size
        n_samples += batch_size

    return running_loss / max(n_samples, 1)


def run_experiment(
    device: torch.device,
    epochs: int = 3,
    batch_size: int = 512,
    num_workers: int = 4,
    pin_memory: bool = True,
    n_samples: int = 50_000,
    n_features: int = 100,
) -> dict:
    """
    Train a simple network on the chosen device and return timing statistics.
    """
    dataloader = create_dataloader(
        n_samples=n_samples,
        n_features=n_features,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = SimpleNet(n_features=n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    total_start = time.perf_counter()
    total_samples = 0

    print(f"\n=== Training on {device.type} ===")
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        avg_loss = train_one_epoch(model, dataloader, device, optimizer, loss_fn)
        epoch_time = time.perf_counter() - epoch_start
        total_samples += n_samples

        samples_per_sec = n_samples / epoch_time
        print(
            f"Epoch {epoch}/{epochs} - {n_samples} samples - "
            f"loss: {avg_loss:.4f} - {epoch_time:.2f} sec - "
            f"{samples_per_sec:.1f} samples/sec"
        )

    total_time = time.perf_counter() - total_start
    overall_throughput = total_samples / total_time

    print(
        f"[{device.type.upper()}] Total time: {total_time:.2f} sec "
        f"- {overall_throughput:.1f} samples/sec"
    )

    return {
        "device": device.type,
        "total_time": total_time,
        "throughput": overall_throughput,
        "epochs": epochs,
        "samples": total_samples,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare CPU vs GPU training speed in PyTorch."
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--n_samples", type=int, default=50_000)
    parser.add_argument("--n_features", type=int, default=100)

    args = parser.parse_args()

    results = []

    # Always run on CPU
    cpu_device = torch.device("cpu")
    results.append(
        run_experiment(
            device=cpu_device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            n_samples=args.n_samples,
            n_features=args.n_features,
            pin_memory=False,  # pin_memory only affects GPU transfers
        )
    )

    # Run on GPU if available
    if torch.cuda.is_available():
        gpu_device = torch.device("cuda")
        results.append(
            run_experiment(
                device=gpu_device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                n_samples=args.n_samples,
                n_features=args.n_features,
                pin_memory=True,
            )
        )
    else:
        print("\nNo CUDA device available. Skipping GPU run.")

    # Compare if both runs are available
    if len(results) == 2:
        cpu_res = next(r for r in results if r["device"] == "cpu")
        gpu_res = next(r for r in results if r["device"] == "cuda")

        speedup = cpu_res["total_time"] / gpu_res["total_time"]
        print(
            f"\nSpeedup (CPU -> GPU): {speedup:.2f}× "
            f"({cpu_res['throughput']:.1f} -> {gpu_res['throughput']:.1f} samples/sec)"
        )


if __name__ == "__main__":
    main()
