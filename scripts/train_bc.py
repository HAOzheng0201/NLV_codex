from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - convenience fallback for minimal envs
    tqdm = lambda iterable, **_: iterable

from vln_now.config import load_config
from vln_now.dataset import VLNStepDataset, collate_steps
from vln_now.models import BCPolicy
from vln_now.tokenizer import Vocabulary
from vln_now.utils import ensure_parent, read_jsonl, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a behavior cloning VLN policy.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--train", default=None, help="Optional train jsonl override.")
    parser.add_argument("--val", default=None, help="Optional val jsonl override.")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def run_epoch(
    model: BCPolicy,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    grad_clip: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    for batch in tqdm(loader, leave=False):
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(batch["rgb"], batch["tokens"], batch["lengths"], batch["heading"])
        loss = criterion(logits, batch["action"])
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total_loss += float(loss.item()) * batch["action"].numel()
        total_correct += int((logits.argmax(dim=-1) == batch["action"]).sum().item())
        total_items += int(batch["action"].numel())
    return {
        "loss": total_loss / max(total_items, 1),
        "accuracy": total_correct / max(total_items, 1),
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    train_path = Path(args.train or Path(cfg.data.root) / "train.jsonl")
    val_path = Path(args.val or Path(cfg.data.root) / "val.jsonl")
    train_episodes = read_jsonl(train_path)
    val_episodes = read_jsonl(val_path)
    vocab = Vocabulary.build(
        (episode["instruction"] for episode in train_episodes),
        min_freq=cfg.model.vocab_min_freq,
    )
    train_data = VLNStepDataset(train_episodes, vocab, cfg.data.view_size)
    val_data = VLNStepDataset(val_episodes, vocab, cfg.data.view_size)
    train_loader = DataLoader(
        train_data,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_steps(batch, vocab.pad_id),
    )
    val_loader = DataLoader(
        val_data,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_steps(batch, vocab.pad_id),
    )
    device = resolve_device(cfg.train.device)
    model = BCPolicy(
        vocab_size=len(vocab.token_to_id),
        embedding_dim=cfg.model.embedding_dim,
        hidden_dim=cfg.model.hidden_dim,
        visual_dim=cfg.model.visual_dim,
        dropout=cfg.model.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)
    best_val = -1.0
    save_path = Path(cfg.train.save_path)
    ensure_parent(save_path)
    for epoch in range(1, cfg.train.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, cfg.train.grad_clip)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, None, device, cfg.train.grad_clip)
        print(
            f"epoch={epoch:02d} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.3f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.3f}"
        )
        if val_metrics["accuracy"] > best_val:
            best_val = val_metrics["accuracy"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocab": vocab.to_dict(),
                    "model_config": {
                        "embedding_dim": cfg.model.embedding_dim,
                        "hidden_dim": cfg.model.hidden_dim,
                        "visual_dim": cfg.model.visual_dim,
                        "dropout": cfg.model.dropout,
                    },
                    "view_size": cfg.data.view_size,
                },
                save_path,
            )
            print(f"saved checkpoint: {save_path.as_posix()}")


if __name__ == "__main__":
    main()
