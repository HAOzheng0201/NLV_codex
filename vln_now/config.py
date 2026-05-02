from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    root: str = "data/synthetic_vln"
    train_episodes: int = 800
    val_episodes: int = 120
    test_episodes: int = 120
    grid_size: int = 12
    obstacle_prob: float = 0.16
    max_path_len: int = 24
    min_path_len: int = 5
    view_size: int = 5


@dataclass
class ModelConfig:
    vocab_min_freq: int = 1
    embedding_dim: int = 96
    hidden_dim: int = 128
    visual_dim: int = 96
    dropout: float = 0.1


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 64
    lr: float = 1e-3
    grad_clip: float = 1.0
    device: str = "auto"
    save_path: str = "checkpoints/bc_policy.pt"


@dataclass
class EvalConfig:
    split: str = "val"
    max_steps: int = 30
    success_radius: int = 0


@dataclass
class Config:
    seed: int = 7
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def _merge_dataclass(instance: Any, values: dict[str, Any]) -> Any:
    for key, value in values.items():
        current = getattr(instance, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _merge_dataclass(current, value)
        else:
            setattr(instance, key, value)
    return instance


def load_config(path: str | Path) -> Config:
    config = Config()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return _merge_dataclass(config, values)
