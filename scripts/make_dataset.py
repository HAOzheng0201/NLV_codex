from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vln_now.config import load_config
from vln_now.data import write_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic semantic VLN dataset.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = write_dataset(
        root=cfg.data.root,
        seed=cfg.seed,
        train_episodes=cfg.data.train_episodes,
        val_episodes=cfg.data.val_episodes,
        test_episodes=cfg.data.test_episodes,
        grid_size=cfg.data.grid_size,
        obstacle_prob=cfg.data.obstacle_prob,
        min_path_len=cfg.data.min_path_len,
        max_path_len=cfg.data.max_path_len,
    )
    print("Generated dataset:")
    for split, path in paths.items():
        print(f"  {split}: {Path(path).as_posix()}")


if __name__ == "__main__":
    main()
