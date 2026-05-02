from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vln_now.actions import NAME_TO_ACTION
from vln_now.config import load_config
from vln_now.env import VLNEnv
from vln_now.render import save_map
from vln_now.utils import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render one synthetic VLN episode.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--out", default="outputs/demo_episode.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    episodes = read_jsonl(Path(cfg.data.root) / f"{args.split}.jsonl")
    episode = episodes[args.index]
    env = VLNEnv(episode, view_size=cfg.data.view_size)
    env.reset()
    for action_name in episode["teacher_actions"]:
        env.step(NAME_TO_ACTION[action_name])
    save_map(
        args.out,
        episode["grid"],
        trajectory=env.trajectory,
        agent=env.position,
        heading=env.heading,
        goal=tuple(episode["goal"]),
    )
    print(f"episode_id: {episode['episode_id']}")
    print(f"instruction: {episode['instruction']}")
    print(f"target: {episode['target']}")
    print(f"rendered: {Path(args.out).as_posix()}")


if __name__ == "__main__":
    main()
