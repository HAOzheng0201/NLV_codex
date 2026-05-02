from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - convenience fallback for minimal envs
    tqdm = lambda iterable, **_: iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vln_now.actions import Action
from vln_now.config import load_config
from vln_now.env import VLNEnv
from vln_now.metrics import EpisodeResult, compute_spl, manhattan, summarize
from vln_now.planners import SemanticMapPolicy, ShortestPathOracle
from vln_now.tokenizer import Vocabulary
from vln_now.utils import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a VLN policy.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--split", default=None, choices=["train", "val", "test"])
    parser.add_argument("--policy", default="map", choices=["map", "oracle", "bc"])
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path for --policy bc.")
    return parser.parse_args()


def resolve_device(name: str):
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_bc_policy(path: str | Path, device) -> tuple[Any, Vocabulary, int]:
    import torch

    from vln_now.models import BCPolicy

    checkpoint = torch.load(path, map_location=device)
    vocab = Vocabulary.from_dict(checkpoint["vocab"])
    model_config = checkpoint["model_config"]
    model = BCPolicy(vocab_size=len(vocab.token_to_id), **model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, vocab, int(checkpoint["view_size"])


def rollout(
    episode: dict,
    policy_name: str,
    max_steps: int,
    view_size: int,
    success_radius: int,
    model: Any | None = None,
    vocab: Vocabulary | None = None,
    device: Any | None = None,
) -> EpisodeResult:
    env = VLNEnv(episode, view_size=view_size, success_radius=success_radius)
    obs = env.reset()
    if policy_name == "oracle":
        policy = ShortestPathOracle()
    elif policy_name == "map":
        policy = SemanticMapPolicy()
    else:
        policy = None
    oracle_distance = manhattan(env.position, env.goal)
    for _ in range(max_steps):
        oracle_distance = min(oracle_distance, manhattan(env.position, env.goal))
        if policy_name == "bc":
            assert model is not None and vocab is not None and device is not None
            action = model.act(obs, vocab, device)
        else:
            assert policy is not None
            action = int(policy.act(env))
        step = env.step(action)
        obs = step.observation
        if step.done:
            break
    final_distance = manhattan(env.position, env.goal)
    success = final_distance <= success_radius and (
        env.action_history and env.action_history[-1] == int(Action.STOP)
    )
    path_length = max(len(env.trajectory) - 1, 0)
    return EpisodeResult(
        success=success,
        path_length=path_length,
        oracle_distance=oracle_distance,
        final_distance=final_distance,
        spl=compute_spl(success, episode["shortest_path_len"], path_length),
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    split = args.split or cfg.eval.split
    path = Path(cfg.data.root) / f"{split}.jsonl"
    episodes = read_jsonl(path)
    device = None
    model = None
    vocab = None
    view_size = cfg.data.view_size
    if args.policy == "bc":
        device = resolve_device(cfg.train.device)
        checkpoint = args.checkpoint or cfg.train.save_path
        model, vocab, view_size = load_bc_policy(checkpoint, device)
    results = [
        rollout(
            episode=episode,
            policy_name=args.policy,
            max_steps=cfg.eval.max_steps,
            view_size=view_size,
            success_radius=cfg.eval.success_radius,
            model=model,
            vocab=vocab,
            device=device,
        )
        for episode in tqdm(episodes)
    ]
    summary = summarize(results)
    print(f"policy={args.policy} split={split} episodes={len(episodes)}")
    for key, value in summary.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
