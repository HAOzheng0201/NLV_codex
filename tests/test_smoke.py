from __future__ import annotations

import random

import pytest

from vln_now.actions import Action
from vln_now.data import generate_episode
from vln_now.env import VLNEnv
from vln_now.planners import SemanticMapPolicy
from vln_now.tokenizer import Vocabulary


def test_generated_episode_can_be_followed() -> None:
    episode = generate_episode(
        "unit-000",
        size=10,
        obstacle_prob=0.12,
        min_path_len=4,
        max_path_len=16,
        rng=random.Random(3),
    )
    env = VLNEnv(episode, view_size=5)
    env.reset()
    for action_name in episode["teacher_actions"]:
        action = {"forward": 0, "turn_left": 1, "turn_right": 2, "stop": 3}[action_name]
        output = env.step(action)
    assert output.info["success"]


def test_semantic_map_policy_succeeds() -> None:
    episode = generate_episode(
        "unit-001",
        size=10,
        obstacle_prob=0.12,
        min_path_len=4,
        max_path_len=16,
        rng=random.Random(4),
    )
    env = VLNEnv(episode, view_size=5)
    obs = env.reset()
    policy = SemanticMapPolicy()
    for _ in range(32):
        output = env.step(policy.act(env))
        obs = output.observation
        if output.done:
            break
    assert obs["instruction"]
    assert output.info["success"]


def test_step_dataset_builds_samples() -> None:
    pytest.importorskip("torch")
    from vln_now.dataset import VLNStepDataset

    episodes = [
        generate_episode(
            "unit-002",
            size=10,
            obstacle_prob=0.12,
            min_path_len=4,
            max_path_len=16,
            rng=random.Random(5),
        )
    ]
    vocab = Vocabulary.build([episodes[0]["instruction"]])
    dataset = VLNStepDataset(episodes, vocab, view_size=5)
    sample = dataset[0]
    assert sample["rgb"].shape == (3, 5, 5)
    assert sample["tokens"].numel() > 0
    assert 0 <= int(sample["action"]) <= int(Action.STOP)
