from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from vln_now.actions import NAME_TO_ACTION
from vln_now.env import VLNEnv
from vln_now.tokenizer import Vocabulary
from vln_now.utils import read_jsonl


@dataclass
class StepSample:
    rgb: np.ndarray
    instruction: str
    heading: int
    action: int


class VLNStepDataset(Dataset):
    """Teacher-forced step dataset for behavior cloning."""

    def __init__(self, episodes: list[dict], vocab: Vocabulary, view_size: int, max_tokens: int = 64):
        self.episodes = episodes
        self.vocab = vocab
        self.view_size = view_size
        self.max_tokens = max_tokens
        self.samples = self._build_samples()

    @classmethod
    def from_jsonl(
        cls, path: str | Path, vocab: Vocabulary, view_size: int, max_tokens: int = 64
    ) -> "VLNStepDataset":
        return cls(read_jsonl(path), vocab, view_size, max_tokens)

    def _build_samples(self) -> list[StepSample]:
        samples: list[StepSample] = []
        for episode in self.episodes:
            env = VLNEnv(episode, view_size=self.view_size)
            env.reset()
            for action_name in episode["teacher_actions"]:
                obs = env.observation()
                action = NAME_TO_ACTION[action_name]
                samples.append(
                    StepSample(
                        rgb=obs["rgb"],
                        instruction=episode["instruction"],
                        heading=int(env.heading),
                        action=int(action),
                    )
                )
                env.step(action)
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        token_ids = self.vocab.encode(sample.instruction, max_len=self.max_tokens)
        return {
            "rgb": torch.tensor(sample.rgb, dtype=torch.float32),
            "tokens": torch.tensor(token_ids, dtype=torch.long),
            "heading": torch.tensor(sample.heading, dtype=torch.long),
            "action": torch.tensor(sample.action, dtype=torch.long),
        }


def collate_steps(batch: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(item["tokens"].numel() for item in batch)
    tokens = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    lengths = torch.zeros(len(batch), dtype=torch.long)
    for idx, item in enumerate(batch):
        length = item["tokens"].numel()
        tokens[idx, :length] = item["tokens"]
        lengths[idx] = length
    return {
        "rgb": torch.stack([item["rgb"] for item in batch]),
        "tokens": tokens,
        "lengths": lengths,
        "heading": torch.stack([item["heading"] for item in batch]),
        "action": torch.stack([item["action"] for item in batch]),
    }
