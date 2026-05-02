from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class Vocabulary:
    token_to_id: dict[str, int]

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 1) -> "Vocabulary":
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize(text))
        tokens = ["<pad>", "<unk>"]
        tokens.extend(sorted(token for token, count in counter.items() if count >= min_freq))
        return cls({token: idx for idx, token in enumerate(tokens)})

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        ids = [self.token_to_id.get(token, self.unk_id) for token in tokenize(text)]
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def to_dict(self) -> dict[str, int]:
        return dict(self.token_to_id)

    @classmethod
    def from_dict(cls, value: dict[str, int]) -> "Vocabulary":
        return cls(dict(value))
