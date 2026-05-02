from __future__ import annotations

import torch
from torch import nn


class BCPolicy(nn.Module):
    """Behavior-cloned vision-language policy for discrete VLN actions."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 96,
        hidden_dim: int = 128,
        visual_dim: int = 96,
        dropout: float = 0.1,
        num_actions: int = 4,
    ):
        super().__init__()
        self.text_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.text_encoder = nn.GRU(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.visual_encoder = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(48, visual_dim),
            nn.ReLU(inplace=True),
        )
        self.heading_embedding = nn.Embedding(4, 16)
        fused_dim = hidden_dim * 2 + visual_dim + 16
        self.action_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_actions),
        )

    def encode_text(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.text_embedding(tokens)
        lengths_cpu = lengths.detach().cpu().clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths_cpu, batch_first=True, enforce_sorted=False
        )
        _, hidden = self.text_encoder(packed)
        return torch.cat([hidden[-2], hidden[-1]], dim=-1)

    def forward(
        self,
        rgb: torch.Tensor,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        heading: torch.Tensor,
    ) -> torch.Tensor:
        text = self.encode_text(tokens, lengths)
        visual = self.visual_encoder(rgb)
        heading_feature = self.heading_embedding(heading)
        fused = torch.cat([text, visual, heading_feature], dim=-1)
        return self.action_head(fused)

    @torch.no_grad()
    def act(self, observation: dict, vocab, device: torch.device, max_tokens: int = 64) -> int:
        self.eval()
        token_ids = vocab.encode(observation["instruction"], max_len=max_tokens)
        if not token_ids:
            token_ids = [vocab.unk_id]
        rgb = torch.tensor(observation["rgb"], dtype=torch.float32, device=device).unsqueeze(0)
        tokens = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
        lengths = torch.tensor([len(token_ids)], dtype=torch.long, device=device)
        heading = torch.tensor([int(observation["heading"][0])], dtype=torch.long, device=device)
        logits = self(rgb, tokens, lengths, heading)
        return int(logits.argmax(dim=-1).item())
