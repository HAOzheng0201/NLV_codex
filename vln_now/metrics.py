from __future__ import annotations

import math
from dataclasses import dataclass


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@dataclass
class EpisodeResult:
    success: bool
    path_length: int
    oracle_distance: int
    final_distance: int
    spl: float


def compute_spl(success: bool, shortest_path_len: int, executed_path_len: int) -> float:
    if not success:
        return 0.0
    return shortest_path_len / max(shortest_path_len, executed_path_len, 1)


def summarize(results: list[EpisodeResult]) -> dict[str, float]:
    if not results:
        return {
            "success_rate": math.nan,
            "spl": math.nan,
            "final_distance": math.nan,
            "oracle_distance": math.nan,
            "path_length": math.nan,
        }
    return {
        "success_rate": sum(result.success for result in results) / len(results),
        "spl": sum(result.spl for result in results) / len(results),
        "final_distance": sum(result.final_distance for result in results) / len(results),
        "oracle_distance": sum(result.oracle_distance for result in results) / len(results),
        "path_length": sum(result.path_length for result in results) / len(results),
    }
