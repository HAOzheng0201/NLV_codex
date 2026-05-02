from __future__ import annotations

import random
from collections import deque
from pathlib import Path
from typing import Iterable

from vln_now.actions import ACTION_NAMES, DIRECTIONS, actions_for_path
from vln_now.utils import write_jsonl

EMPTY = "empty"
WALL = "wall"

LANDMARKS = [
    "charging dock",
    "smart display",
    "coffee machine",
    "recycling bin",
    "green sofa",
    "blue chair",
    "plant",
    "bookshelf",
    "whiteboard",
    "printer",
    "kitchen island",
    "standing desk",
]


def neighbors(cell: tuple[int, int], size: int) -> Iterable[tuple[int, int]]:
    row, col = cell
    for dr, dc in [(-1, 0), (0, 1), (1, 0), (0, -1)]:
        nxt = (row + dr, col + dc)
        if 0 <= nxt[0] < size and 0 <= nxt[1] < size:
            yield nxt


def is_free(grid: list[list[str]], cell: tuple[int, int]) -> bool:
    return grid[cell[0]][cell[1]] != WALL


def shortest_path(
    grid: list[list[str]], start: tuple[int, int], goal: tuple[int, int]
) -> list[tuple[int, int]] | None:
    size = len(grid)
    queue: deque[tuple[int, int]] = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    while queue:
        cell = queue.popleft()
        if cell == goal:
            break
        for nxt in neighbors(cell, size):
            if nxt not in parent and is_free(grid, nxt):
                parent[nxt] = cell
                queue.append(nxt)
    if goal not in parent:
        return None
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])  # type: ignore[arg-type]
    path.reverse()
    return path


def _make_grid(size: int, obstacle_prob: float, rng: random.Random) -> list[list[str]]:
    grid: list[list[str]] = []
    for row in range(size):
        line: list[str] = []
        for col in range(size):
            border = row in {0, size - 1} or col in {0, size - 1}
            line.append(WALL if border or rng.random() < obstacle_prob else EMPTY)
        grid.append(line)
    return grid


def _free_cells(grid: list[list[str]]) -> list[tuple[int, int]]:
    return [
        (row, col)
        for row, line in enumerate(grid)
        for col, value in enumerate(line)
        if value == EMPTY
    ]


def _place_landmarks(
    grid: list[list[str]], rng: random.Random, min_count: int = 5, max_count: int = 8
) -> dict[str, tuple[int, int]]:
    cells = _free_cells(grid)
    rng.shuffle(cells)
    count = min(rng.randint(min_count, max_count), len(cells), len(LANDMARKS))
    names = rng.sample(LANDMARKS, count)
    landmarks: dict[str, tuple[int, int]] = {}
    for name, cell in zip(names, cells[:count]):
        grid[cell[0]][cell[1]] = name
        landmarks[name] = cell
    return landmarks


def _compress_path(path: list[tuple[int, int]]) -> list[tuple[str, int]]:
    segments: list[tuple[str, int]] = []
    for current, nxt in zip(path, path[1:]):
        dr = nxt[0] - current[0]
        dc = nxt[1] - current[1]
        direction = {
            (-1, 0): "north",
            (0, 1): "east",
            (1, 0): "south",
            (0, -1): "west",
        }[(dr, dc)]
        if segments and segments[-1][0] == direction:
            segments[-1] = (direction, segments[-1][1] + 1)
        else:
            segments.append((direction, 1))
    return segments


def _path_landmarks(
    grid: list[list[str]], path: list[tuple[int, int]], target: str
) -> list[tuple[str, int]]:
    size = len(grid)
    mentions: list[tuple[str, int]] = []
    seen = {target}
    for step_idx, cell in enumerate(path[:-1]):
        nearby = [cell, *neighbors(cell, size)]
        for other in nearby:
            value = grid[other[0]][other[1]]
            if value not in {EMPTY, WALL} and value not in seen:
                seen.add(value)
                mentions.append((value, step_idx))
    return mentions[:2]


def _instruction(
    grid: list[list[str]],
    path: list[tuple[int, int]],
    target: str,
    start_heading: int,
    rng: random.Random,
) -> str:
    segments = _compress_path(path)
    segment_text = []
    for direction, steps in segments:
        word = "step" if steps == 1 else "steps"
        segment_text.append(f"go {direction} {steps} {word}")
    route = ", then ".join(segment_text)
    hints = _path_landmarks(grid, path, target)
    hint_text = ""
    if hints:
        hint_bits = [f"you should pass the {name}" for name, _ in hints]
        hint_text = " On the way, " + " and ".join(hint_bits) + "."
    templates = [
        f"Find the {target}. Start facing {DIRECTIONS[start_heading]}, {route}, then stop at the target.{hint_text}",
        f"Navigate to the {target}. Facing {DIRECTIONS[start_heading]} at the start, {route}. Stop when you arrive.{hint_text}",
        f"Your goal is the {target}. From your current pose, {route}, and stop there.{hint_text}",
    ]
    return rng.choice(templates)


def generate_episode(
    episode_id: str,
    size: int,
    obstacle_prob: float,
    min_path_len: int,
    max_path_len: int,
    rng: random.Random,
    max_attempts: int = 200,
) -> dict:
    for _ in range(max_attempts):
        grid = _make_grid(size, obstacle_prob, rng)
        landmarks = _place_landmarks(grid, rng)
        if not landmarks:
            continue
        target, goal = rng.choice(list(landmarks.items()))
        starts = [cell for cell in _free_cells(grid) if cell != goal]
        rng.shuffle(starts)
        for start in starts:
            path = shortest_path(grid, start, goal)
            if path is None:
                continue
            edges = len(path) - 1
            if min_path_len <= edges <= max_path_len:
                start_heading = rng.randrange(4)
                actions = actions_for_path(path, start_heading)
                return {
                    "episode_id": episode_id,
                    "grid": grid,
                    "start": list(start),
                    "start_heading": start_heading,
                    "goal": list(goal),
                    "target": target,
                    "instruction": _instruction(grid, path, target, start_heading, rng),
                    "path": [list(cell) for cell in path],
                    "teacher_actions": [ACTION_NAMES[action] for action in actions],
                    "shortest_path_len": edges,
                }
    raise RuntimeError("Could not generate a valid episode; lower obstacle_prob or path constraints.")


def generate_split(
    split: str,
    count: int,
    seed: int,
    size: int,
    obstacle_prob: float,
    min_path_len: int,
    max_path_len: int,
) -> list[dict]:
    rng = random.Random(seed)
    return [
        generate_episode(
            episode_id=f"{split}-{idx:06d}",
            size=size,
            obstacle_prob=obstacle_prob,
            min_path_len=min_path_len,
            max_path_len=max_path_len,
            rng=rng,
        )
        for idx in range(count)
    ]


def write_dataset(
    root: str | Path,
    seed: int,
    train_episodes: int,
    val_episodes: int,
    test_episodes: int,
    grid_size: int,
    obstacle_prob: float,
    min_path_len: int,
    max_path_len: int,
) -> dict[str, Path]:
    root = Path(root)
    specs = {
        "train": (train_episodes, seed + 11),
        "val": (val_episodes, seed + 23),
        "test": (test_episodes, seed + 37),
    }
    paths: dict[str, Path] = {}
    for split, (count, split_seed) in specs.items():
        episodes = generate_split(
            split=split,
            count=count,
            seed=split_seed,
            size=grid_size,
            obstacle_prob=obstacle_prob,
            min_path_len=min_path_len,
            max_path_len=max_path_len,
        )
        path = root / f"{split}.jsonl"
        write_jsonl(path, episodes)
        paths[split] = path
    return paths
