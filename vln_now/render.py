from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from vln_now.actions import DIR_TO_DELTA
from vln_now.data import EMPTY, WALL
from vln_now.utils import ensure_parent

CELL_COLORS = {
    EMPTY: (236, 239, 241),
    WALL: (45, 52, 54),
    "charging dock": (26, 188, 156),
    "smart display": (52, 152, 219),
    "coffee machine": (111, 78, 55),
    "recycling bin": (39, 174, 96),
    "green sofa": (46, 204, 113),
    "blue chair": (41, 128, 185),
    "plant": (22, 160, 133),
    "bookshelf": (155, 89, 182),
    "whiteboard": (250, 250, 250),
    "printer": (127, 140, 141),
    "kitchen island": (230, 126, 34),
    "standing desk": (192, 107, 53),
    "unknown": (149, 165, 166),
    "agent": (231, 76, 60),
    "goal": (241, 196, 15),
    "path": (52, 73, 94),
}


def cell_color(value: str) -> tuple[int, int, int]:
    return CELL_COLORS.get(value, CELL_COLORS["unknown"])


def crop_egocentric_view(
    grid: list[list[str]], position: tuple[int, int], heading: int, view_size: int
) -> np.ndarray:
    """Return a heading-aligned RGB patch around the agent as CxHxW float32."""

    assert view_size % 2 == 1, "view_size must be odd"
    center = view_size // 2
    image = np.zeros((view_size, view_size, 3), dtype=np.uint8)
    size = len(grid)
    for view_r in range(view_size):
        for view_c in range(view_size):
            rel_forward = center - view_r
            rel_right = view_c - center
            if heading == 0:
                dr, dc = -rel_forward, rel_right
            elif heading == 1:
                dr, dc = rel_right, rel_forward
            elif heading == 2:
                dr, dc = rel_forward, -rel_right
            else:
                dr, dc = -rel_right, -rel_forward
            row = position[0] + dr
            col = position[1] + dc
            if 0 <= row < size and 0 <= col < size:
                image[view_r, view_c] = cell_color(grid[row][col])
            else:
                image[view_r, view_c] = cell_color(WALL)
    image[center, center] = CELL_COLORS["agent"]
    return (image.astype(np.float32) / 255.0).transpose(2, 0, 1)


def render_map(
    grid: list[list[str]],
    path: list[tuple[int, int]] | None = None,
    agent: tuple[int, int] | None = None,
    heading: int | None = None,
    goal: tuple[int, int] | None = None,
    cell_size: int = 36,
) -> Image.Image:
    size = len(grid)
    image = Image.new("RGB", (size * cell_size, size * cell_size), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for row, line in enumerate(grid):
        for col, value in enumerate(line):
            x0, y0 = col * cell_size, row * cell_size
            x1, y1 = x0 + cell_size, y0 + cell_size
            draw.rectangle([x0, y0, x1, y1], fill=cell_color(value), outline=(200, 200, 200))
            if value not in {EMPTY, WALL}:
                draw.ellipse(
                    [x0 + 10, y0 + 10, x1 - 10, y1 - 10],
                    fill=(255, 255, 255),
                    outline=(35, 35, 35),
                    width=2,
                )
    if path:
        points = [
            (col * cell_size + cell_size // 2, row * cell_size + cell_size // 2)
            for row, col in path
        ]
        if len(points) >= 2:
            draw.line(points, fill=CELL_COLORS["path"], width=max(2, cell_size // 8))
    if goal is not None:
        row, col = goal
        x0, y0 = col * cell_size, row * cell_size
        draw.rectangle(
            [x0 + 5, y0 + 5, x0 + cell_size - 5, y0 + cell_size - 5],
            outline=CELL_COLORS["goal"],
            width=4,
        )
    if agent is not None:
        row, col = agent
        cx = col * cell_size + cell_size // 2
        cy = row * cell_size + cell_size // 2
        radius = cell_size // 3
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=CELL_COLORS["agent"])
        if heading is not None:
            dr, dc = DIR_TO_DELTA[heading]
            tip = (cx + dc * radius, cy + dr * radius)
            draw.line([cx, cy, tip[0], tip[1]], fill=(255, 255, 255), width=3)
    return image


def save_map(
    path: str | Path,
    grid: list[list[str]],
    trajectory: list[tuple[int, int]] | None = None,
    agent: tuple[int, int] | None = None,
    heading: int | None = None,
    goal: tuple[int, int] | None = None,
) -> None:
    ensure_parent(path)
    render_map(grid, trajectory, agent, heading, goal).save(path)
