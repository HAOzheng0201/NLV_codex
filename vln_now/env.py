from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vln_now.actions import Action, DIR_TO_DELTA, turn_left, turn_right
from vln_now.data import WALL, shortest_path
from vln_now.metrics import manhattan
from vln_now.render import crop_egocentric_view


@dataclass
class StepOutput:
    observation: dict
    reward: float
    done: bool
    info: dict


class VLNEnv:
    """Small semantic-grid VLN simulator with egocentric visual observations."""

    def __init__(self, episode: dict, view_size: int = 5, success_radius: int = 0):
        self.episode = episode
        self.grid = episode["grid"]
        self.view_size = view_size
        self.success_radius = success_radius
        self.position = tuple(episode["start"])
        self.heading = int(episode["start_heading"])
        self.goal = tuple(episode["goal"])
        self.done = False
        self.trajectory: list[tuple[int, int]] = [self.position]
        self.action_history: list[int] = []

    def reset(self) -> dict:
        self.position = tuple(self.episode["start"])
        self.heading = int(self.episode["start_heading"])
        self.done = False
        self.trajectory = [self.position]
        self.action_history = []
        return self.observation()

    def observation(self) -> dict:
        return {
            "rgb": crop_egocentric_view(self.grid, self.position, self.heading, self.view_size),
            "instruction": self.episode["instruction"],
            "position": np.array(self.position, dtype=np.int64),
            "heading": np.array([self.heading], dtype=np.int64),
            "target": self.episode["target"],
        }

    def step(self, action: int | Action) -> StepOutput:
        if self.done:
            return StepOutput(self.observation(), 0.0, True, {"already_done": True})
        action = Action(int(action))
        reward = -0.01
        if action == Action.TURN_LEFT:
            self.heading = turn_left(self.heading)
        elif action == Action.TURN_RIGHT:
            self.heading = turn_right(self.heading)
        elif action == Action.FORWARD:
            dr, dc = DIR_TO_DELTA[self.heading]
            nxt = (self.position[0] + dr, self.position[1] + dc)
            if self._can_move(nxt):
                self.position = nxt
                self.trajectory.append(self.position)
            else:
                reward -= 0.05
        elif action == Action.STOP:
            self.done = True

        if manhattan(self.position, self.goal) <= self.success_radius and action == Action.STOP:
            reward = 1.0
        self.action_history.append(int(action))
        info = {
            "distance_to_goal": manhattan(self.position, self.goal),
            "success": manhattan(self.position, self.goal) <= self.success_radius and self.done,
        }
        return StepOutput(self.observation(), reward, self.done, info)

    def _can_move(self, cell: tuple[int, int]) -> bool:
        size = len(self.grid)
        row, col = cell
        return 0 <= row < size and 0 <= col < size and self.grid[row][col] != WALL

    def shortest_path_from_current(self) -> list[tuple[int, int]] | None:
        return shortest_path(self.grid, self.position, self.goal)
