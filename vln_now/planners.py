from __future__ import annotations

from vln_now.actions import Action, actions_for_path
from vln_now.data import shortest_path
from vln_now.env import VLNEnv


class ShortestPathOracle:
    """Upper-bound policy that uses privileged map and goal state."""

    def act(self, env: VLNEnv) -> Action:
        path = shortest_path(env.grid, env.position, env.goal)
        if path is None or len(path) <= 1:
            return Action.STOP
        return actions_for_path(path[:2], env.heading)[0]


class SemanticMapPolicy:
    """A simple MapGPT-style sanity-check policy for this synthetic benchmark.

    It parses the target landmark from the natural-language instruction, localizes
    that landmark in the semantic map, plans with BFS, and emits low-level actions.
    Real VLN systems would replace this privileged map with a learned topological
    map built from perception and memory.
    """

    def __init__(self) -> None:
        self._planned_actions: dict[str, list[Action]] = {}

    def act(self, env: VLNEnv) -> Action:
        episode_id = env.episode["episode_id"]
        cached = self._planned_actions.get(episode_id)
        if not cached:
            target = self._target_from_instruction(env.episode["instruction"], env.grid)
            if target is None:
                target = env.episode["target"]
            goal = self._find_landmark(env.grid, target)
            if goal is None:
                return Action.STOP
            path = shortest_path(env.grid, env.position, goal)
            if path is None:
                return Action.STOP
            cached = actions_for_path(path, env.heading)
            self._planned_actions[episode_id] = cached
        return cached.pop(0) if cached else Action.STOP

    @staticmethod
    def _target_from_instruction(instruction: str, grid: list[list[str]]) -> str | None:
        text = instruction.lower()
        landmarks = {
            value
            for line in grid
            for value in line
            if value not in {"empty", "wall"}
        }
        matches = [(text.index(value), -len(value), value) for value in landmarks if value in text]
        if matches:
            return sorted(matches)[0][2]
        return None

    @staticmethod
    def _find_landmark(grid: list[list[str]], target: str) -> tuple[int, int] | None:
        for row, line in enumerate(grid):
            for col, value in enumerate(line):
                if value == target:
                    return (row, col)
        return None
