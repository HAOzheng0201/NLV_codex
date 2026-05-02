from __future__ import annotations

from enum import IntEnum


class Action(IntEnum):
    """Discrete low-level actions used by the simulator and policies."""

    FORWARD = 0
    TURN_LEFT = 1
    TURN_RIGHT = 2
    STOP = 3


ACTION_NAMES = {
    Action.FORWARD: "forward",
    Action.TURN_LEFT: "turn_left",
    Action.TURN_RIGHT: "turn_right",
    Action.STOP: "stop",
}

NAME_TO_ACTION = {name: action for action, name in ACTION_NAMES.items()}


DIRECTIONS = ["north", "east", "south", "west"]
DIR_TO_DELTA = {
    0: (-1, 0),
    1: (0, 1),
    2: (1, 0),
    3: (0, -1),
}


def turn_left(heading: int) -> int:
    return (heading - 1) % 4


def turn_right(heading: int) -> int:
    return (heading + 1) % 4


def heading_to(from_cell: tuple[int, int], to_cell: tuple[int, int]) -> int:
    dr = to_cell[0] - from_cell[0]
    dc = to_cell[1] - from_cell[1]
    for heading, delta in DIR_TO_DELTA.items():
        if delta == (dr, dc):
            return heading
    raise ValueError(f"Cells are not adjacent: {from_cell} -> {to_cell}")


def actions_for_path(path: list[tuple[int, int]], start_heading: int) -> list[Action]:
    """Convert a shortest path into turn/forward/stop actions."""

    heading = start_heading
    actions: list[Action] = []
    for current, nxt in zip(path, path[1:]):
        target_heading = heading_to(current, nxt)
        right_turns = (target_heading - heading) % 4
        left_turns = (heading - target_heading) % 4
        if right_turns <= left_turns:
            actions.extend([Action.TURN_RIGHT] * right_turns)
        else:
            actions.extend([Action.TURN_LEFT] * left_turns)
        actions.append(Action.FORWARD)
        heading = target_heading
    actions.append(Action.STOP)
    return actions
