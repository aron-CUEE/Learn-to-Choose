"""Build the four tasks and work out the reference scores for each one."""

from dataclasses import dataclass
from functools import lru_cache
from math import log2
from random import Random

FAMILIES = ("cliff", "lake", "chain", "fork")
GROUP_SPLITS = ("train", "train", "validation", "test", "train", "train", "test", "test")


@dataclass(frozen=True)
class Task:
    family: str
    group: int
    variant: int

    @property
    def key(self):
        return f"{self.family}-{self.group}-{self.variant}"

    @property
    def split(self):
        return GROUP_SPLITS[self.group]

    @property
    def size(self):
        return 5 + (self.group * 3 % 8) + self.variant

    @property
    def noise(self):
        return (0.0, 0.16, 0.08, 0.22, 0.04, 0.20, 0.12, 0.26)[self.group] + 0.01 * self.variant

    @property
    def horizon(self):
        return self.size * {"cliff": 6, "lake": 5, "chain": 4, "fork": 3}[self.family]

    @property
    def actions(self):
        return 4 if self.family in ("lake", "cliff") else 3

    @property
    def states(self):
        return {
            "cliff": 4 * self.size,
            "lake": 4 * self.size,
            "chain": self.size + 1,
            "fork": 2 * self.size + 1,
        }[self.family]

    @property
    def sparse(self):
        return self.family in ("lake", "chain")

    @property
    def risk(self):
        if self.family == "cliff":
            return 15.0 + 2 * self.size
        if self.family == "fork":
            return 3.0 + self.size / 2
        return 0.0

    def profile(self):
        return dict(
            observation="discrete",
            states=self.states,
            actions=self.actions,
            horizon=self.horizon,
            noise=self.noise,
            sparse=int(self.sparse),
            risk=self.risk,
        )


def tasks():
    return [
        Task(family, group, variant)
        for family in FAMILIES
        for group in range(len(GROUP_SPLITS))
        for variant in range(2)
    ]


def feature(profile, budget):
    return [
        1.0,
        log2(profile["states"]) / 6,
        profile["actions"] / 4,
        profile["horizon"] / 64,
        profile["noise"] * 3,
        float(profile["sparse"]),
        profile["risk"] / 40,
        log2(budget) / 4 - 2.5,
    ]


def grid_step(task, state, action):
    row, col = divmod(state, task.size)
    moves = ((0, 1), (-1, 0), (0, -1), (1, 0))
    dr, dc = moves[action]
    row = min(3, max(0, row + dr))
    col = min(task.size - 1, max(0, col + dc))
    new = row * task.size + col
    if task.family == "cliff":
        if row == 0 and col == task.size - 1:
            return new, -1.0, True
        if row == 0 and 0 < col < task.size - 1:
            return 0, -task.risk, False
        return new, -1.0, False
    if row == 3 and col == task.size - 1:
        return new, 1.0, True
    if 0 < row < 3 and 0 < col < task.size - 1 and (col * 5 + row * 3 + task.group) % 7 < 2:
        return new, 0.0, True
    # Leave one way across. Staying on it is another story.
    return new, 0.0, False


def transition(task, state, action):
    if task.family in ("cliff", "lake"):
        choices = [
            (1 - task.noise, action),
            (task.noise / 2, (action + 1) % 4),
            (task.noise / 2, (action - 1) % 4),
        ]
        return tuple((prob, *grid_step(task, state, move)) for prob, move in choices if prob)
    if task.family == "chain":
        if state == task.size:
            return ((1.0, state, 0.0, True),)
        if action == 2:
            return ((1.0, 0, 0.0, False),)
        intended = state + 1 if action == 0 else max(0, state - 1)
        return tuple(
            (p, dest, float(dest == task.size), dest == task.size)
            for p, dest in ((1 - task.noise, intended), (task.noise, 0))
            if p
        )
    if state == 0:
        if action == 2:
            return ((1.0, 0, -0.25, False),)
        return ((1.0, 1 if action == 0 else task.size + 1, -0.1, False),)
    safe = state > task.size
    if safe:
        end = state == 2 * task.size
        return ((1.0, state if end else state + 1, 2.0 if end else -0.1, end),)
    end = state >= (task.size + 1) // 2
    fail = min(0.9, task.noise + (0.23 if action != 0 else 0.015))
    prize = 4.0 + 0.25 * task.size
    return (
        (1 - fail, state if end else state + 1, prize if end else -0.1, end),
        (fail, state, -task.risk, True),
    )


@lru_cache
def dynamics(task):
    return tuple(tuple(transition(task, s, a) for a in range(task.actions)) for s in range(task.states))


@lru_cache
def anchors(task):
    """Finite-horizon Bellman recursions for uniform and time-aware optimal policies."""
    model = dynamics(task)
    values = [[0.0] * task.states for _ in range(2)]
    for _ in range(task.horizon):
        updated = [[], []]
        for state in model:
            for mode, previous in enumerate(values):
                q = [
                    sum(p * (r + (0.0 if done else previous[s])) for p, s, r, done in arm)
                    for arm in state
                ]
                updated[mode].append(max(q) if mode else sum(q) / len(q))
        values = updated
    low, high = (v[0] for v in values)
    if high - low < 1e-8:
        raise ValueError(f"Degenerate reference range for {task.key}")
    return low, high


def advance(model, state, action, rng: Random):
    edges = model[state][action]
    if len(edges) == 1:
        return edges[0][1:]
    draw = rng.random()
    for p, new, reward, terminal in edges:
        draw -= p
        if draw < 0:
            return new, reward, terminal
    return edges[-1][1:]
