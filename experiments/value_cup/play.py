"""One value model. Perfect-information search over simultaneous decisions."""

import json
from functools import lru_cache
from itertools import product
from random import Random

import numpy as np
import torch
from torch import nn

import ninjask
from pokezero.search_payoff import solve

from .features import features
from .roster import Lab

SIDES = ("p1", "p2")
LIMIT = 60


def result(b):
    return {"p1": 1, "p2": -1, None: 0}[b.winner_side]


class Value(nn.Module):
    """Exchange sides -> negate the score, including on unseen species."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width * 2, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1, bias=False),
        )

    def forward(self, x):
        a = self.net(x.flatten(1))
        b = self.net(x.flip(1).flatten(1))
        return (a - b).tanh().flatten()

    @torch.inference_mode()
    def evaluate(self, battles):
        y = np.empty(len(battles), dtype=np.float32)
        active = []
        for i, b in enumerate(battles):
            if b.ended:
                y[i] = result(b)
            else:
                active.append(i)
        if active:
            x = features([battles[i] for i in active])
            y[active] = self(torch.from_numpy(x)).numpy()
        return y


@lru_cache(maxsize=1)
def lab():
    torch.set_num_threads(1)
    return Lab()


@lru_cache(maxsize=1)
def model(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    v = Value(state["net.0.weight"].shape[1] // 2)
    v.load_state_dict(state)
    return v.eval()


def actions(b, side):
    if not b.needs_choice(side):
        return [""]
    choices = b.legal_choices(side)
    if b.turn:
        # Requests can still offer an action blocked by an unrevealed effect.
        allowed = []
        for c in choices:
            try:
                b.copy().choose(side, c)
                allowed.append(c)
            except ValueError as e:
                if "Unavailable choice" not in str(e):
                    raise
        choices = allowed
    if not choices:
        raise ValueError("No playable decision")
    return choices


def step(b, a, c):
    if a:
        b.choose("p1", a)
    if c:
        b.choose("p2", c)


def branch(b, a, c, seed):
    q = b.copy()
    q.set_logging(False)
    q.reseed(seed)
    step(q, a, c)
    return q


def equilibrium(mat):
    n, m = mat.shape
    x, _, _, y, _ = solve([mat], [np.full(m, 1 / m)], np.full(n, 1 / n), use_rust=True)
    return x, y[0]


def policy(b, value, moves, seed, samples=2):
    a, c = moves
    if len(a) == len(c) == 1:
        return [1], [1]
    if not b.turn:
        assert len(a) == len(c) == 12
    # Search has its own RNG. Do not peek at the match RNG or future enemy command.
    n = samples if b.turn else 1
    leaves = [branch(b, x, y, seed + j) for j in range(n) for x, y in product(a, c)]
    mat = value(leaves).reshape(n, len(a), len(c)).mean(0)
    return equilibrium(mat)


def game(left, right, seed, value, train=False, preview=None):
    b = ninjask.Battle(lab().dex, left, right, seed)
    b.set_logging(not train)
    rng = Random(f"simulate-{seed}")
    history, boards = [], []
    while not b.ended and b.turn <= LIMIT and len(history) < LIMIT * 3:
        moves = [actions(b, side) for side in SIDES]
        if train and b.turn:
            boards.append(b.copy())
        if value is None:
            pair = [rng.choice(m) for m in moves]
        else:
            weights = policy(b, value, moves, rng.getrandbits(48))
            if not b.turn and preview is not None:
                weights = (preview, weights[1])
            pair = [rng.choices(m, w)[0] for m, w in zip(moves, weights)]
        step(b, *pair)
        history.append(pair)
    if train:
        return features(boards), result(b), not b.ended
    return {
        "seed": seed,
        "history": history,
        "score": result(b),
        "timeout": not b.ended,
        "moves": [
            line.split("|")[2:4] for line in b.log("p1", 0) if line.startswith("|move|")
        ],
    }


def corpus(task):
    path, seed = task
    rng = Random(seed)
    return game(
        lab().team(rng),
        lab().team(rng),
        seed,
        model(path).evaluate if path else None,
        train=True,
    )


def match(task):
    path, t1, t2, seed = task
    value = model(path).evaluate
    return [game(t1, t2, seed, value), game(t2, t1, seed, value)]


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False)
