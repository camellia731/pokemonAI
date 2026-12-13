"""Offline action comparisons. A branch score is never a live policy input."""

import copy
import json

import numpy as np
import torch

import ninjask
from pokezero.pilot_replay import Pilot
from pokezero.search import _run_leaf_batch_settle_and_eval


def label(req, cmd):
    """Resolve command indices using this player's request, including reorderings."""
    kind, *args = cmd.split()
    if kind == "move" and args[0].isdigit() and int(args[0]):
        args[0] = req["active"][0]["moves"][int(args[0]) - 1]["id"]
    elif kind == "switch":
        args[0] = req["side"]["pokemon"][int(args[0]) - 1]["ident"].split(": ", 1)[-1]
    return " ".join([kind, *args])


def describe(node):
    req = json.loads(node.battle.request(f"p{1 + node.seat}"))
    actor = req["side"]["pokemon"][0]["ident"].split(": ", 1)[-1]
    return actor, [label(req, c) for c in node.choices()]


def first_change(reference, candidate):
    """First differing own decision. Stop comparing once paths cease to align."""
    for x, y in zip(reference, candidate):
        if x.battle.turn != y.battle.turn or x.seat != y.seat:
            break
        actor, before = describe(x)
        other, after = describe(y)
        if actor != other or before[x.choice] != after[y.choice]:
            return y
    return None


def compare_actions(pilot, nodes, seeds, *, horizon=120):
    """Fork before both commands. Keep the opponent's move and suffix RNG paired.

    Each node has its own list of fresh suffix seeds. Invalid branches and
    truncations are NaN and must not be counted as draws or training wins.
    """
    if len(nodes) != len(seeds):
        raise ValueError("Expected seeds for every node")
    if not nodes:
        return []
    specs, bounds = [], [0]
    for i, (node, draws) in enumerate(zip(nodes, seeds, strict=True)):
        if not len(draws) or len(set(draws)) != len(draws):
            raise ValueError("Expected distinct continuation seeds per position")
        b, s = node.battle, node.seat
        if b.needs_choice(f"p{2 - s}") != (node.reply is not None):
            raise ValueError("Missing or unexpected simultaneous choice")
        reply = None if node.reply is None else b.legal_choices(f"p{2 - s}")[node.reply]
        choices = node.choices()
        if len(choices) != len(node.features):
            raise ValueError("Action features do not match the root")
        for seed in draws:
            specs.extend(
                (i, i, i, s, cmd, reply, int(seed), horizon) for cmd in choices
            )
        bounds.append(len(specs))
    leaves = ninjask.LeafBatch.fork_and_step(
        [n.battle for n in nodes],
        [n.trackers[n.seat] for n in nodes],
        [n.trackers[1 - n.seat] for n in nodes],
        specs,
    )
    status, values, _, _ = _run_leaf_batch_settle_and_eval(
        leaves, pilot.v, pilot.net, pilot.tables, torch.device("cpu")
    )
    scores = np.where(status == 1, (values + 1) / 2, np.nan)
    return [
        scores[a:b].reshape(len(draws), -1)
        for a, b, draws in zip(bounds[:-1], bounds[1:], seeds, strict=True)
    ]


def dominated(scores):
    """Remove a move only if one alternative dominates in *both* seed halves."""
    scores = np.asarray(scores, dtype=float)
    if (
        scores.ndim != 2
        or scores.size == 0
        or len(scores) < 2
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Need two complete groups of paired trials")
    diff = scores[:, :, None] - scores[:, None, :]
    wins = diff > 0
    return ((diff >= 0).all(0) & wins[::2].any(0) & wins[1::2].any(0)).any(0)


def distill(pilot, examples, *, preserve=()):
    """Fit the existing final policy weights to the prior conditioned on surviving moves."""
    examples = list(examples)
    if not examples:
        raise ValueError("No training positions")
    original = pilot.net.policy_head2
    student = copy.deepcopy(pilot.net)
    head = student.policy_head2
    positions = [(n.features, dominated(s)) for n, s in examples]
    positions.extend(
        (n.features, np.zeros(len(n.features), dtype=bool)) for n in preserve
    )
    if any(len(x) != len(mask) or not len(x) for x, mask in positions):
        raise ValueError("Action count mismatch")
    features = torch.from_numpy(np.concatenate([x for x, _ in positions]))
    mask = torch.from_numpy(np.concatenate([m for _, m in positions]))
    sizes = [len(m) for _, m in positions]
    if not mask.any():
        raise ValueError("No reproducibly dominated actions")
    with torch.no_grad():
        prior = original(features).flatten().masked_fill(mask, -torch.inf)
        target = torch.cat([row.softmax(0) for row in prior.split(sizes)])
    # The additive bias cancels from every softmax.
    optimizer = torch.optim.LBFGS([head.weight], line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        logits = (features @ head.weight.T).flatten()
        logp = torch.cat([row.log_softmax(0) for row in logits.split(sizes)])
        value = -target.dot(logp) / len(positions)
        if not value.isfinite():
            raise ValueError("Invalid distillation loss")
        value.backward()
        return value

    initial = float(optimizer.step(loss).detach())
    final = float(loss().detach())
    optimizer.zero_grad()
    return Pilot(student), {
        "before": initial,
        "after": final,
        "positions": len(examples),
        "preserved": len(positions) - len(examples),
        "removed": int(mask.sum()),
        "parameters": head.weight.numel(),
    }
