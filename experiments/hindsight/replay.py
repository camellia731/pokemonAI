"""Exact-prefix interventions for offline study only. Never use the logged reply in play."""

import json
from dataclasses import dataclass

import numpy as np
import torch

import ninjask
from pokezero.search import _hp_band_4
from pokezero.search_leaves import _run_leaf_batch_settle_and_eval

from .play import options


def atoms(b, seat):
    """Coarse evidence of a condition, not an identity for full game states."""
    s = json.loads(b.projection())
    f = s["field"]
    out = {k: f.get(k) for k in ("weather", "terrain") if f.get(k)}
    out.update((k, True) for k in f["pseudoWeather"])
    for i, tag in enumerate(("own.", "opp.")):
        side = s["sides"][seat ^ i]
        out.update((tag + k, True) for k in side["sideConditions"])
        for slot in side["slotConditions"]:
            out.update((tag + k, True) for k in slot)
        for p in side["pokemon"]:
            if p["isActive"]:
                out[tag + "hp"] = _hp_band_4(p)
                out[tag + "item"] = bool(p["item"])
                out[tag + "spent"] = bool(p["lastItem"])
                if p["status"]:
                    out[tag + "status"] = p["status"]
                out.update((tag + k, v) for k, v in p["boosts"].items() if v)
                out.update((tag + k, True) for k in p["volatiles"])
    return out


@dataclass
class Node:
    b: object
    obs: tuple
    seat: int
    step: int
    labels: list
    reply: str | None


def replay(dex, game, team=None, edit=None, target=None):
    """Replay from preview. A changed prefix must reach the same request and enemy reply."""
    seat = game["seat"]
    teams = [team or game["team"], game["foe"]]
    sides = (f"p{1 + seat}", f"p{2 - seat}")
    b = ninjask.Battle(dex, teams[seat], teams[1 - seat], game["seed"])
    b.set_logging(True)
    obs = tuple(ninjask.Tracker(dex, p) for p in sides)
    seen = 0
    nodes = []
    for i, step in enumerate(game["steps"]):
        legal = [options(b, p) for p in sides]
        for side, t in zip(sides, obs, strict=True):
            t.feed(b.log(side, seen))
            if b.needs_choice(side):
                t.feed_battle(b)
        seen = b.log_len()
        expected = list(step)
        if edit and i == edit[0]:
            expected[0] = edit[1]
        commands = []
        for j, (entry, opts) in enumerate(zip(expected, legal, strict=True)):
            # At the target, allow a changed moveset but require the same decision maker.
            at_target = j == 0 and i == target and opts and entry and opts[0][:3] == entry[:3]
            if (not opts and entry is None) or at_target:
                commands.append(None)
            elif opts.count(entry) == 1:
                commands.append(b.legal_choices(sides[j])[opts.index(entry)])
            else:
                return None
        if i == target:
            return Node(b, obs, seat, i, legal[0], commands[1])
        if target is None and len(legal[0]) > 1 and b.turn:
            nodes.append(
                Node(b.copy(), tuple(t.copy() for t in obs), seat, i, legal[0], commands[1])
            )
        for side, cmd in zip(sides, commands, strict=True):
            if cmd is not None:
                try:
                    b.choose(side, cmd)
                except ValueError:
                    return None
    return nodes if target is None else None


@torch.inference_mode()
def evaluate(pilot, nodes, seeds):
    """All legal options versus the recorded reply. Invalid cells stay missing."""
    if not nodes:
        return []
    specs = []
    for i, n in enumerate(nodes):
        specs.extend(
            (i, i, i, n.seat, cmd, n.reply, seed, 1)
            for cmd in n.b.legal_choices(f"p{1 + n.seat}")
            for seed in seeds
        )
    leaves = ninjask.LeafBatch.fork_and_step(
        [n.b for n in nodes], [n.obs[0] for n in nodes], [n.obs[1] for n in nodes], specs
    )
    status, terminal, index, values = _run_leaf_batch_settle_and_eval(
        leaves, pilot.v, pilot.net, pilot.tables, torch.device("cpu")
    )
    scores = np.where(status == 1, terminal, np.nan)
    scores[index] = values
    scores = (scores.reshape(-1, len(seeds)).mean(1) + 1) / 2
    result = []
    offset = 0
    for n in nodes:
        result.append(
            {
                entry[3]: float(x)
                for entry, x in zip(n.labels, scores[offset : offset + len(n.labels)], strict=True)
                if np.isfinite(x)
            }
        )
        offset += len(n.labels)
    return result
