"""Measure the value of revealing an otherwise hidden set at preview, in a restricted game."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import numpy as np
import torch

import ninjask
from experiments.value_cup.practice import FILES
from pokezero.cycle_runner import freeze, read
from pokezero.mini_cup import engine
from pokezero.model import observe_batch, unpack_rich_obs
from review.value_cup_transfer import init, score, source, transfer

SEED = 20133581
REPS = 4


def design(baseline=False):
    """Both players choose before seeing either lineup. The opponent has two lead options."""
    torch.set_num_threads(2)
    plan, rows, _ = source()
    dex, pilot = engine(FILES)
    n = len(plan["held"])
    rng = Random(SEED)
    seed = rng.sample(range(2**31), n * REPS)
    opponents = plan["held"]
    teams = [(r["moves"], transfer(rows, i)) for i, r in enumerate(rows)]
    if baseline:
        teams = [(r["original"], r["original"]) for r in rows]
    pairs = [
        (t, foe) for j, foe in enumerate(opponents) for t in teams[j // plan["checks"]]
    ]
    batch = ninjask.Batch(dex, len(pairs))
    batch.reset_many(list(range(len(pairs))), *map(list, zip(*pairs)), [0] * len(pairs))
    obs = unpack_rich_obs(observe_batch(batch, True, pilot.v), pilot.v)
    assert obs["preview"].all() and obs["n"] == 2 * len(pairs)
    logits = pilot.forward(obs)[0]
    positions = {tuple(pos): i for i, pos in enumerate(obs["who"].tolist())}

    def options(game, side):
        i = positions[game, side]
        a, b = obs["offsets"][i : i + 2]
        slots = obs["action_meta"][a:b, 1:4]
        assert len(slots) == 60
        scores = logits[a:b]
        first = int(scores.argmax())
        other = int(np.where(slots[:, 0] != slots[first, 0], scores, -np.inf).argmax())
        return slots[[first, other]].tolist()

    matchups = []
    for j in range(n):
        own = [options(2 * j + k, 0)[0] for k in range(2)]
        enemy = options(2 * j, 1)
        assert enemy == options(2 * j + 1, 1)
        for key in ("ids", "mon_feat", "global_feat"):
            np.testing.assert_array_equal(
                obs[key][positions[2 * j, 1]], obs[key][positions[2 * j + 1, 1]]
            )
        matchups.append([own[:1] if baseline else own, enemy])
    cards = []
    for j, (own, enemy) in enumerate(matchups):
        for k, choice in enumerate(own):
            team, foe = pairs[2 * j + k]
            for reply in enemy:
                lineup = {"brought": [[choice, choice], [reply, reply]]}
                for draw in seed[j * REPS : (j + 1) * REPS]:
                    cards.append(((team, foe, draw), (foe, team, draw), lineup))
    meta = {
        "seed": SEED,
        "reps": REPS,
        "matchups": matchups,
        "schedule": hashlib.sha256(json.dumps(cards).encode()).hexdigest(),
    }
    return meta, cards


def collect(path, workers, baseline=False):
    if path.exists():
        raise FileExistsError(path)
    meta, cards = design(baseline)
    blocks = [
        ([leg for a, b, _ in batch for leg in (a, b)], [r for _, _, r in batch])
        for j in range(0, len(cards), 64)
        for batch in [cards[j : j + 64]]
    ]
    print(len(cards) * 2, "games", flush=True)
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        lines = []
        for i, line in enumerate(pool.map(score, blocks), 1):
            lines.append(line)
            if i % 12 == 0:
                print(i, len(blocks), flush=True)
    freeze(path, {"design": meta, "outcomes": "".join(lines)})


def evaluate(x):
    """Payoffs are [parent, foe, team variant, opponent choice, seed], averaged over seats."""
    # Hold out both seats of the same seed. Equal weight for exact ties.
    training = x.sum(-1, keepdims=True) - x

    def value(estimates):
        best = estimates == estimates.min(axis=3, keepdims=True)
        mix = best / best.sum(axis=3, keepdims=True)
        return (mix * x).sum(axis=3)

    hidden = value(training.mean(axis=2, keepdims=True))
    known = value(training)
    own = lambda x: x.mean(axis=(1, 2, 3))
    data = {
        "normal": own(x[:, :, :, 0, :]),
        "hidden": own(hidden),
        "known": own(known),
        "hidden_minus_known": own(hidden - known),
    }
    for i, name in enumerate(("moves", "lookup")):
        data["known_" + name] = known[:, :, i].mean(axis=(1, 2))
        data["hidden_minus_pure_" + name] = data["hidden"] - data["known_" + name]
    # This quantity reuses the test seeds to choose responses and is for comparison only.
    matrix = x.mean(-1)
    data["in_sample_gap"] = (matrix.mean(2).min(2) - matrix.min(3).mean(2)).mean(1)
    return data


def read_games(path, baseline=False):
    saved = read(path)
    meta, cards = design(baseline)
    assert saved["design"] == meta
    line = saved["outcomes"]
    assert len(line) == 2 * len(cards)
    pts = np.array([{"W": 1, "L": 0, "D": 0.5, "X": 0.5}[s] for s in line])
    return meta, line, pts.reshape(48, 4, 1 if baseline else 2, 2, REPS, 2).mean(-1)


def responses(x):
    """Fit a separate opposing choice on each row, then test it on every row."""
    names = ("original", "moves", "lookup")
    train = x.sum(-1, keepdims=True) - x
    rates = {}
    for j, name in enumerate(names):
        estimate = train[:, :, j : j + 1]
        best = estimate == estimate.min(axis=3, keepdims=True)
        w = best / best.sum(axis=3, keepdims=True)
        test = (w * x).sum(3).mean(axis=(1, 3))
        for i, key in enumerate(names):
            rates[key + "_vs_" + name] = test[:, i]
    for key in names[1:]:
        rates[key + "_gain_vs_original_reply"] = (
            rates[key + "_vs_original"] - rates["original_vs_original"]
        )
        rates[key + "_lost_on_retarget"] = (
            rates[key + "_vs_original"] - rates[key + "_vs_" + key]
        )
        rates["moves_minus_lookup_vs_" + key] = (
            rates["moves_vs_" + key] - rates["lookup_vs_" + key]
        )
    rates["difference_in_response"] = (
        rates["moves_minus_lookup_vs_lookup"] - rates["moves_minus_lookup_vs_moves"]
    )
    return rates


def analyze(path, control=None):
    meta, line, x = read_games(path)
    estimates = evaluate(x)
    if control:
        old, extra, b = read_games(control, baseline=True)
        assert [m[1] for m in old["matchups"]] == [m[1] for m in meta["matchups"]]
        line += extra
        estimates["normal_minus_hidden"] = estimates["normal"] - estimates["hidden"]
        estimates["normal_original"] = b[:, :, 0, 0].mean(axis=(1, 2))
        estimates["known_original"] = evaluate(np.repeat(b, 2, axis=2))["known"]
        for i, name in enumerate(("moves", "lookup")):
            estimates["normal_" + name] = x[:, :, i, 0].mean(axis=(1, 2))
            for regime in ("normal", "known"):
                estimates[regime + "_gain_" + name] = (
                    estimates[regime + "_" + name] - estimates[regime + "_original"]
                )
            estimates["change_in_gain_" + name] = (
                estimates["known_gain_" + name] - estimates["normal_gain_" + name]
            )
        estimates["known_moves_minus_lookup"] = (
            estimates["known_moves"] - estimates["known_lookup"]
        )
        estimates.update(responses(np.concatenate([b, x], axis=2)))
        for name in ("original", "moves", "lookup"):
            np.testing.assert_allclose(
                estimates["known_" + name], estimates[name + "_vs_" + name]
            )
    idx = np.random.default_rng(42).integers(48, size=(20000, 48))
    summary = {
        "games": len(line),
        "unfinished": line.count("X"),
        "draws": line.count("D"),
        "same_own_preview": sum(ours[0] == ours[1] for ours, _ in meta["matchups"]),
        "percentage": {},
    }
    for name, d in estimates.items():
        bounds = np.quantile(d[idx].mean(1), [0.025, 0.975])
        summary["percentage"][name] = [
            round(float(v) * 100, 3) for v in (d.mean(), *bounds)
        ]
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    if args.report:
        freeze(args.report, analyze(args.path, args.control))
    else:
        collect(args.path, args.workers, args.baseline)
