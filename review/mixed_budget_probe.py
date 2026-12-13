"""Re-score all four mixed1 G8 proposals with a fixed, local Raw pilot.

Use --play PATH to run the extension once. Pass PATH alone for offline checks.
The first two practice opponents are from the original run. Extra draws 0:6
extend practice and 6:8 extend scoring. No holdout results go into selection.
"""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from pokezero.cycle_runner import digest, files_at, freeze, hashes, read
from pokezero.direct_draft import load_drafter
from pokezero.duo_cup import points
from pokezero.mini_cup import INPUT, _games, _init
from pokezero.selfplay_cup import draft

RUN = Path("artifacts/duo_cup/mixed1")
BASE = RUN / "budget-8"
SEED = 834511
START = 2**31 + 100000


def inputs():
    rows = [r for (r,) in read(BASE / "after.json")]
    opponents = read(BASE / "opponents.json")
    if len(rows) != 256 or len(opponents) != 4 * len(rows):
        raise ValueError("Expected the original G8 budget panel")
    for r in rows:
        if len(r["partners"]) != 4 or len(r["practice"]) != 4:
            raise ValueError("Incomplete cup")
        if int(np.argmax(list(map(points, r["practice"])))) != r["selected"]:
            raise ValueError("Different tie break")
    return rows, opponents


def originals():
    return {
        k: digest(BASE / k) for k in ("manifest.json", "after.json", "opponents.json")
    }


def extend(path, workers):
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(2)
    files = files_at(INPUT)
    weights = {"before": INPUT / "drafter.pt", "after": RUN / "step-0128/drafter.pt"}
    if hashes(files | weights) != read(BASE / "manifest.json")["hashes"]:
        raise ValueError("Different pilot, format or generator")
    rows, foes = inputs()
    index, model = load_drafter(files, weights["before"], "cpu")
    pool = list(index.legal_species)
    extra = []
    for j in range(0, 8 * len(rows), 128):
        teams, _ = draft(model, index, index.helper.dex, [pool] * 128, 6, SEED + j)
        extra.extend(teams)
    if len(set(foes + extra)) != len(foes) + len(extra):
        raise ValueError("Duplicate opponent")
    if set(foes + extra).intersection(t for r in rows for t in r["partners"]):
        raise ValueError("Opponent equals candidate")
    cards = []
    for i, r in enumerate(rows):
        # Six new practice, two original scoring (also for parity), two new scoring.
        panel = [(extra[j], START + j) for j in range(i * 8, i * 8 + 8)]
        panel[6:6] = [(foes[j], 2**31 + j) for j in (4 * i + 2, 4 * i + 3)]
        cards.extend((team, foe, seed) for team in r["partners"] for foe, seed in panel)
    blocks = [cards[i : i + 64] for i in range(0, len(cards), 64)]
    results = []
    print("Starting", 2 * len(cards), "local games", flush=True)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(files,)) as exe:
        for i, line in enumerate(
            exe.map(partial(_games, allow_timeout=True), blocks), 1
        ):
            results.append(line)
            if i % 16 == 0:
                print(i, "/", len(blocks), flush=True)
    freeze(
        path,
        {
            "source": originals(),
            "seed": SEED,
            "start": START,
            "opponents": len(extra),
            "opponent_sha256": hashlib.sha256("\n".join(extra).encode()).hexdigest(),
            "games": "".join(results),
        },
    )


def estimate(values):
    rng = np.random.default_rng(0)
    draws = rng.choice(values, (5000, len(values))).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return [round(100 * x, 3) for x in (values.mean(), low, high)]


def scores(lines, count):
    if len(lines) != count * 4 * 2 or set(lines) - set("WLDX"):
        raise ValueError("Bad panel")
    return np.array([points(x) for x in lines]).reshape(4, count, 2)


def choose(practice, n, both):
    # Break ties in draft order, as in duo_cup.evaluate. Single legs alternate
    # seats across opponents; all four candidates get the same seats and seeds.
    if both:
        means = practice[:, :, :n, :].mean(axis=(2, 3))
    else:
        j = np.arange(n)
        means = practice[:, :, j, j % 2].mean(axis=2)
    return means.argmax(axis=1), (means == means.max(axis=1, keepdims=True)).sum(axis=1)


def split_sensitivity(all_scores):
    # Each cup contains four proposals against the same twelve opponents.
    # Reserve the complement as test. Average splits *inside* each cup.
    legs = all_scores.mean(axis=-1)
    base = legs.mean(axis=(1, 2))
    n = legs.shape[-1]
    total = legs.sum(axis=-1, keepdims=True)
    estimates, means = {}, {}
    for k in (1, 2, 4, 8):
        combos = np.array(list(combinations(range(n), k)))
        masks = np.zeros((len(combos), n))
        masks[np.arange(len(combos))[:, None], combos] = 1
        rehearsal = legs @ masks.T
        test = (total - rehearsal) / (n - k)
        leaders = rehearsal == rehearsal.max(axis=1, keepdims=True)
        pick = rehearsal.argmax(axis=1)
        winner = np.take_along_axis(test, pick[:, None], axis=1)[:, 0]
        random_tie = (test * leaders).sum(axis=1) / leaders.sum(axis=1)
        means[f"{k}x2"] = winner.mean(axis=1)
        estimates[f"{k}x2"] = {
            "splits": len(combos),
            "score_pct": estimate(winner.mean(axis=1)),
            "minus_first_pp": estimate(winner.mean(axis=1) - legs[:, 0].mean(axis=1)),
            "minus_random_pp": estimate(winner.mean(axis=1) - base),
            "random_tie_minus_random_pp": estimate(random_tie.mean(axis=1) - base),
        }
        if k in (4, 8):
            # Average all balanced assignments of one seat per practice opponent.
            delta = (all_scores[..., 0] - all_scores[..., 1]) / 2
            gain = np.zeros_like(base)
            assignments = list(combinations(range(k), k // 2))
            for plus in assignments:
                signs = np.full(k, -1)
                signs[list(plus)] = 1
                rules = masks.copy()
                rules[np.arange(len(combos))[:, None], combos] = signs
                one_seat = rehearsal + delta @ rules.T
                idx = one_seat.argmax(axis=1)
                gain += np.take_along_axis(test, idx[:, None], axis=1)[:, 0].mean(
                    axis=1
                )
            means[f"{k}x1"] = gain / len(assignments)
            estimates[f"{k}x1"] = {
                "splits": len(combos),
                "seat_assignments": len(assignments),
                "score_pct": estimate(means[f"{k}x1"]),
            }
    estimates["differences_pp"] = {
        a + "-" + b: estimate(means[a] - means[b])
        for a, b in [("4x1", "2x2"), ("8x1", "4x2"), ("8x2", "2x2")]
    }
    return estimates


def summarize(path):
    rows, _ = inputs()
    data = read(path)
    games = data["games"]
    if (
        data["source"] != originals()
        or data["seed"] != SEED
        or data["start"] != START
        or len(games) != len(rows) * 80
    ):
        raise ValueError("Stale extension")
    old = np.stack([scores("".join(r["practice"]), 2) for r in rows])
    new = np.stack([scores(games[i : i + 80], 10) for i in range(0, len(games), 80)])
    practice = np.concatenate((old, new[:, :, :6]), axis=2)
    test = new[:, :, 6:].mean(axis=(2, 3))
    parity, n = 0, 0
    for i, r in enumerate(rows):
        for j, line in {0: r["first"], r["selected"]: r["best"]}.items():
            start = i * 80 + j * 20 + 12
            parity += sum(
                a != b for a, b in zip(games[start : start + 4], line, strict=True)
            )
            n += len(line)
    by_cup = np.arange(len(rows))
    base = test[:, 0]
    uniform = test.mean(axis=1)
    values, report = {}, {}
    for k, both in ((2, True), (4, False), (4, True), (8, False), (8, True)):
        arm = f"{k}x{2 if both else 1}"
        picks, ties = choose(practice, k, both)
        value = values[arm] = test[by_cup, picks]
        report[arm] = {
            "tied": int((ties > 1).sum()),
            "picked_first": int((picks == 0).sum()),
            "score_pct": estimate(value),
            "minus_first_pp": estimate(value - base),
            "minus_random_pp": estimate(value - uniform),
        }
    return {
        "cups": len(rows),
        "additional_games": len(games),
        "timeouts": games.count("X"),
        "draws": games.count("D"),
        "replayed_legs": n,
        "mismatched_legs": parity,
        "original_practice_same": int((old[..., 0] == old[..., 1]).sum()),
        "original_practice_pairs": int(old[..., 0].size),
        "first_pct": estimate(base),
        "uniform_pct": estimate(uniform),
        "exploratory_all_splits": split_sensitivity(np.concatenate((old, new), axis=2)),
        "arms": report,
        "differences_pp": {
            a + "-" + b: estimate(values[a] - values[b])
            for a, b in [("4x1", "2x2"), ("8x1", "4x2"), ("8x2", "2x2")]
        },
    }


if __name__ == "__main__":
    import json

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--play", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if args.play:
        extend(args.path, args.workers)
    print(json.dumps(summarize(args.path), indent=2))
