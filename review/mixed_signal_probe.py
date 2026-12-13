"""Replay every mixed1 Search cup under the same generation's Raw pilot."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from experiments.cycle_live.selfplay_report import _signals
from pokezero.cycle_runner import digest, files_at, freeze, read
from pokezero.duo_cup import points
from pokezero.mini_cup import INPUT, engine
from pokezero.selfplay_cup import play_pairs, standings
from review.mixed_budget_probe import RUN, estimate
from review.mixed_context_probe import decode


def block(gen):
    return RUN / f"step-{gen * 16:04d}"


def searches(gen):
    return [r for r in decode(block(gen) / "games.jsonl.gz") if r["search"]]


def replay(gen):
    torch.set_num_threads(2)
    files = files_at(INPUT)
    if gen > 1:
        files["player"] = block(gen - 1) / "player.pt"
    if digest(files["player"]) != read(block(gen) / "distill.json")["inputs"]["player"]:
        raise ValueError("Not the pilot used for these games")
    dex, pilot = engine(files)
    results = {}
    for row in searches(gen):
        pairs = [p for group in row["teams"] for p in combinations(group, 2)]
        cards = [(a, b, row["start"] + i) for i, (a, b) in enumerate(pairs)]
        results[str(row["step"])] = play_pairs(dex, pilot, cards)
    return results


def summarize(results):
    report = {k: Counter() for k in ("open", "limited", "all")}
    scores, leader_gains = [], []
    raw = RUN.parent / "mixed1_raw/step-0016/games.jsonl.gz"
    control = next(r for r in decode(raw) if r["step"] == 4)
    for gen in range(1, 9):
        for row in searches(gen):
            x, y = row["games"], results[str(row["step"])]
            if row["step"] == 4:
                if any(
                    control[k] != row[k] for k in ("teams", "start", "format", "guest")
                ):
                    raise ValueError("Unexpected first Raw comparison")
                report["raw_control_differences"] = sum(
                    a != b for a, b in zip(y, control["games"], strict=True)
                )
            n = 4 + int(row["guest"] is not None)
            width = n * (n - 1)
            if len(x) != len(y) or len(x) != width * len(row["teams"]):
                raise ValueError("Incomplete cup")
            for i in range(0, len(x), width):
                a, b = x[i : i + width], y[i : i + width]
                sx, sign_a = _signals(a, n)
                sy, sign_b = _signals(b, n)
                sign = sign_a * sign_b
                ax, by = [
                    np.array(list(map(points, standings(s, n)[:4]))) for s in (a, b)
                ]
                scores.append((ax - ax.mean(), by - by.mean()))
                # Same opponents. Measure ranking transfer, not out-of-sample strength.
                leader_gains.append(ax[by == by.max()].mean() - ax.mean())
                stats = Counter(
                    games=width,
                    flips=sum({p, q} == {"W", "L"} for p, q in zip(a, b)),
                    raw_timeouts=b.count("X"),
                    search_timeouts=a.count("X"),
                    cups=1,
                    disjoint_leaders=int(sx.isdisjoint(sy)),
                    proposals=4,
                    opposite_sign=int((sign < 0).sum()),
                    same_sign=int((sign > 0).sum()),
                    either_zero=int((sign == 0).sum()),
                )
                report[row["format"]].update(stats)
                report["all"].update(stats)
    score = np.array(scores).transpose(1, 0, 2).reshape(2, -1)
    report["centered_score_correlation"] = float(np.corrcoef(score)[0, 1])
    report["raw_leader_search_gain_pp"] = estimate(
        np.array(leader_gains).reshape(16, 12).mean(1)
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()
    if args.play:
        if args.path.exists():
            raise FileExistsError(args.path)
        with ProcessPoolExecutor(3) as pool:
            freeze(
                args.path,
                {k: v for r in pool.map(replay, range(1, 9)) for k, v in r.items()},
            )
    print(json.dumps(summarize(read(args.path)), indent=2))
