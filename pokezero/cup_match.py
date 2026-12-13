"""Compare full-pool teams using the league's normal six-world player, without publishing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from random import Random

import numpy as np
import torch

from pokezero.cycle_runner import Runner, digest, files_at, freeze, hashes, read
from pokezero.direct_draft import load_drafter
from pokezero.duo_battle import validate_team
from pokezero.duo_cup import points
from pokezero.duo_draft import propose
from pokezero.mini_cup import INPUT, POOL, _games, _init
from pokezero.teams import parse_packed_team

PRACTICE = Path("experiments/cycle_live/inputs/panel.json")
LEAGUE = POOL.parents[1] / "next.json"
N = 96
K = 16


def practice_pick(exe, teams, practice, seed):
    """Play identical opponents and seeds in both seats, breaking ties by proposal order."""
    blocks = [[(team, opp, seed + i) for i, opp in enumerate(practice)] for team in teams]
    results = list(exe.map(partial(_games, allow_timeout=True), blocks))
    if len(results) != len(teams) or any(len(row) != 2 * len(practice) for row in results):
        raise ValueError("Incomplete practice results")
    best = max(range(len(teams)), key=lambda i: points(results[i]))
    return best, results


def pick_local(teams, inputs, seed):
    """Pick one generated six locally. No league opponents or Modal jobs."""
    practice = Random(seed).sample(read(PRACTICE), 16)
    with ProcessPoolExecutor(
        min(len(teams), 4), initializer=_init, initargs=(files_at(inputs),)
    ) as exe:
        return practice_pick(exe, teams, practice, seed)


def prepare(out, challenger, inputs, seed, workers):
    """No test scores are available to the pickers. Freeze both picks before Search."""
    files = files_at(inputs)
    league = read(LEAGUE)["history"]
    practice = Random(seed).sample(read(PRACTICE), 16)
    if set(practice) & set(league):
        raise ValueError("Practice panel overlaps the league")
    sources = {"before": inputs / "drafter.pt", "after": challenger / "drafter.pt"}
    manifest = {
        "seed": seed,
        "models": hashes(sources),
        "pilot": hashes(files),
        "opponents": hashes({"league": LEAGUE, "practice": PRACTICE}),
        "n": N,
        "k": K,
    }
    freeze(out / "manifest.json", manifest)
    path = out / "picks.json"
    if path.exists():
        return read(path)
    data = {"practice": practice, "league": league}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(files,)) as exe:
        for tag, source in sources.items():
            index, model = load_drafter(files, source, "cpu")
            world = list(index.legal_species)
            teams, _ = propose(model, index, [""] * N, [world] * N, seed, size=6)
            for team in teams + practice + league:
                validate_team(index.helper.dex, index.helper, team.split("]"), 6)
            best, results = practice_pick(exe, teams[:K], practice, seed)
            data[tag] = {"teams": teams, "results": results, "selected": best}
            print(tag, "practice leader", best, points(results[best]), flush=True)
    freeze(path, data)
    return data


def schedule(data, files, seed):
    """96 direct pairings, then two seeds against each incumbent for both winners."""
    before, after = data["before"], data["after"]
    registry = {}

    def key(team):
        return registry.setdefault(team, f"t{len(registry)}")

    cards = [
        [key(a), key(b), seed + i]
        for i, (a, b) in enumerate(zip(after["teams"], before["teams"], strict=True))
    ]
    n = len(cards)
    for j, foe in enumerate(data["league"]):
        for repeat in range(2):
            for player in (before, after):
                cards.append(
                    [key(player["teams"][player["selected"]]), key(foe), seed + n + 2 * j + repeat]
                )
    return {
        "phase": "cup",
        "worlds": 6,
        "hashes": hashes(files),
        "cards": cards,
        "teams": {v: k for k, v in registry.items()},
    }


def summarize(data, records):
    """Pair seats when estimating direct gains and group both repeats per league team."""
    n = len(data["after"]["teams"])

    def stats(rows):
        scores = [s for r in rows for s in r["scores"]]
        return {
            "games": len(scores),
            "wins": scores.count(1.0),
            "draws": scores.count(0.5),
            "losses": scores.count(0.0),
            "points": float(np.mean(scores)),
        }

    def estimate(delta):
        draws = np.random.default_rng(0).choice(delta, (5000, len(delta))).mean(1)
        return {
            "mean": float(np.mean(delta)),
            "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
        }

    result = {"direct_after": stats(records[:n])}
    result["direct_score"] = estimate([np.mean(r["scores"]) for r in records[:n]])
    panel = records[n:]
    for i, tag in enumerate(("before", "after")):
        teams = data[tag]["teams"]
        unique = {tuple(sorted(m.species for m in parse_packed_team(t))) for t in teams}
        result[tag] = {"distinct_sixes": len(unique), "league": stats(panel[i::2])}
    paired = np.array([np.mean(r["scores"]) for r in panel]).reshape(len(data["league"]), 2, 2)
    result["league_gain"] = estimate((paired[:, :, 1] - paired[:, :, 0]).mean(1))
    return result


def run(challenger, out, backend, *, inputs=INPUT, seed=18234, workers=6):
    torch.set_num_threads(2)
    if backend == "verify":
        for name in ("manifest.json", "picks.json", "jobs/cup/request.json", "summary.json"):
            if not (out / name).is_file():
                raise FileNotFoundError(out / name)
    data = prepare(out, challenger, inputs, seed, min(workers, 4))
    spec = schedule(data, files_at(inputs), seed + 2**24)
    records = Runner(out, backend, workers).job(spec, source=inputs)
    result = summarize(data, records)
    result["evidence"] = digest(out / "jobs/cup/result/scores.json")
    freeze(out / "summary.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("challenger", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--backend", choices=("verify", "modal", "cpu", "cuda"), default="verify")
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--seed", type=int, default=18234)
    print(run(**vars(cli.parse_args())))
