"""Post-ranking diagnostics only. No hand-picked sets enter fitting or pool search."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import ninjask

from .cover import choose_item, contexts
from .cup import evaluate
from .play import lab, match, model, result, step, write
from .roster import POOL


def item_test(task):
    path, seed = task
    rng = Random(seed)
    sid = "basculegion"
    ids = [sid, *rng.sample([x for x in POOL if x != sid], 3)]
    team = lab().team(rng, ids)
    while "choicespecs" in "]".join(team.split("]")[1:]):
        team = lab().team(rng, ids)
    physical = {m["id"] for m in lab().data["moves"] if m["category"] == "Physical"}
    moves = rng.sample(sorted(physical.intersection(lab().moves(sid))), 4)
    team = lab().validate(lab().edit(team, 0, moves=moves, item="choicespecs"))
    foes = [lab().team(rng) for _ in range(8)]
    value = model(path).evaluate
    rows = contexts(team, foes, value, rng)[sid]
    new = choose_item(team, 0, rows, value) if rows else team
    return {
        "seed": seed,
        "team": team,
        "contexts": len(rows),
        "edited": lab().validate(new),
    }


def used(team, foe, game, side, move):
    b = ninjask.Battle(lab().dex, *((foe, team) if side else (team, foe)), game["seed"])
    b.set_logging(True)
    wet = False
    for commands in game["history"]:
        mark = b.log_len()
        step(b, *commands)
        for line in b.log("p1", mark):
            if line.startswith("|-weather|"):
                wet = line.split("|")[2] == "RainDance"
            if wet and line.startswith(f"|move|p{side + 1}a: archaludon|{move}|"):
                return True
    assert result(b) == game["score"]
    return False


def rain_check(root, pool, path, seed):
    d = json.loads((root / "pairs.json").read_bytes())
    hit = next(
        (
            i
            for i, x in enumerate(d["ranked"])
            if (x["lead"], x["ability"], x["receiver"], x["move"])
            == ("pelipper", "drizzle", "archaludon", "thunder")
        ),
        None,
    )
    if hit is None:
        print(
            "Rain follow-up skipped because the original discovery was not nominated."
        )
        return
    base = d["teams"][hit]
    rest = base.split("]")[1].split("|")[4].split(",")[1:]
    rng = Random(seed)
    foes = [lab().team(rng) for _ in range(64)]
    out = {}
    for ability in ("keeneye", "drizzle"):
        for m, name in [
            ("solarbeam", "Solar Beam"),
            ("thunder", "Thunder"),
            ("electroshot", "Electro Shot"),
        ]:
            t = lab().edit(base, 0, ability=ability)
            t = lab().validate(lab().edit(t, 1, moves=[m, *rest]))
            scores = list(
                pool.map(match, [(path, t, f, seed + i) for i, f in enumerate(foes)])
            )
            rows = []
            for f, pair in zip(foes, scores, strict=True):
                for j, g in enumerate(pair):
                    lead = g["history"][0][j] == "team 12"
                    rows.append(
                        [
                            g["score"] * (1 - 2 * j),
                            lead,
                            lead and used(t, f, g, j, name),
                            g["timeout"],
                        ]
                    )
            print(
                ability,
                m,
                sum(x[0] for x in rows) / 2 + 64,
                *[sum(x[i] for x in rows) for i in range(1, 4)],
                flush=True,
            )
            out[ability + "-" + m] = {"team": t, "rows": rows, "games": scores}
    write(root / "rain.json", {"seed": seed, "foes": foes, "conditions": out})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--retest-items", action="store_true")
    cli.add_argument("--cross", action="store_true")
    args = cli.parse_args()
    path = args.root / "value-2.pt"
    with ProcessPoolExecutor(args.workers) as pool:
        if args.cross:
            # A vs B, B vs C, C vs A. Each rival completed all three edits independently.
            roots = [args.root, args.root / "b", args.root / "c"]
            for i, source in enumerate(roots):
                out = source / "cross"
                out.mkdir(exist_ok=False)
                foes = json.loads((roots[(i + 1) % 3] / "pool.json").read_bytes())[
                    "teams"
                ]
                arms = {
                    k: json.loads((source / f"test-{k}.json").read_bytes())["teams"]
                    for k in ("original", "mean", "cover", "tuned", "final")
                }
                evaluate(out, pool, path, arms, 3100700 + 1000 * i, foes)
            raise SystemExit
        if args.retest_items:
            rows = json.loads((args.root / "specs.json").read_bytes())
            out = args.root / "items"
            out.mkdir(exist_ok=False)
            arms = {
                "specs": [r["team"] for r in rows],
                "empty": [
                    lab().validate(lab().edit(r["team"], 0, item="")) for r in rows
                ],
                "edited": [r["edited"] for r in rows],
            }
            rng = Random(2500600)
            evaluate(
                out, pool, path, arms, 2500600, [lab().team(rng) for _ in range(8)]
            )
            raise SystemExit
        rows = list(pool.map(item_test, [(path, 1900100 + i) for i in range(24)]))
        print(
            "Specs",
            [(r["contexts"], r["edited"].split("|")[2]) for r in rows],
            flush=True,
        )
        write(args.root / "specs.json", rows)
        rain_check(args.root, pool, path, 2200500)
