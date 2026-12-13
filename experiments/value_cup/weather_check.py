"""Revisit the Torkoal hypothesis on the saved 4-pick-2 screen, separately from Gen 8."""

import argparse
import json
from pathlib import Path
from random import Random

import numpy as np

from pokezero.cycle_runner import freeze, read

from .pairs import _leaf, _scores
from .play import lab, model


def audit(root):
    p = read(root / "pairs.json")
    rng, env, value = Random(p["seed"]), lab(), model(root / "value-2.pt")
    foes = p["foes"]
    if [env.team(rng) for _ in foes] != foes:
        raise ValueError("Practice teams changed")
    seeds = [rng.randrange(2**31) for _ in foes]
    team = next(
        t for t in p["teams"] if t.startswith("pelipper|") and "]archaludon|" in t
    )
    abilities, moves = env.abilities("pelipper"), env.moves("archaludon")
    order = [m.split("|")[0] for m in team.split("]")]
    order[0], order[1] = order[1], order[0]
    initial = (
        env.team(Random(f"{p['seed']}/archaludon"), order).split("|")[4].split(",")
    )
    variants = [
        env.edit(
            env.edit(team, 0, ability=a),
            1,
            moves=[m, *[x for x in initial if x != m][:3]],
        )
        for a in abilities
        for m in moves
    ]

    def column(foe, seed):
        leaves = [_leaf(env.dex, t, foe, seed) for t in variants]
        if any(b is None for b in leaves):
            raise ValueError("Unexpected unplayable command")
        values = value.evaluate(leaves).astype(float).reshape(len(abilities), -1)
        return values, leaves

    cols = [column(f, s) for f, s in zip(foes, seeds, strict=True)]
    a, m = abilities.index("drizzle"), moves.index("electroshot")

    def metrics(values):
        q = np.mean(values, axis=0)
        scores, control, best, _ = _scores(q)
        return {
            "value": q[a, m],
            "score": scores[a, m],
            "best": moves[best[a]],
            "control_peak": q[control[a], best[control[a]]],
        }

    q = [c[0] for c in cols]
    result = {"original": metrics(q), "foes": []}
    saved = next(d for d in p["diagnostic"] if d["lead"] == "pelipper")
    for k in ("score", "control_peak", "value"):
        if not np.isclose(result["original"][k], saved[k]):
            raise ValueError("Failed to reproduce the original result")
    for i, (values, leaves) in enumerate(cols):
        s = json.loads(leaves[a * len(moves) + m].projection())
        result["foes"].append(
            {
                "foe": foes[i].split("|")[0],
                "weather": s["field"]["weather"],
                "hp": s["sides"][1]["pokemon"][0]["hp"],
                "electroshot": values[a, m],
                "thunder": values[a, moves.index("thunder")],
                "solarbeam": values[
                    abilities.index("keeneye"), moves.index("solarbeam")
                ],
                "omit": metrics(q[:i] + q[i + 1 :]),
            }
        )
    for i, ability in ((1, "snowcloak"), (2, "whitesmoke")):
        changed = env.edit(foes[i], 0, ability=ability)
        v, _ = column(env.validate(changed), seeds[i])
        result[ability] = metrics(q[:i] + [v] + q[i + 1 :])
    freeze(root / "weather_check.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    audit(**vars(cli.parse_args()))
