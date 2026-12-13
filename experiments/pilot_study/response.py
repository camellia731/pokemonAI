"""Stress-test chosen trios against opponent re-selection, then allow another reply."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from pokezero.lineup_search import strategy

from .selection import ROOT, freeze, init, inputs, points, preview, read, sample


def response(task):
    (team, foe), row = task
    orders, (own, opp) = preview(team, foe)
    assert (own[0], opp[0]) == (row["picks"]["raw"], row["reply"])
    seed = row["seed"]

    def best_response(fixed, ours, offset):
        lines = own if ours else opp

        def play(options, start, n):
            cards = [(a, fixed) if ours else (fixed, a) for a in options]
            return dict(
                zip(
                    options,
                    sample(team, foe, orders, cards, seed + start, n, scouting=True),
                    strict=True,
                )
            )

        scout = play(lines, offset, 4)
        complete = [a for a in lines if "X" not in scout[a]]
        finalists = sorted(complete, key=lambda a: points(scout[a]), reverse=ours)[:4]
        follow = play(finalists, offset + 10, 8)
        best = (max if ours else min)(
            (a for a in finalists if "X" not in follow[a]),
            key=lambda a: points(follow[a]),
        )
        return {"scout": scout, "follow": follow, "best": best}

    # Both sides can study the other policy offline. Neither sees the command
    # actually selected by the opponent on a simultaneous test turn.
    attack = best_response(row["picks"]["full"], False, 200)
    defend = best_response(attack["best"], True, 300)
    return {"id": row["id"], "attack": attack, "defend": defend}


def grid(task):
    (team, foe), selection, reply, cols = task
    orders, _ = preview(team, foe)
    picks = selection["picks"]
    rows = list(
        dict.fromkeys(
            [picks["raw"], picks["lead"], picks["full"], reply["defend"]["best"]]
        )
    )
    cards = list(product(rows, cols))
    seed = selection["seed"]
    fit = sample(team, foe, orders, cards, seed + 400, 8)
    return {"id": selection["id"], "rows": rows, "cols": cols, "fit": fit}


def policy(table):
    matrix = payoff(table, "fit")
    own, value = strategy(matrix)
    foe, opposite = strategy(-matrix.T)
    assert abs(value + opposite) < 1e-7
    return {"own": own.tolist(), "foe": foe.tolist(), "value": value}


def payoff(table, key):
    scores = [points(s) / len(s) for s in table[key]]
    return np.asarray(scores).reshape(len(table["rows"]), len(table["cols"]))


def check(task):
    (team, foe), selection, table = task
    orders, _ = preview(team, foe)
    cards = list(product(table["rows"], table["cols"]))
    audit = sample(team, foe, orders, cards, selection["seed"] + 500, 8, True)
    return {**table, "audit": audit}


def main():
    pairs = inputs()
    chosen = read(ROOT / "selection.json")
    assert [r["id"] for r in chosen] == list(range(len(pairs)))
    with ProcessPoolExecutor(max_workers=4, initializer=init) as pool:
        answers = []
        for r in pool.map(response, zip(pairs, chosen, strict=True)):
            answers.append(r)
            print(r["id"], r["attack"]["best"], r["defend"]["best"], flush=True)
        freeze(ROOT / "responses.json", answers)

        columns = []
        for i in range(0, len(chosen), 2):
            # The opponent pool is identical for the two team versions.
            cols = [r["reply"] for r in chosen[i : i + 2]] + [
                r["attack"]["best"] for r in answers[i : i + 2]
            ]
            columns.extend([list(dict.fromkeys(cols))] * 2)
        tables = list(pool.map(grid, zip(pairs, chosen, answers, columns, strict=True)))
        for table in tables:
            table.update(policy(table))
        freeze(ROOT / "policies.json", tables)
        tested = list(pool.map(check, zip(pairs, chosen, tables, strict=True)))
        freeze(ROOT / "audit.json", tested)


if __name__ == "__main__":
    main()
