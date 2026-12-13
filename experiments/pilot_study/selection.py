"""Offline preview comparisons. Fix both Raw pilots and separate picking from scoring."""

from concurrent.futures import ProcessPoolExecutor

import torch

import ninjask
from pokezero.lineup_search import preview_orders

from .run import FILES, OUT, freeze, hashes, load, play, read

ROOT = OUT / "selection"
REVIEW = (4, 10, 15, 29, 37)


def inputs():
    design = read(OUT / "design.json")
    assert hashes(FILES) == design["inputs"]
    prior = read(OUT / "lead_check.json")["scores"]

    def wins(i, order):
        start = 64 + (i - 2) * 4
        return prior[order][start : start + 4].count("W")

    assert (
        tuple(
            i
            for i in range(2, 40)
            if wins(i, "624") > max(wins(i, t) for t in ("124", "214", "412"))
        )
        == REVIEW
    )
    cases = [(design["train"][0], design["panels"][0][i]) for i in REVIEW]
    # Offset past the eight opponents previously used per evaluation team.
    cases.extend((r, design["panels"][1][i + 8]) for i, r in enumerate(design["test"]))
    return [(r[k], foe) for r, foe in cases for k in ("parent", "team")]


def init():
    global dex, pilot
    torch.set_num_threads(2)
    dex = ninjask.Dex.load(str(FILES["format_json"]))
    pilot = load(FILES["player"])


def preview(team, foe):
    return preview_orders(dex, pilot, team, foe)


def sample(team, foe, orders, cards, seed, n, paired=False, *, scouting=False):
    """Use common draws across preview options. Mirror the same seed only at audit."""
    games = []
    for own, opp in cards:
        a, b = orders.index(own), orders.index(opp)
        for k in range(n):
            legs = [(team, foe, seed + k, a, b), (foe, team, seed + k, b, a)]
            games.extend(legs if paired else [legs[k % 2]])
    size = n * (2 if paired else 1)
    assert size % 2 == 0

    def finish(group):
        scores = play(dex, group, pilot)[0]
        if "X" in scores and not scouting:
            # Replay exactly the same batch, including its original opponents and RNG.
            extended = play(dex, group, pilot, turn_limit=1000)[0]
            assert all(
                a == b or a == "X" for a, b in zip(scores, extended, strict=True)
            )
            for i, outcome in enumerate(scores):
                if outcome == "X":
                    print("extended", group[i][2:], extended[i], flush=True)
            return extended
        return scores

    scores = "".join(finish(games[i : i + 192]) for i in range(0, len(games), 192))
    if len(scores) != len(cards) * size or ("X" in scores and not scouting):
        raise RuntimeError("Missing result or truncated battle")
    return [scores[i : i + size] for i in range(0, len(scores), size)]


def points(s):
    if "X" in s:
        raise ValueError("Unfinished trials are not scores")
    return s.count("W") + s.count("D") / 2


def optimize(task):
    j, (team, foe) = task
    seed = 610000 + (j // 2) * 1000
    orders, (own, opp) = preview(team, foe)
    raw, reply = own[0], opp[0]

    def run(lines, offset, n, paired=False):
        return dict(
            zip(
                lines,
                sample(
                    team,
                    foe,
                    orders,
                    [(a, reply) for a in lines],
                    seed + offset,
                    n,
                    paired,
                ),
                strict=True,
            )
        )

    # Stable sorting breaks ties by the public preview prior.
    scout = run(own, 0, 4)
    ranking = sorted(own, key=lambda x: points(scout[x]), reverse=True)
    trio = [t for t in own if set(t) == set(raw)]
    finalists = ranking[:4]
    choices = {"raw": raw}
    check = j // 2 < len(REVIEW)
    if check and j % 2:
        without = [t for t in ranking if "6" not in t][:4]
    else:
        without = []
    follow = run(list(dict.fromkeys(finalists + trio + without)), 10, 8)

    def best(options):
        return max(options, key=lambda t: points(follow[t]))

    choices.update(lead=best(trio), full=best(finalists))
    if without:
        choices.update(
            without=best(without), kommoo="624", base1="124", base2="214", base4="412"
        )
    if check and REVIEW[j // 2] == 10:
        choices["example"] = "134" if j % 2 else "123"
    audit = run(list(dict.fromkeys(choices.values())), 100, 16, True)
    return {
        "id": j,
        "seed": seed,
        "reply": reply,
        "scout": scout,
        "follow": follow,
        "picks": choices,
        "audit": audit,
    }


def execute(fn, tasks, name):
    with ProcessPoolExecutor(max_workers=4, initializer=init) as pool:
        rows = []
        for r in pool.map(fn, tasks):
            rows.append(r)
            print(
                name,
                len(rows),
                r["picks"],
                {t: points(r["audit"][t]) for t in r["audit"]},
                flush=True,
            )
    freeze(ROOT / (name + ".json"), rows)


if __name__ == "__main__":
    execute(optimize, enumerate(inputs()), "selection")
