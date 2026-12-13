"""Offline sensitivity checks. Run python -m review.interaction_scan from the repo root.

Only the fixtures below know about specific teams or action sequences. A result
means a change in a trace, not an improvement in play. No model is loaded.
"""

import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import ninjask
from review import counterplay_probe as ex


def trace(lines):
    """Separate occurrence, acting side/order and generic numeric fractions.
    Drop textual payloads (including names). An absent coordinate is zero.
    """
    seq = Counter()
    out = {}
    for line in lines:
        fields = line.split("|")
        if len(fields) < 2 or not fields[1]:
            continue
        op = fields[1]
        n = seq[op]
        seq[op] += 1
        side = fields[2][:2] if len(fields) > 2 and fields[2][:2] in ("p1", "p2") else "-"
        out[op, n, side, "event"] = 1
        for i, val in enumerate(fields[2:]):
            token = val.partition(" ")[0]
            if "/" in token and token.count("/") == 1:
                a, b = token.split("/")
                if a.isdigit() and b.isdigit() and int(b):
                    out[op, n, side, i] = 100 * int(a) / int(b)
    return out


def difference(x, y):
    return frozenset(
        (k, x.get(k, 0) - y.get(k, 0)) for k in x.keys() | y.keys() if x.get(k, 0) != y.get(k, 0)
    )


def interaction(x, y):
    return {(k, 1 if v > 0 else -1) for k, v in difference(dict(x), dict(y))}


def measure(case, seed):
    team, foe, ours, theirs = case
    b = ninjask.Battle(ex.DEX, team, foe, seed)
    b.set_logging(True)
    b.choose("p1", "team 123")
    b.choose("p2", "team 123")
    for turn, (a, c) in enumerate(zip(ours, theirs, strict=True), 1):
        if (
            b.turn != turn
            or not b.needs_choice("p1")
            or not b.needs_choice("p2")
            or a not in b.legal_choices("p1")
            or c not in b.legal_choices("p2")
        ):
            return None
        mark = b.log_len()
        b.choose("p1", a)
        b.choose("p2", c)
    return trace(b.log("spectator", mark))


def scan(cases, seeds):
    """Compare two X options across Y settings, then check on new seeds.

    Use the most common last-turn log difference as a baseline (first in
    input order if tied). Keep any coordinate that retains its sign over
    the whole check panel. This descriptive filter can miss stochastic
    effects. It is not a significance test or a score for the team.
    """
    first = {k: measure(case, 1) for k, case in cases.items()}
    hits = []
    found = 0
    for x, y in combinations(dict.fromkeys(a for a, _ in cases), 2):
        diffs = {
            b: difference(t, first[y, b])
            for (a, b), t in first.items()
            if a == x and t is not None and first.get((y, b)) is not None
        }
        if not diffs:
            continue
        mode = Counter(diffs.values()).most_common(1)[0][0]
        ref = next(b for b, d in diffs.items() if d == mode)
        for b, delta in diffs.items():
            stable = interaction(delta, mode)
            if not stable:
                continue
            found += 1
            for seed in seeds:
                a1, a2, c1, c2 = [measure(cases[u, v], seed) for u in (x, y) for v in (b, ref)]
                if None in (a1, a2, c1, c2):
                    stable.clear()
                    break
                stable &= interaction(difference(a1, c1), difference(a2, c2))
                if not stable:
                    break
            if stable:
                hits.append((x, y, b, ref, sorted(map(str, stable))))
    return sum(t is not None for t in first.values()), found, hits


def edit(mon, ability=None, move=None, empty=False):
    z = mon.split("|")
    if ability:
        z[3] = ability
    if empty:
        z[2] = ""
    if move:
        z[4] = ",".join(list(dict.fromkeys([move] + z[4].split(",")))[:4])
    return "|".join(z)


def abilities(sp, k):
    return [re.sub("[^a-z0-9]", "", a.lower()) for a in dict.fromkeys(sp[k]["abilities"].values())]


def main():
    p = Path("artifacts/phase4/league_cycle/runs/003")
    d = json.loads((p / "prepared/plan.json").read_bytes())
    hist = json.loads((p / "next.json").read_bytes())["history"]
    fmt = json.loads(Path("artifacts/gen9championsbssregmd.json").read_bytes())
    species = {r["id"]: r for r in fmt["species"]}
    raw = {}
    for t in d["pool"] + d["history"]:
        for m in t.split("]"):
            raw.setdefault(m.split("|")[1] or m.split("|")[0], m)
    actor = "archaludon"
    valid = possible = 0
    results = {}
    for k, mon in raw.items():
        used = {species[k]["baseSpecies"], species[actor]["baseSpecies"]}
        if len(used) < 2:
            continue
        items = {raw[actor].split("|")[2]}
        tail = []
        for m in hist[0].split("]"):
            sid, form, item = m.split("|")[:3]
            base = species[form or sid]["baseSpecies"]
            if base not in used and item not in items:
                tail.append(m)
                used.add(base)
                items.add(item)
            if len(tail) == 4:
                break
        group = {}
        for a in abilities(species, k):
            for m in fmt["learnsets"][actor]:
                t = "]".join([edit(mon, ability=a, empty=True), edit(raw[actor], move=m), *tail])
                if ex.DEX.team_problems(t):
                    continue
                group[a, m] = (t, hist[0], ["switch 2", "move 1"], ["switch 2", "switch 3"])
        n, count, hits = scan(group, range(2, 18))
        valid += n
        possible += count
        if hits:
            results[k] = hits
    print(
        "Grid, valid trials / contrasts / replicated contrasts",
        valid,
        possible,
        sum(map(len, results.values())),
    )
    for k, rows in results.items():
        print(k, [x[:4] for x in rows])

    # Two different responses to the same switch. Vary every available
    # first move. Then check the union of hits against one shared control.
    panels = {}
    picked = set()
    lead, *back = d["pool"][58].split("]")
    for attack in ["move 2", "move 1"]:
        group = {}
        for m in fmt["learnsets"][lead.split("|")[0]]:
            t = "]".join([edit(lead, move=m), *back])
            if ex.DEX.team_problems(t):
                continue
            for into in ("switch 2", "switch 3"):
                group[into, m] = (
                    t,
                    hist[0],
                    ["move 1", into, "move 1"],
                    ["switch 3", "switch 2", attack],
                )
        n, c, hits = scan(group, range(2, 66))
        panels[attack] = group
        picked.update(v[2] for v in hits)
        print("Follow-up", attack, n, c, [(v[2], v[3]) for v in hits])
    for attack, panel in panels.items():
        for move in sorted(picked):
            g = {k: v for k, v in panel.items() if k[1] in ("protect", move)}
            n, _, hits = scan(g, range(2, 66))
            print("Vs protect", attack, move, n, hits)

    cov = "]".join([ex.PELI, raw["hydreigon"], raw["aegislash"], ex.MIMIKYU, ex.GARCHOMP, ex.ARCH])
    assert not ex.DEX.team_problems(cov)
    attacks = [f"move {i}" for i in range(1, 5)]
    pivot = {(a, b): (cov, ex.FOE, [a], [b]) for a in ("switch 2", "switch 3") for b in attacks}
    ret = {}
    for a in abilities(species, "toxapex"):
        members = ex.ORIGINAL.split("]")
        members[1] = edit(members[1], ability=a)
        t = "]".join(members)
        assert not ex.DEX.team_problems(t)
        for b in attacks + ["switch 2"]:
            ret[a, b] = (t, ex.FOE, ["switch 2", b, b], ["move 4", "move 3", "move 3"])
    setup = {
        (a, b): (ex.ORIGINAL, ex.FOE, ["switch 2", b, "move 1"], [a, "move 3", "move 4"])
        for a in attacks
        for b in attacks
    }
    for name, group in [("Switch", pivot), ("Return", ret), ("Setup", setup)]:
        n, c, hits = scan(group, range(2, 66))
        print(name, n, c, len(hits))
        for hit in hits:
            print(*hit[:4], hit[4][:4])


if __name__ == "__main__":
    main()
