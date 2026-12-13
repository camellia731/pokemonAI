"""Run python -B -m review.state_transfer from the project root.

Offline audit of one fixed receiver and an opponent that switches. Deliberately
varies only the producer of the condition, then resets the continuation RNG.
Does not predict full state, action values or wins. No policy or texts loaded.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import ninjask
from review.interaction_scan import abilities, edit, ex

root = Path("artifacts/phase4/league_cycle/runs/003")
plan = json.loads((root / "prepared/plan.json").read_bytes())
foe = json.loads((root / "next.json").read_bytes())["history"][0]
dex = json.loads(Path("artifacts/gen9championsbssregmd.json").read_bytes())
species = {s["id"]: s for s in dex["species"]}
raw = {}
for t in plan["pool"] + plan["history"]:
    for mon in t.split("]"):
        name, form = mon.split("|")[:2]
        raw.setdefault(form or name, mon)
actor = "archaludon"
moves = dex["learnsets"][actor]


def team(k, a, prep, m):
    used = {species[k]["baseSpecies"], species[actor]["baseSpecies"]}
    items = {raw[actor].split("|")[2]}
    result = [edit(raw[k], ability=a, empty=True, move=prep), edit(raw[actor], move=m)]
    for mon in foe.split("]"):
        name, form, item = mon.split("|")[:3]
        base = species[form or name]["baseSpecies"]
        if base not in used and item not in items:
            result.append(mon)
            used.add(base)
            items.add(item)
        if len(result) == 6:
            break
    return "]".join(result)


def start(source, m, seed=1):
    t = team(*source, m)
    if ex.DEX.team_problems(t):
        return None
    b = ninjask.Battle(ex.DEX, t, foe, seed)
    b.choose("p1", "team 123")
    b.choose("p2", "team 123")
    steps = [("switch 2", "switch 2")]
    if source[2]:
        steps.insert(0, ("move 1", "switch 3"))
    for turn, (a, c) in enumerate(steps + [("move 1", "switch 3")], 1):
        if (
            b.turn != turn
            or not b.needs_choice("p1")
            or not b.needs_choice("p2")
            or a not in b.legal_choices("p1")
            or c not in b.legal_choices("p2")
        ):
            return None
        if turn > len(steps):
            return b
        b.choose("p1", a)
        b.choose("p2", c)


def key(b):
    s = json.loads(b.projection())
    return (
        json.dumps(s["field"], sort_keys=True),
        *(
            json.dumps((side["sideConditions"], side["slotConditions"]), sort_keys=True)
            for side in s["sides"]
        ),
    )


def outcome(source, m, seed=71):
    b = start(source, m)
    assert b is not None
    b.reseed(seed)
    b.choose("p1", "move 1")
    b.choose("p2", "switch 3")
    return tuple(
        (p["species"], p["hp"], p["status"], p["item"], p["boosts"], p["volatiles"])
        for side in json.loads(b.projection())["sides"]
        for p in side["pokemon"]
        if p["isActive"]
    )


def sand():
    # Same four cells as the review. No reseeding in this replication.
    counts = Counter()
    for seed in range(1, 18):
        hp = []
        for m in ("aurasphere", "bodyslam"):
            for a in ("sandstream", "sandforce"):
                b = start(("hippowdon", a, None), m, seed)
                b.choose("p1", "move 1")
                b.choose("p2", "switch 3")
                p = json.loads(b.projection())["sides"][1]["pokemon"][0]
                hp.append((p["hp"], p["hp"] * 100 // p["maxhp"]))
        counts[tuple(x - y - z + w for x, y, z, w in zip(*hp))] += 1
    print("Sand (exact HP contrast, integer percent contrast)", counts)


def index(sources):
    return {source: key(b) for source in sources if (b := start(source, moves[0])) is not None}


def audit(label, keys):
    # Same continuation, two grouping policies. Count held-out rows only.
    reps = [{}, {}]
    errors = [Counter(), Counter()]
    for src, k in keys.items():
        row = [outcome(src, m) for m in moves]
        for j, group in enumerate((k[:1], k)):
            ref = reps[j].setdefault(group, row)
            if row != ref:
                errors[j][src] += sum(x != y for x, y in zip(row, ref, strict=True))
    for name, r, err in zip(("field", "field+side+slot"), reps, errors, strict=True):
        print(
            label,
            name,
            len(keys),
            "sources",
            len(r),
            "states",
            (len(keys) - len(r)) * len(moves),
            "checks",
            sum(err.values()),
            "mismatches",
            err.most_common(4),
        )


def abilities_at_entry(prep):
    return index(
        (k, a, prep)
        for k in raw
        if k != actor and (not prep or prep in dex["learnsets"][k])
        for a in abilities(species, k)
    )


def transfer():
    # Explore moves with one setter, then look up alternative ability setters
    # without testing the target action on them until after choosing candidates.
    lead = ("slowkinggalar", "regenerator")
    control = (*lead, "protect")
    preps = index([control] + [(*lead, m) for m in dex["learnsets"][lead[0]] if m != "protect"])
    audit("Preparation", preps)
    pool = abilities_at_entry("protect")
    sources = defaultdict(list)
    for src, k in pool.items():
        sources[k].append(src)
    print("Ability sources with neutral first turn", len(pool))
    baseline = {m: outcome(control, m) for m in moves}
    for src, k in preps.items():
        if k == preps[control] or k not in sources:
            continue
        for m in moves:
            v = outcome(src, m)
            # This probe asks about the receiver's transient conditions only.
            if v[0][-1] == baseline[m][0][-1]:
                continue
            for alt in sources[k]:
                equal = sum(outcome(src, m, i) == outcome(alt, m, i) for i in range(201, 217))
                print(src[2], m, alt[:2], "replicated", equal, "/16")


if __name__ == "__main__":
    sand()
    transfer()
    audit("Entry", abilities_at_entry(None))
