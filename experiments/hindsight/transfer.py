"""Look for replacements with the same observed change, using legal team edits only."""

import json

from experiments.condition_search.discover import sid

from .mine import contrast, score_edits
from .replay import replay


def required(game, case, actor):
    used = [p[3] for p, _ in game["steps"][: case["step"]] if p and p[1] == actor]
    if game["steps"][case["step"]][0][1] == actor:
        used.extend(case["actions"])
    for side in ("low", "high"):
        for e in case[side]["edits"]:
            if e["kind"] == "action" and e["to"][1] == actor:
                used.append(e["to"][3])
    return {c.split()[1] for c in used if c.startswith("move ")}


def new_moves(lab, game, case, at):
    # Protect the moves needed to reproduce either history and compare the same two actions.
    actor = game["steps"][at][0][1]
    mons = game["team"].split("]")
    pos = next(i for i, m in enumerate(mons) if m.split("|")[0] == actor)
    active = mons[pos]
    keep = required(game, case, actor)
    original = active.split("|")[4].split(",")
    slot = next((k for k, m in enumerate(original) if m not in keep), None)
    if slot is None:
        return
    for m in lab.fmt["learnsets"][sid(active)]:
        if m not in original:
            yield {"kind": "move", "at": pos, "slot": slot, "to": m}


def paired(lab, pilot, game, case, pairs, seeds, stats):
    pairs = list(pairs)
    unique = {json.dumps(e): e for pair in pairs for e in pair}
    scores = score_edits(lab, pilot, game, case["step"], list(unique.values()), seeds, stats)
    lookup = {json.dumps(r["edits"]): r for r in scores}
    for lo, hi in pairs:
        x = lookup.get(json.dumps(lo))
        y = lookup.get(json.dumps(hi))
        if x and y:
            yield x, y


def new_followups(lab, pilot, game, case, seeds, stats):
    """An uncarried move must win against the actual alternatives in the changed context."""
    target = case["step"]
    pairs = [
        ([m] + case["low"]["edits"], [m] + case["high"]["edits"])
        for m in new_moves(lab, game, case, target)
    ]
    rows = []
    for x, y in paired(lab, pilot, game, case, pairs, seeds, stats):
        for a, b in ((x, y), (y, x)):
            z = contrast(a, b)
            if z and z["actions"][1].split()[:2] == ["move", x["edits"][0]["to"]]:
                rows.append(dict(game=case["game"], step=target, **z))
    return rows


def alternatives(lab, game, case):
    """Vary the earlier command. Test both known choices and a new move in one free slot."""
    low, high = case["low"]["edits"], case["high"]["edits"]
    change = (low + high)[0]
    k, i = change["kind"], change["at"]
    if k == "action":
        original = game["steps"][i][0]
        chosen = [s[0]["to"] if s else original for s in (low, high)]
        node = next(n for n in replay(lab.dex, game) if n.step == i)
        for cmd in node.labels:
            if cmd not in chosen:
                yield low, [{"kind": k, "at": i, "to": cmd}]
        if not original[2]:
            suffix = " mega" if chosen[1][3].endswith(" mega") else ""
            for m in new_moves(lab, game, case, i):
                cmd = [*original[:3], "move " + m["to"] + suffix]
                yield [m] + low, [m, {"kind": k, "at": i, "to": cmd}]
    elif k in ("ability", "item"):
        field = 3 if k == "ability" else 2
        mon = game["team"].split("]")[i]
        ids = (
            lab.skills[sid(mon)]
            if k == "ability"
            else sorted(
                {
                    m.split("|")[2]
                    for m in lab.raw.values()
                    if not lab.helper.items_by_id.get(m.split("|")[2], {}).get("megaStone")
                }
            )
        )
        for v in ids:
            if v not in (mon.split("|")[field], change["to"]):
                yield low, [{"kind": k, "at": i, "to": v}]


def substitutes(lab, game, case):
    """Change the actor of A in BOTH arms. Keep its nickname as the stable role identifier."""
    low, high = case["low"]["edits"], case["high"]["edits"]
    change = (low + high)[0]
    mons = game["team"].split("]")
    pos = change["at"]
    if change["kind"] == "action":
        actor = change["to"][1]
        pos = next(i for i, m in enumerate(mons) if m.split("|")[0] == actor)
    elif change["kind"] != "item":
        return
    old = mons[pos].split("|")
    needed = required(game, case, old[0])
    used = {lab.helper.base_species_key(sid(m)) for m in mons}
    for species, raw in lab.raw.items():
        if lab.helper.base_species_key(species) in used:
            continue
        if not needed.issubset(lab.fmt["learnsets"][species]):
            continue
        z = raw.split("|")
        z[0], z[1], z[2] = old[0], species, old[2]
        z[4] = ",".join(list(dict.fromkeys(sorted(needed) + z[4].split(",")))[:4])
        e = {"kind": "member", "at": pos, "to": "|".join(z)}
        yield [e] + low, [e] + high


def transfer(lab, pilot, game, case, seeds, stats, source=alternatives):
    """Look for a second preparation reproducing the directed differences on this trace."""
    rows = []
    for x, y in paired(lab, pilot, game, case, source(lab, game, case), seeds, stats):
        z = contrast(x, y, case["actions"])
        if z and all(tuple(z["delta"].get(k, ())) == tuple(v) for k, v in case["delta"].items()):
            rows.append(dict(game=case["game"], step=case["step"], **z))
    return rows


def other_species(lab, pilot, game, case, seeds, stats):
    return transfer(lab, pilot, game, case, seeds, stats, substitutes)
