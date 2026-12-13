"""Test a later correction using only evidence already in the spectator log."""

import json
from itertools import product

from experiments.condition_search.discover import Lab, player, read, sid
from pokezero.cycle_candidates import _legal, _sets

from .ablate import ROOT
from .challenge import experiments, variants
from .play import options, play
from .replay import replay
from .run import SOURCE


def events(log, seat):
    """Seat-relative public events since the previous turn began. Ignore nicknames."""
    turns = [i for i, line in enumerate(log) if line.startswith("|turn|")]
    if len(turns) < 2:
        return set()
    out = set()
    for line in log[turns[-2] + 1 : turns[-1]]:
        parts = line.split("|")
        if len(parts) > 3 and parts[2].startswith(f"p{2 - seat}a: "):
            out.add("|".join([parts[1], *parts[3:]]))
    return out


def evidence(lab, worlds, index):
    groups = []
    for _, g in worlds:
        n = replay(lab.dex, g, target=index)
        if n is not None:
            groups.append(events(n.b.log("spectator", 0), g["seat"]))
    if len(groups) < 2:
        return set()
    return groups[0].difference(*groups[1:])


def other_teams(lab, g, index, donors):
    """Keep the opponents that acted in the prefix or are active now. Fill the rest legally."""
    actors = {p[1] for _, p in g["steps"][1 : index + 1] if p and p[1]}
    for donor in donors:
        mons = [m if m.split("|")[0] in actors else None for m in g["foe"].split("]")]
        used = {lab.helper.base_species_key(sid(m)) for m in mons if m}
        items = {m.split("|")[2] for m in mons if m}
        for m in donor.split("]"):
            species = lab.helper.base_species_key(sid(m))
            item = m.split("|")[2]
            if species in used or (item and item in items):
                continue
            mons[mons.index(None)] = m
            used.add(species)
            items.add(item)
            if None not in mons:
                break
        if None not in mons:
            foe = "]".join(mons)
            if _legal(lab.helper, foe, _sets(foe)):
                yield foe


def panel(lab, pilot, g, c, branch, donors):
    index = branch["step"]
    early = next(e for e in c["high"]["edits"] if e["kind"] == "action")
    worlds = list(variants(lab, g, c))
    facts = evidence(lab, worlds, index)

    def permit(raw, seat, log):
        if raw[:3] != branch["right"][:3]:
            return True
        if key == "intent":
            return raw == branch["left"]
        visible = bool(facts) and facts <= events(log, seat)
        return visible and (key == "event" or raw == branch["left"])

    root = replay(lab.dex, g, target=early["at"])
    cases = [("free", g["foe"], [], [])]
    # An edited hidden ability can change the opponent's preview. Restore their prefix
    # before forcing a reply so every comparison actually exercises that reply.
    prior = [p for _, p in g["steps"][: early["at"]] if p]
    for ability, other in worlds:
        for reply in options(root.b, f"p{2 - root.seat}"):
            cases.append((ability, other["foe"], [], prior + [reply]))
    cases.extend(("unused", donor, [], []) for donor in donors)
    for foe in other_teams(lab, g, index, donors):
        cases.append(("new_free", foe, [], []))
        prefix = g["steps"][:index]
        cases.append(("new_fixed", foe, [a for a, b in prefix if a], [b for a, b in prefix if b]))
    rows = [
        {"group": name, "foe": foe, "prefix": s, "opponent": r, "results": {}}
        for name, foe, s, r in cases
    ]
    seeds = range(854000, 854016)
    size = 2 * len(seeds)
    for key, extra in (
        ("raw", []),
        ("early", [early["to"]]),
        ("late", [branch["right"]]),
        ("intent", [branch["right"]]),
        ("event", [branch["right"]]),
        ("guard", [branch["right"]]),
    ):
        ids = [i for i, r in enumerate(rows) if key != "early" or not r["prefix"]]
        for start in range(0, len(ids), 128 // size):
            part = ids[start : start + 128 // size]
            cards = [
                (g["team"], rows[i]["foe"], seed, seat, rows[i]["prefix"] + extra)
                for i in part
                for seed, seat in product(seeds, (0, 1))
            ]
            games = play(
                lab.dex,
                pilot,
                cards,
                permit=permit if key in ("intent", "event", "guard") else None,
                replies=[rows[i]["opponent"] for i in part for _ in range(size)],
            )
            for j, i in enumerate(part):
                cell = games[j * size : (j + 1) * size]
                if any(r["score"] is None for r in cell):
                    raise RuntimeError("Unfinished game")
                r = rows[i]
                r["results"][key] = {
                    "scores": [t["score"] for t in cell],
                    "matched": sum(len(r["prefix"]) in t["matched"] for t in cell),
                    "prefix_ok": sum(
                        all(a in [x for x, y in t["steps"]] for a in r["prefix"])
                        and all(b in [y for x, y in t["steps"]] for b in r["opponent"])
                        for t in cell
                    ),
                }
        print(
            key,
            sum(sum(r["results"][key]["scores"]) for r in rows if key in r["results"]),
            flush=True,
        )
    return {"game": c["game"], "required": sorted(facts), "branch": branch, "rows": rows}


if __name__ == "__main__":
    lab, pilot = Lab(), player()
    games = read(ROOT / "games.json")
    donors = read(SOURCE)["opponents"][len(games) :]
    results = [panel(lab, pilot, g, c, br, donors) for g, c, br in experiments()]
    (ROOT / "delayed.json").write_text(json.dumps(results, allow_nan=False), encoding="utf-8")
