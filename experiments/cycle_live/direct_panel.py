"""Build 40 fresh, disjoint player matchups from historical validation sets."""

import argparse
import gzip
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import ninjask
from pokezero.cycle_candidates import _legal, _sets
from pokezero.cycle_checks import _validate_panel
from pokezero.cycle_runner import read
from pokezero.teams import FormatHelper, parse_packed_team

PHASE = Path(__file__).resolve().parents[2] / "artifacts/phase4"
TEAMS = 80


FORMAT = Path("artifacts/gen9championsbssregmd.json")
REPLAYS = Path("replay_pools/reg_mc_bo1_top6000/replays.jsonl.gz")
INPUTS = Path(__file__).with_name("inputs")


def roster(team):
    species = tuple(sorted(m.species for m in parse_packed_team(team)))
    if len(species) != 6:
        raise ValueError("A league entry must contain six members")
    return species


def donors(teams):
    result = {}
    for t in teams:
        for member, raw in zip(_sets(t), t.split("]"), strict=True):
            result.setdefault(member, raw)
    return result


def replay_rosters(helper):
    with gzip.open(REPLAYS, "rt", encoding="utf8") as f:
        for row in f:
            log = json.loads(row)["log"]
            for side in ("p1", "p2"):
                ids = re.findall(r"^\|poke\|" + side + r"\|([^,|]+)", log, re.MULTILINE)
                if len(ids) == 6:
                    yield tuple(sorted(map(helper.base_species_key, ids)))


def _history(store, plan):
    """Exclude past practice components and evaluation sixes. Never read battle scores."""
    # Frozen sources and exclusions from retired experiments. No scores or code.
    raw = gzip.decompress((INPUTS / "validation.json.gz").read_bytes())
    if (
        hashlib.sha256(raw).hexdigest()
        != "252acf275b3c14c43098a500f92c2d65ced9c3adb64c18a9820ca6b36c25a5d6"
    ):
        raise ValueError("Validation history has changed")
    history = json.loads(raw)
    source, blocked = history["source"], history["excluded"]
    panels = []
    stores = {Path(store).resolve(), *(p.parent for p in PHASE.glob("*/runs"))}
    for root in sorted(stores):
        for path in sorted(root.glob("versions/*/league.json")):
            blocked.extend(read(path)["history"])
        for path in sorted(root.glob("runs/*/prepared/plan.json")):
            row = read(path)
            blocked.extend(row["history"] + row["pool"])
        for path in sorted(root.glob("runs/*/inputs/panel.json")):
            panels.extend(read(path))
    for path in sorted(INPUTS.rglob("panel.json")):
        panels.extend(read(path))
    if plan is not None:
        blocked.extend(plan["pool"] + plan["history"])
    return source, list(dict.fromkeys(blocked)), panels


def build(
    store: Path, seed: int, *, plan: dict | None = None, fmt: Path = FORMAT
) -> list[str]:
    """Return packed sixes in adjacent pairs, including exclusions from an in-memory plan."""
    helper = FormatHelper(read(fmt), dex=ninjask.Dex.load(str(fmt)))

    def key(team):
        return tuple(sorted(map(helper.base_species_key, roster(team))))

    source, blocked, panels = _history(store, plan)
    # Earlier panels used all validation sets. Reuse sets, never their six-species rosters.
    seen = set(map(key, source + blocked + panels)) | set(replay_rosters(helper))
    unavailable = set(donors(blocked))
    bank = {m: raw for m, raw in donors(source).items() if m not in unavailable}
    options = list(bank)
    rng = random.Random(seed)
    members = [list(donors([t])) for t in source]
    order = rng.sample(range(len(source)), len(source))
    parents = sorted(order, key=lambda i: -sum(m in bank for m in members[i]))[:TEAMS]
    rng.shuffle(parents)
    # Reserve each parent's available sets before filling any holes.
    occupied = []
    for pos, i in enumerate(parents):
        keep = set(members[i]) & bank.keys()
        if pos % 2:
            keep -= occupied[-1]
        occupied.append(keep)
    usage = Counter(m for row in occupied for m in row)
    results = []
    for pos, i in enumerate(parents):
        selected, opponent = occupied[pos], occupied[pos ^ 1]
        parts = source[i].split("]")
        slots = [s for s, m in enumerate(members[i]) if m not in selected]
        species = {helper.base_species_key(m[0]) for m in selected}
        items = {helper.resolve_item(m[1]) for m in selected if m[1]}
        for slot in slots:
            rng.shuffle(options)
            options.sort(key=lambda m: usage[m])
            for m in options:
                s, item = helper.base_species_key(m[0]), helper.resolve_item(m[1])
                if s in species or (item and item in items) or m in opponent:
                    continue
                # No repeated two-set core across generated teams.
                if any(m in row and selected & row for row in occupied):
                    continue
                parts[slot] = bank[m]
                team = "]".join(parts)
                if slot == slots[-1] and (
                    key(team) in seen or not _legal(helper, team, _sets(team))
                ):
                    continue
                selected.add(m)
                species.add(s)
                items.add(item)
                usage[m] += 1
                break
            else:
                raise ValueError(f"Insufficient legal validation sets for team {pos}")
        team = "]".join(parts)
        if key(team) in seen:
            raise ValueError("Repeated public six")
        seen.add(key(team))
        results.append(team)
    if len(results) != TEAMS:
        raise ValueError("Not enough validation parents for forty matchups")
    _validate_panel(results, {"history": [], "pool": blocked}, fmt)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", type=Path, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--plan", type=Path, help="Additional prepared plan to exclude")
    cli.add_argument("--format-json", type=Path, default=FORMAT)
    cli.add_argument(
        "--out", type=Path, help="Write a new JSON file. Omit for a dry run."
    )
    args = cli.parse_args()
    panel = build(
        args.store,
        args.seed,
        plan=read(args.plan) if args.plan else None,
        fmt=args.format_json,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(panel, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(
        f"{len(panel)} teams, {len(panel) // 2} pairs, {len(donors(panel))} distinct validation sets"
    )


if __name__ == "__main__":
    main()
