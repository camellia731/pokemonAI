"""Generate complete teams or fill around an optional teammate in a singles cup."""

import argparse
import sys
from pathlib import Path
from random import Random

import numpy as np
import torch

import ninjask
from pokezero.cycle_runner import files_at, read
from pokezero.direct_draft import load_drafter
from pokezero.draft_catalog import DraftResult
from pokezero.draft_replay import pack_builds
from pokezero.duo_battle import legal_pool, validate_set, validate_team
from pokezero.mini_cup import INPUT
from pokezero.teams import parse_packed_team, serialize_packed_team


def _context(index, worlds, legal_sp):
    """One set of exact form IDs per team. The generator masks used species at each step."""
    allowed = np.zeros((len(worlds), len(index.legal_species)), dtype=bool)
    for row, world in zip(allowed, worlds, strict=True):
        if not world or len(set(world)) != len(world):
            raise ValueError("Expected distinct form IDs")
        for name in world:
            if name not in index.species_to_legal_idx:
                raise ValueError(f"Unknown or illegal form: {name}")
            row[index.species_to_legal_idx[name]] = True
    weights = torch.tensor(allowed, dtype=legal_sp.dtype, device=legal_sp.device)
    return (weights @ legal_sp) / weights.sum(dim=1, keepdim=True), allowed


@torch.no_grad()
def propose(model, index, anchors, worlds, seed, *, size=2) -> tuple[list[str], list[DraftResult]]:
    """Complete each prefix to size. An empty prefix generates the entire team."""
    n = len(anchors)
    if len(worlds) != n or size not in (2, 3, 6):
        raise ValueError("Provide one pool per team and a supported team size")
    if not n:
        return [], []
    helper = index.helper
    fixed = [parse_packed_team(raw) for raw in anchors]
    start = len(fixed[0])
    if start >= size or any(len(row) != start for row in fixed):
        raise ValueError("Expected equal prefix lengths, with at least one slot to generate")
    device = next(model.parameters()).device
    tables = model.precompute_draft_tables(index, device)
    meta, allowed = _context(index, worlds, tables.legal_sp)
    allies, items, bases, counts = [], [], [], []
    for team, world in zip(fixed, worlds, strict=True):
        ids = [helper.resolve_species(m.species) for m in team]
        used = {helper.base_species_key(sid) for sid in ids}
        if (
            len(used) != start
            or not set(ids).issubset(world)
            or len(set(map(helper.base_species_key, world))) < size
        ):
            raise ValueError("Invalid prefix or not enough distinct species")
        held = [helper.resolve_item(m.item) for m in team if m.item]
        if len(set(held)) != len(held):
            raise ValueError("Repeated item in prefix")
        bases.append(used)
        items.append(set(held))
        counts.append(sum(bool(helper.items_by_id.get(it, {}).get("megaStone")) for it in held))
        allies.append([index.encode_parsed_mon_ally(m) for m in team])
    rng = np.random.default_rng(seed)
    picks, slots = [[] for _ in anchors], [[] for _ in anchors]
    for pos in range(start, size):
        packed = pack_builds(allies, 5, device)
        buf = model._encode_builds(
            packed, "", tables.sp, tables.ab, tables.mv, tables.it, tables.nature
        )
        # The slot sampler updates the per-team species and item sets in place.
        rows = model._draft_single_slot_batch(
            index,
            meta,
            allies,
            buf,
            packed["mask"],
            counts,
            bases,
            items,
            2,
            rng,
            device,
            tables,
            index.batch_index_tensors(device),
            fixed_species_reqs=[None] * n,
            orig_mons=[None] * n,
            inv_temp=1.0,
            inv_exec=1.0,
            species_masks=allowed,
        )
        for i, row in enumerate(rows):
            if row is None:
                raise ValueError("Drafter failed to complete the team")
            mon, slot, ally, counts[i] = row
            slot.team_slot_idx = pos
            picks[i].append(mon)
            slots[i].append(slot)
            allies[i].append(ally)
    result = [serialize_packed_team(team) for team in picks]
    records = [
        DraftResult("]".join(filter(None, (anchor, suffix))), trace, "free")
        for anchor, suffix, trace in zip(anchors, result, slots, strict=True)
    ]
    return result, records


def log_probs(model, index, worlds: list[list[str]], records: list[DraftResult]) -> torch.Tensor:
    """Replay exactly the generated slots under their original pool and item constraints."""
    if len(worlds) != len(records) or any(not r.slots for r in records):
        raise ValueError("Expected one draft per pool")
    if not records:
        return next(model.parameters()).new_empty(0)
    sp, ab, mv, it = model.compute_tables()
    legal_sp = sp[index.legal_species_cat_idx]
    meta, allowed = _context(index, worlds, legal_sp)
    owners = []
    for i, r in enumerate(records):
        mons = parse_packed_team(r.packed)
        start = len(mons) - len(r.slots)
        for pos, m in enumerate(mons):
            sid = index.helper.resolve_species(m.species)
            if sid not in worlds[i]:
                raise ValueError("Member outside the replay pool")
            if pos >= start:
                slot = r.slots[pos - start]
                if slot.team_slot_idx != pos or not np.array_equal(allowed[i], slot.avail_sp_mask):
                    raise ValueError("Replay pool or slot order changed")
                owners.append(i)
            allowed[i, index.base_key_to_legal_indices[index.helper.base_species_key(sid)]] = False
    batch = model._prepare_replay_batch(records, sp.device)
    for key in ("mv_weights", "sel_weights", "pt_weights"):
        batch[key].fill_(1)
    logp, _, _ = model._replay_batch_logp_entropy(
        batch, meta[owners], sp, ab, mv, it, legal_sp, model.compute_pt_bins()
    )
    return logp


def team_paste(helper, packed):
    """Paste in the local Champions format. Points are the original 66-point spread."""
    teams = []
    for mon in parse_packed_team(packed):
        title = helper.species_by_id[helper.resolve_species(mon.species)]["name"]
        if mon.item:
            title += " @ " + helper.items_by_id[helper.resolve_item(mon.item)]["name"]
        ability = helper.abilities_by_id[helper.resolve_ability(mon.ability)]["name"]
        stats = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")
        points = " / ".join(f"{n} {s}" for n, s in zip(mon.points, stats, strict=True) if n)
        lines = [
            title,
            f"Ability: {ability}",
            f"Level: {mon.level}",
            f"Points: {points}",
            f"{mon.nature} Nature",
        ]
        lines.extend("- " + helper.moves_by_id[helper.resolve_move(m)]["name"] for m in mon.moves)
        teams.append("\n".join(lines))
    return "\n\n".join(teams)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Saved cup directory or original six-member model")
    parser.add_argument("anchor", nargs="?", help="Optional species ID or packed set")
    parser.add_argument("partners", nargs="*", help="Optional allowed partner IDs")
    parser.add_argument("--inputs", type=Path, default=INPUT)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument(
        "--practice",
        action="store_true",
        help="Test six-member teams locally and print only the winner",
    )
    parser.add_argument("--paste", action="store_true", help="Print readable Champions team text")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.count < 1 or args.seed < 0:
        parser.error("Expected positive count and nonnegative seed")
    torch.set_num_threads(2)
    index, model = load_drafter(files_at(args.inputs), args.run / "drafter.pt", "cpu")
    plan = args.run / "plan.json"
    size = read(plan).get("size", 2) if plan.exists() else 6
    if args.practice and size != 6:
        parser.error("--practice requires six-member teams")
    fmt = files_at(args.inputs)["format_json"] if size == 6 else args.run / "duo_format.json"
    dex = ninjask.Dex.load(str(fmt))
    helper, rng = index.helper, Random(args.seed)
    raw = args.anchor or ""
    if (raw and "|" not in raw) or size == 2:
        pool, _ = legal_pool(helper)
    if raw and "|" not in raw:
        sid = helper.resolve_species(raw)
        options = [
            s for s in pool[helper.base_species_key(sid)] if parse_packed_team(s)[0].species == sid
        ]
        if not options:
            parser.error("No rental for this species. Supply one legal packed set.")
        raw = rng.choice(options)
    sid = helper.resolve_species(validate_set(helper, raw).species) if raw else ""
    world = ([sid] if sid else []) + args.partners
    if not args.partners and size == 2 and sid:
        choices = sorted(set(pool) - {helper.base_species_key(sid)})
        world.extend(
            parse_packed_team(rng.choice(pool[k]))[0].species for k in rng.sample(choices, 15)
        )
    elif not args.partners:
        world = list(index.legal_species)
    _, drafts = propose(
        model, index, [raw] * args.count, [world] * args.count, args.seed, size=size
    )
    teams = [validate_team(dex, helper, draft.packed.split("]"), size) for draft in drafts]
    if args.practice:
        from pokezero.cup_match import pick_local, points

        best, results = pick_local(teams, args.inputs, args.seed)
        print(
            f"Practice winner {best + 1}/{len(teams)}: "
            f"{points(results[best]):.1%} over {len(results[best])} games",
            file=sys.stderr,
        )
        teams = [teams[best]]
    for team in teams:
        print(team_paste(helper, team) + "\n" if args.paste else team)
