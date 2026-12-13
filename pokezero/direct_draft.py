"""Propose intact teams with a frozen drafter and retain its actual decisions."""

from __future__ import annotations

import argparse
import json
import warnings
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import ninjask
from pokezero import cycle_store
from pokezero.catalog import load_format_json
from pokezero.cycle_candidates import _check_roster, _index, _legal, _sets
from pokezero.teambuilder import (
    AllyMonState,
    DraftResult,
    DraftSlotRecord,
    NeuralTeamDrafter,
    TeamCatalogIndex,
    load_drafter_state_remapped,
    summarize_mon_set,
)
from pokezero.teams import parse_packed_team


def _load(league, files, drafter, device):
    _check_roster(league)
    index, model = load_drafter(files, drafter, device)
    if any(not _legal(index.helper, team, _sets(team)) for team in league):
        raise ValueError("Illegal league team")
    return index, model


def load_drafter(files, drafter, device):
    """Load a generator and its catalog independently of the size of the team."""
    fmt = files["format_json"]
    index = TeamCatalogIndex(
        load_format_json(fmt),
        dex=ninjask.Dex.load(str(fmt)),
        npz_path=files["embeddings"],
        allow_single_move=True,
    )
    with np.load(files["embeddings"], allow_pickle=False) as z:
        for name in ("species_ids", "move_ids", "item_ids", "ability_ids"):
            if not np.array_equal(z[name], index.catalog[name]):
                raise ValueError(f"Embeddings do not match format: {name}")
    ckpt = torch.load(drafter, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        model = NeuralTeamDrafter(index, draft_dim=ckpt["draft_dim"])
    load_drafter_state_remapped(model, ckpt, index)
    return index, model.eval().to(device)


def _requests(league, index, rng, counts, proposals):
    forms = defaultdict(list)
    for sid in index.legal_species:
        forms[index.helper.base_species_key(sid)].append(sid)
    if len(forms) < len(league):
        raise ValueError("Not enough distinct species for exploration")
    if not isinstance(counts, dict) or any(
        k not in forms or not _index(n, 2**63) for k, n in counts.items()
    ):
        raise ValueError("Expected nonnegative trial counts by base species")
    order = sorted(
        rng.permutation(sorted(forms)).tolist(), key=lambda k: counts.get(k, 0)
    )
    for parent, team in enumerate(league):
        # Rotate through slots in random order. Alternate fixed and free species.
        fixed = bool(rng.integers(2))
        for j in range(proposals):
            if j % 6 == 0:
                slots = rng.permutation(6).tolist()
            yield {
                "kind": "exploit",
                "parent": parent,
                "slots": [slots[j % 6]],
                "keep_species": fixed,
                "anchor": None,
                "species": None,
            }
            fixed = not fixed
    for base in order[: len(league)]:
        variants = sorted(forms[base])
        anchor = variants[counts.get(base, 0) % len(variants)]
        parent = int(rng.integers(len(league)))
        keys = [index.helper.base_species_key(m[0]) for m in _sets(league[parent])]
        slots = rng.permutation(6).tolist()
        if base in keys:
            slots.remove(keys.index(base))
            slots.insert(0, keys.index(base))
        for _ in range(proposals):
            yield {
                "kind": "explore",
                "parent": parent,
                "slots": slots[:3],
                "keep_species": False,
                "anchor": anchor,
                "species": base,
            }


@torch.no_grad()
def _sample(league, index, model, origins, rng, device, *, rotate_exploit=True):
    device = torch.device(device)
    meta = model.encode_team_summary(league, index, model.sp_enc())
    tables = model.precompute_draft_tables(index, device)
    parents = list(map(_sets, league))
    seen = {tuple(sorted(s)) for s in parents}
    drafts = [None] * len(origins)
    pending = list(range(len(origins)))
    # Give failed exploit requests a turn at each slot on the same parent.
    # An exploration request always preserves its assigned three allies.
    # Limit retries to one pass over the six slots or one group's budget,
    # whichever is greater. Keep the original temperatures on every attempt.
    groups = {(o["kind"], o["species"] or o["parent"]) for o in origins}
    for _ in range(max(6, len(origins) // len(groups))):
        retry = []
        batch_size = 128
        for offset in range(0, len(pending), batch_size):
            ids = pending[offset : offset + batch_size]
            group = [origins[i] for i in ids]
            rows = model.redraft_slots_batch(
                [(league[o["parent"]], o["slots"], o["keep_species"]) for o in group],
                index,
                meta,
                rng,
                device,
                forced_species_list=[o["anchor"] for o in group],
                exec_temp=0.3,
                precomputed=tables,
            )
            for i, o, dr in zip(ids, group, rows, strict=True):
                if dr is None:
                    retry.append(i)
                    continue
                parent = parents[o["parent"]]
                sets = _sets(dr.packed)
                key = tuple(sorted(sets))
                changed = {s for s in range(6) if sets[s] != parent[s]}
                if (
                    key in seen
                    or changed != set(o["slots"])
                    or not _legal(index.helper, dr.packed, sets)
                ):
                    retry.append(i)
                    continue
                if o["anchor"] and sets[o["slots"][0]][0] != o["anchor"]:
                    raise ValueError("Forced species mismatch")
                seen.add(key)
                drafts[i] = dr
        if not retry:
            break
        for i in retry:
            if rotate_exploit and origins[i]["kind"] == "exploit":
                origins[i]["slots"][0] = (origins[i]["slots"][0] + 1) % 6
        pending = retry
    else:
        valid = [i for i, dr in enumerate(drafts) if dr is not None]
        origins = [origins[i] for i in valid]
        drafts = [drafts[i] for i in valid]
        missing = groups - {(o["kind"], o["species"] or o["parent"]) for o in origins}
        if missing:
            raise ValueError(f"No legal novel completions for {sorted(missing)}")
        warnings.warn(
            f"Exhausted retries for {len(pending)} draft requests",
            RuntimeWarning,
            stacklevel=2,
        )
    return [dr.packed for dr in drafts], origins, drafts


def _start(league, files, drafter, seed, proposals, device):
    if not _index(seed, 2**63) or type(proposals) is not int or proposals < 1:
        raise ValueError("Expected a nonnegative seed and a positive proposal count")
    index, model = _load(league, files, drafter, device)
    return index, model, np.random.default_rng(seed)


def generate(
    league: list[str],
    files: dict[str, Path],
    drafter: Path,
    *,
    seed: int,
    proposals: int,
    counts: dict[str, int],
    device="cpu",
) -> tuple[list[str], list[dict], list[DraftResult]]:
    """Generate proposals per active parent and per least-tried base species."""
    index, model, rng = _start(league, files, drafter, seed, proposals, device)
    origins = list(_requests(league, index, rng, counts, proposals))
    return _sample(league, index, model, origins, rng, device)


def serialize_record(record: DraftResult) -> dict:
    """Store the sampled masks and ally context without pickling model objects."""
    return asdict(record)


def restore_record(data: dict) -> DraftResult:
    """Recover the original replay record after JSON storage."""

    def ally(row):
        return AllyMonState(
            **{
                **row,
                **{k: tuple(row[k]) for k in ("mv_cat_ids", "points", "eff_stats")},
            }
        )

    slots = []
    for raw in data["slots"]:
        row = dict(raw)
        for k in ("prev_allies", "nemesis_mons"):
            row[k] = [ally(m) for m in raw[k]]
        slots.append(DraftSlotRecord(**row))
    return DraftResult(**{**data, "slots": slots})


def complete_team(
    league: list[str],
    files: dict[str, Path],
    drafter: Path,
    *,
    parent: int,
    slots: list[int],
    seed: int,
    anchor: str | None = None,
    keep_species: bool = False,
    proposals: int = 1,
    device="cpu",
) -> tuple[list[str], list[dict], list[DraftResult]]:
    """Redesign precisely the supplied slots, optionally fixing one or all species."""
    index, model, rng = _start(league, files, drafter, seed, proposals, device)
    if (
        not _index(parent, len(league))
        or not slots
        or not all(_index(s, 6) for s in slots)
        or len(set(slots)) != len(slots)
    ):
        raise ValueError("Invalid parent or slots")
    if type(keep_species) is not bool or (anchor is not None and keep_species):
        raise ValueError("Use either anchor or keep_species")
    sid = base = None
    if anchor is not None:
        sid = index.helper.resolve_species(anchor)
        base = index.helper.base_species_key(sid)
        if sid not in index.species_to_legal_idx or any(
            index.helper.base_species_key(m[0]) == base
            for j, m in enumerate(_sets(league[parent]))
            if j not in slots
        ):
            raise ValueError("Unknown, unavailable or duplicate species")
    origins = [
        {
            "kind": "explore" if sid else "exploit",
            "parent": int(parent),
            "slots": list(map(int, slots)),
            "keep_species": keep_species,
            "anchor": sid,
            "species": base,
        }
        for _ in range(proposals)
    ]
    return _sample(league, index, model, origins, rng, device, rotate_exploit=False)


def fit_candidate(
    league: list[str],
    files: dict[str, Path],
    drafter: Path,
    records: list[DraftResult],
    out: Path,
    *,
    seed: int,
    steps: int,
    lr: float,
    device="cpu",
    ent_coef: float = 0.01,
) -> dict:
    """Fit the supplied new slots only. Save a separate, unpromoted checkpoint.

    Replay the original sampling masks and ally order. Fixed species produce
    neither a species loss nor species entropy. The shared encoder still learns.
    """
    if not records or not _index(seed, 2**63) or type(steps) is not int or steps < 1:
        raise ValueError("Expected draft records, nonnegative seed and positive steps")
    if not np.isfinite(lr) or lr <= 0 or not np.isfinite(ent_coef) or ent_coef < 0:
        raise ValueError("Invalid BC learning rate or entropy coefficient")
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    device = torch.device(device)
    index, model = _load(league, files, drafter, device)
    for dr in records:
        rows = _sets(dr.packed)
        indices = [s.team_slot_idx for s in dr.slots]
        if (
            len(rows) != 6
            or not indices
            or len(set(indices)) != len(indices)
            or any(not _index(j, 6) for j in indices)
        ):
            raise ValueError("Expected unique generated slots")
        for slot in dr.slots:
            sid = rows[slot.team_slot_idx][0]
            if (
                index.species_to_legal_idx.get(sid) != slot.chosen_sp_legal_idx
                or index.sp_id_to_cat.get(sid) != slot.chosen_sp_cat_id
                or len(slot.prev_allies) != slot.slot_idx
            ):
                raise ValueError("Draft record and catalog or team disagree")

    # Use every selected teacher on every step. Randomize only their order.
    rng = np.random.default_rng(seed)
    batch = model._prepare_replay_batch(
        [records[i] for i in rng.permutation(len(records))], device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()

    def replay():
        sp, ab, mv, it = model.compute_tables()
        meta = model.encode_team_summary(league, index, sp.detach())
        lp, entropy, n = model._replay_batch_logp_entropy(
            batch,
            meta,
            sp,
            ab,
            mv,
            it,
            sp[index.legal_species_cat_idx],
            model.compute_pt_bins(),
            nat_tab=model.compute_nature_table(),
        )
        return -(lp / n).mean(), entropy.mean()

    for step in range(steps):
        nll, entropy = replay()
        if not step:
            initial = float(nll.detach())
        optimizer.zero_grad(set_to_none=True)
        (nll - ent_coef * entropy).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        nll, entropy = replay()
    if not torch.isfinite(nll + entropy):
        raise ValueError("Non-finite drafter update")
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "records": len(records),
        "slots": batch["n_slots"],
        "fixed_species": sum(not s.free_species for r in records for s in r.slots),
        "steps": steps,
        "lr": lr,
        "ent_coef": ent_coef,
        "seed": seed,
        "initial_nll": initial,
        "final_nll": float(nll),
        "entropy": float(entropy),
    }
    save_drafter(out, model, index)
    return result


def save_drafter(out, model, index):
    """Write a new checkpoint compatible with the existing catalog loader."""
    with out.open("xb") as f:
        torch.save(
            {
                "drafter_version": model.version,
                "draft_dim": model.draft_dim,
                "legal_species_ids": list(index.legal_species),
                "item_ids": list(index.item_ids),
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            },
            f,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Draft changes to a team in the active league. Indices start at zero."
    )
    for name in ("store", "format-json", "embeddings", "drafter", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument(
        "--slots",
        nargs="+",
        type=int,
        required=True,
        help="Slots to redraw in order, e.g. 0 1 2. Species are free by default.",
    )
    constraint = parser.add_mutually_exclusive_group()
    constraint.add_argument(
        "--anchor", help="Force this species in the first requested slot."
    )
    constraint.add_argument(
        "--keep-species",
        action="store_true",
        help="Keep the original species in every requested slot.",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--proposals", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    version, player, active = cycle_store.current(args.store)
    files = {"format_json": args.format_json, "embeddings": args.embeddings}
    for name, path in files.items():
        if cycle_store.digest(path) != active["hashes"][name]:
            raise ValueError(f"Mismatch with active league: {name}")
    league = active["history"]
    pool, origins, _ = complete_team(
        league,
        {**files, "player": player},
        args.drafter,
        seed=args.seed,
        parent=args.parent,
        slots=args.slots,
        anchor=args.anchor,
        keep_species=args.keep_species,
        proposals=args.proposals,
        device=args.device,
    )
    original = parse_packed_team(league[args.parent])
    candidates = []
    for packed, origin in zip(pool, origins, strict=True):
        members = parse_packed_team(packed)
        changes = [
            {
                "slot": j,
                "before": summarize_mon_set(original[j]),
                "after": summarize_mon_set(members[j]),
            }
            for j in origin["slots"]
        ]
        candidates.append({**origin, "packed": packed, "changes": changes})
    result = {
        "active_version": version,
        "drafter_sha256": cycle_store.digest(args.drafter),
        "seed": args.seed,
        "requested": args.proposals,
        "parent_packed": league[args.parent],
        "candidates": candidates,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"{len(pool)} candidates saved to {args.out}")


if __name__ == "__main__":
    main()
