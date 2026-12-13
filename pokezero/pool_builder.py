"""Zero-leak train/validation team pool builder for Champions Singles (Reg M-C).

Combines legacy train/val pools with expanded real human pools under
``team_pools/``, enforces zero 6-mon roster overlap between train and val,
preserves the legacy 32 validation teams verbatim at indices ``0..31`` for
historical continuity, and exports ``singles_pool_train_v2.txt``,
``singles_pool_val_v2.txt``, and ``pool_v2_manifest.json``.
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from pokezero.teams import parse_packed_team, to_id


def _canonical_team_keys(packed: str) -> tuple[tuple[Any, ...], tuple[str, ...]]:
    """Return ``(exact_signature, sorted_6species_roster)`` for a 6-mon packed team."""
    mons = parse_packed_team(packed)
    if len(mons) != 6:
        raise ValueError(f"Expected 6 mons, got {len(mons)}")
    exact = tuple(
        sorted(
            (
                to_id(m.species),
                to_id(m.item),
                to_id(m.ability),
                tuple(sorted(to_id(mv) for mv in m.moves)),
                to_id(m.nature),
                tuple(int(x) for x in m.points[:6]),
            )
            for m in mons
        )
    )
    roster = tuple(sorted(to_id(m.species) for m in mons))
    return exact, roster


def _load_clean_lines(path: Path) -> list[str]:
    return [
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]


def build_pools_v2(
    *,
    legacy_train_path: Path,
    legacy_val_path: Path,
    team_pools_dir: Path,
    format_json_path: Path,
    out_dir: Path,
    drive_out_dir: Path | None = None,
    val_add_count: int = 88,
    seed: int = 2028,
) -> dict[str, Any]:
    """Build zero-leak Train (625) and Val (120) pools and manifest."""
    import ninjask

    dex = ninjask.Dex.load(str(format_json_path))

    legacy_val_lines = _load_clean_lines(legacy_val_path)
    legacy_train_lines = _load_clean_lines(legacy_train_path)

    subpool_names = [
        "reg_mc_diverse_300",
        "reg_mc_additional_145",
        "reg_mc_additional_articles",
        "reg_mc_variants_34",
    ]

    bad_teams = 0
    seen_exact: set[tuple[Any, ...]] = set()
    legacy_val_exact: set[tuple[Any, ...]] = set()
    legacy_val_rosters: set[tuple[str, ...]] = set()
    legacy_train_exact: set[tuple[Any, ...]] = set()
    legacy_train_rosters: set[tuple[str, ...]] = set()

    val_entries: list[tuple[str, str, tuple[Any, ...], tuple[str, ...]]] = []
    train_entries: list[tuple[str, str, tuple[Any, ...], tuple[str, ...]]] = []

    def _validate(packed: str) -> tuple[tuple[Any, ...], tuple[str, ...]]:
        nonlocal bad_teams
        probs = list(dex.team_problems(packed))
        if probs:
            bad_teams += 1
            raise ValueError(f"Dex rejected team: {probs[:2]}")
        return _canonical_team_keys(packed)

    for ln in legacy_val_lines:
        ex, ros = _validate(ln)
        if ex in seen_exact:
            continue
        seen_exact.add(ex)
        legacy_val_exact.add(ex)
        legacy_val_rosters.add(ros)
        val_entries.append(("legacy_val", ln, ex, ros))

    for ln in legacy_train_lines:
        ex, ros = _validate(ln)
        if ex in seen_exact or ros in legacy_val_rosters:
            continue
        seen_exact.add(ex)
        legacy_train_exact.add(ex)
        legacy_train_rosters.add(ros)
        train_entries.append(("legacy_train", ln, ex, ros))

    new_records: list[tuple[str, str, tuple[Any, ...], tuple[str, ...]]] = []
    for sub_name in subpool_names:
        sub_file = team_pools_dir / sub_name / "singles_pool.txt"
        if not sub_file.is_file():
            raise FileNotFoundError(f"Missing subpool file: {sub_file}")
        for ln in _load_clean_lines(sub_file):
            ex, ros = _validate(ln)
            if ex in seen_exact:
                continue
            seen_exact.add(ex)
            new_records.append((sub_name, ln, ex, ros))

    # Group new teams by 6-species sorted roster so set variants never leak across splits.
    roster_groups: dict[tuple[str, ...], list[tuple[str, str, tuple[Any, ...], tuple[str, ...]]]] = (
        collections.defaultdict(list)
    )
    for rec in new_records:
        _, _, _, ros = rec
        if ros in legacy_val_rosters:
            # Should not happen; keep out of train if roster matches legacy val.
            val_entries.append(rec)
        elif ros in legacy_train_rosters:
            train_entries.append(rec)
        else:
            roster_groups[ros].append(rec)

    # Stratified sampling of single-team roster groups from diverse/145/articles into Val.
    eligible_by_src: dict[str, list[tuple[str, ...]]] = collections.defaultdict(list)
    multi_or_variant_rosters: list[tuple[str, ...]] = []
    for ros, grp in sorted(roster_groups.items()):
        if len(grp) == 1 and grp[0][0] in (
            "reg_mc_diverse_300",
            "reg_mc_additional_145",
            "reg_mc_additional_articles",
        ):
            eligible_by_src[grp[0][0]].append(ros)
        else:
            multi_or_variant_rosters.append(ros)

    rng = np.random.default_rng(seed)
    eligible_sources = ["reg_mc_diverse_300", "reg_mc_additional_145", "reg_mc_additional_articles"]
    total_eligible = sum(len(eligible_by_src[s]) for s in eligible_sources)
    if total_eligible < val_add_count:
        raise ValueError(
            f"Only {total_eligible} single-roster eligible new teams available, need {val_add_count}"
        )

    # Proportional quota allocation across the 3 main sources.
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for s in eligible_sources:
        exact_q = float(val_add_count) * len(eligible_by_src[s]) / float(total_eligible)
        q_int = int(exact_q)
        quotas[s] = q_int
        assigned += q_int
        remainders.append((exact_q - q_int, s))
    for _, s in sorted(remainders, reverse=True):
        if assigned >= val_add_count:
            break
        if quotas[s] < len(eligible_by_src[s]):
            quotas[s] += 1
            assigned += 1

    chosen_val_rosters: set[tuple[str, ...]] = set()
    for s in eligible_sources:
        cands = list(eligible_by_src[s])
        perm = rng.permutation(len(cands))
        for idx in perm[: quotas[s]]:
            chosen_val_rosters.add(cands[int(idx)])

    for ros in sorted(roster_groups.keys()):
        grp = roster_groups[ros]
        if ros in chosen_val_rosters:
            val_entries.extend(grp)
        else:
            train_entries.extend(grp)

    val_lines = [r[1] for r in val_entries]
    train_lines = [r[1] for r in train_entries]

    val_exact_set = {r[2] for r in val_entries}
    train_exact_set = {r[2] for r in train_entries}
    val_roster_set = {r[3] for r in val_entries}
    train_roster_set = {r[3] for r in train_entries}

    assert len(val_lines) == len(legacy_val_lines) + val_add_count, f"Val size mismatch: {len(val_lines)}"
    assert val_lines[: len(legacy_val_lines)] == legacy_val_lines, "Legacy val prefix altered!"
    assert len(train_roster_set & val_roster_set) == 0, "Roster overlap detected between Train and Val!"
    assert len(train_exact_set & val_exact_set) == 0, "Exact team overlap detected between Train and Val!"
    assert bad_teams == 0

    def _pool_stats(entries: list[tuple[str, str, tuple[Any, ...], tuple[str, ...]]]) -> dict[str, Any]:
        by_src = collections.Counter(r[0] for r in entries)
        species: set[str] = set()
        sets_by_sp: dict[str, set[tuple[Any, ...]]] = collections.defaultdict(set)
        for _, ln, _, _ in entries:
            for m in parse_packed_team(ln):
                sp = to_id(m.species)
                species.add(sp)
                sets_by_sp[sp].add(
                    (to_id(m.item), to_id(m.ability), tuple(sorted(to_id(mv) for mv in m.moves)))
                )
        total_sets = sum(len(v) for v in sets_by_sp.values())
        return {
            "teams": len(entries),
            "unique_rosters": len({r[3] for r in entries}),
            "unique_species": len(species),
            "unique_sets": total_sets,
            "avg_sets_per_species": round(total_sets / max(1, len(species)), 2),
            "sources": dict(sorted(by_src.items())),
        }

    manifest: dict[str, Any] = {
        "seed": int(seed),
        "legacy_val_count": len(legacy_val_lines),
        "val_added_count": int(val_add_count),
        "bad_teams": int(bad_teams),
        "train_val_roster_overlap": len(train_roster_set & val_roster_set),
        "train_val_exact_overlap": len(train_exact_set & val_exact_set),
        "train": _pool_stats(train_entries),
        "val": _pool_stats(val_entries),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "singles_pool_train_v2.txt"
    val_out = out_dir / "singles_pool_val_v2.txt"
    man_out = out_dir / "pool_v2_manifest.json"
    train_out.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    val_out.write_text("\n".join(val_lines) + "\n", encoding="utf-8")
    man_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if drive_out_dir is not None and drive_out_dir.exists():
        for src in (train_out, val_out, man_out):
            shutil.copy2(src, drive_out_dir / src.name)

    return manifest


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    drive_art = Path(r"G:\マイドライブ\pokemonAI\artifacts")
    p = argparse.ArgumentParser(description="Build zero-leak expanded Singles Train/Val v2 team pools.")
    p.add_argument("--legacy-train", default=str(drive_art / "singles_pool_train.txt"))
    p.add_argument("--legacy-val", default=str(drive_art / "singles_pool_val.txt"))
    p.add_argument("--team-pools-dir", default=str(root / "team_pools"))
    p.add_argument("--format-json", default=str(drive_art / "gen9championsbssregmc.json"))
    p.add_argument("--out-dir", default=str(root / "artifacts"))
    p.add_argument("--drive-out-dir", default=str(drive_art))
    p.add_argument("--val-add-count", type=int, default=88)
    p.add_argument("--seed", type=int, default=2028)
    args = p.parse_args()

    drive_dir = Path(args.drive_out_dir) if args.drive_out_dir else None
    manifest = build_pools_v2(
        legacy_train_path=Path(args.legacy_train),
        legacy_val_path=Path(args.legacy_val),
        team_pools_dir=Path(args.team_pools_dir),
        format_json_path=Path(args.format_json),
        out_dir=Path(args.out_dir),
        drive_out_dir=drive_dir,
        val_add_count=args.val_add_count,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
