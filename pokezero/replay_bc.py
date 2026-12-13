"""Human Showdown replay parser (obs_v2) and Gen-0 Behavioral Cloning trainer.

Parses real human Champions Singles (Reg M-C) replay logs from
``replay_pools/reg_mc_bo1_top6000/replays.jsonl.gz`` chronologically through
``ninjask.Tracker`` + ``encode_tracker_observed_obs`` so observation tensors
match live self-play and search byte-for-byte. Incomplete hidden sets on the
acting side are filled from a ``ReplaySetCompleter`` built strictly from the
Train pool (zero Val leakage). Partial opponent moves are never negatively
supervised; full 4-move + item + ability Opponent Belief is co-trained from a
624-team Full-Sheet self-play buffer.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import gzip
import json
import math
import multiprocessing as mp
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pokezero.catalog import build_catalog, load_format_json
from pokezero.model import (
    ACTION_CALC_DIM_V2,
    ACTION_META_DIM,
    MON_ID_FIELDS_V2,
    NUM_MON_SLOTS,
    PokeZeroConfig,
    PokeZeroNet,
    RICH_GLOBAL_DIM_V2,
    RICH_MON_DIM_V2,
    encode_tracker_observed_obs,
    load_checkpoint,
    observe_batch,
    save_checkpoint,
    unpack_rich_obs,
)
from pokezero.search import CandidateSet, OpponentSetCatalog
from pokezero.teams import FormatHelper, parse_packed_team, to_id
from pokezero.train import (
    TeamTargetEncoder,
    _configure_cuda_perf,
    _load_teams,
    _make_adamw,
    _select_amp_dtype,
    compute_belief_loss,
    evaluate_agent,
    padded_logits_stats,
)

# Standard Pokemon nature stat modifiers (+10% / -10%).
_NATURE_MODS: dict[str, tuple[str | None, str | None]] = {
    "lonely": ("atk", "def"),
    "brave": ("atk", "spe"),
    "adamant": ("atk", "spa"),
    "naughty": ("atk", "spd"),
    "bold": ("def", "atk"),
    "relaxed": ("def", "spe"),
    "impish": ("def", "spa"),
    "lax": ("def", "spd"),
    "timid": ("spe", "atk"),
    "hasty": ("spe", "def"),
    "jolly": ("spe", "spa"),
    "naive": ("spe", "spd"),
    "modest": ("spa", "atk"),
    "mild": ("spa", "def"),
    "quiet": ("spa", "spe"),
    "rash": ("spa", "spd"),
    "calm": ("spd", "atk"),
    "gentle": ("spd", "def"),
    "sassy": ("spd", "spe"),
    "careful": ("spd", "spa"),
}

_PIVOT_FROM_MOVES: frozenset[str] = frozenset(
    {
        "uturn",
        "voltswitch",
        "flipturn",
        "partingshot",
        "batonpass",
        "shedtail",
        "chillyreception",
        "teleport",
    }
)
_PIVOT_FROM_ITEMS_OR_ABS: frozenset[str] = frozenset(
    {"ejectbutton", "ejectpack", "wimpout", "emergencyexit"}
)
_CHOICE_ITEMS: frozenset[str] = frozenset({"choiceband", "choicespecs", "choicescarf"})

_TRICKROOM_MOVES: frozenset[str] = frozenset({"trickroom"})
_TACTICAL_MOVES: frozenset[str] = frozenset(
    {
        "stealthrock",
        "toxicspikes",
        "spikes",
        "protect",
        "recover",
        "roost",
        "slackoff",
        "softboiled",
        "wish",
        "moonlight",
        "synthesis",
        "yawn",
        "encore",
        "willowisp",
        "toxic",
        "substitute",
    }
)

_CANONICAL_PREVIEW_ORDERS: tuple[tuple[int, int, int], ...] = tuple(
    order
    for i in range(6)
    for j in range(i + 1, 6)
    for k in range(j + 1, 6)
    for order in ((i, j, k), (j, i, k), (k, i, j))
)
_CANONICAL_PREVIEW_LOOKUP: dict[tuple[int, int, int], int] = {
    ord_t: idx for idx, ord_t in enumerate(_CANONICAL_PREVIEW_ORDERS)
}

_HP_COND_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)(?:\s+([A-Za-z]+))?\s*$")


def compute_champions_stats(
    base_stats: dict[str, int],
    points: tuple[int, int, int, int, int, int],
    nature: str,
) -> tuple[int, dict[str, int]]:
    """Compute exact Champions Level-50 ``(maxhp, {atk,def,spa,spd,spe})`` matching Ninjask."""
    b_hp = int(base_stats.get("hp", 80))
    maxhp = 1 if b_hp == 1 else (b_hp + int(points[0]) + 75)
    plus_s, minus_s = _NATURE_MODS.get(nature.strip().lower(), (None, None))
    stats: dict[str, int] = {}
    for idx, key in ((1, "atk"), (2, "def"), (3, "spa"), (4, "spd"), (5, "spe")):
        v = int(base_stats.get(key, 80)) + int(points[idx]) + 20
        if key == plus_s:
            v = (v * 110) // 100
        elif key == minus_s:
            v = (v * 90) // 100
        stats[key] = int(v)
    return int(maxhp), stats


def verify_champions_stats_parity(dex: Any, format_data: dict[str, Any], sample_team: str) -> None:
    """Assert ``compute_champions_stats`` matches ``ninjask.Battle.request`` on all 6 mons."""
    import ninjask

    helper = FormatHelper(format_data, dex)
    b = ninjask.Battle(dex, sample_team, sample_team, 7)
    req = json.loads(b.request("p1"))
    mons = parse_packed_team(sample_team)
    for m, p in zip(mons, req["side"]["pokemon"]):
        sid = helper.resolve_species(m.species)
        sp_entry = helper.species_by_id.get(sid) or {}
        pts = tuple(int(x) for x in (m.points[:6] if len(m.points) >= 6 else [0] * 6))
        maxhp, stats = compute_champions_stats(sp_entry.get("baseStats") or {}, pts, m.nature)
        cond_hp = int(str(p["condition"]).split("/")[1])
        if maxhp != cond_hp or stats != p["stats"]:
            raise AssertionError(
                f"Champions stat mismatch for {m.species}: got {(maxhp, stats)}, ninjask={(cond_hp, p['stats'])}"
            )


def _parse_ref(ref_str: str) -> tuple[str, str] | None:
    """Parse ``p1a: Victreebel`` -> ``('p1', 'Victreebel')``."""
    if ": " not in ref_str:
        return None
    head, nick = ref_str.split(": ", 1)
    if len(head) < 2 or head[:2] not in ("p1", "p2"):
        return None
    return head[:2], nick


def _parse_details_species(details: str) -> str:
    return details.split(", ", 1)[0].strip()


def _parse_from_named(line: str) -> tuple[str | None, str | None]:
    """Extract ``([from] source, [of] target_ref)`` tags from a Showdown protocol line."""
    from_val: str | None = None
    of_val: str | None = None
    for part in line.split("|"):
        if part.startswith("[from] "):
            from_val = part[7:].strip()
        elif part.startswith("[of] "):
            of_val = part[5:].strip()
    return from_val, of_val


def _parse_hp_token(tok: str) -> tuple[int, str, bool]:
    """Parse ``'49/100 par'`` or ``'0 fnt'`` -> ``(hp_pct, status, fainted)``."""
    s = tok.strip()
    if s == "0 fnt" or s.endswith("fnt"):
        return 0, "", True
    m = _HP_COND_RE.match(s)
    if m:
        hp = int(m.group(1))
        mx = max(1, int(m.group(2)))
        st = (m.group(3) or "").lower()
        pct = max(0, min(100, int(round(100.0 * hp / mx))))
        return pct, st, (hp <= 0)
    return 100, "", False


@dataclasses.dataclass
class CompletedMon:
    """Inferred 6-mon preview/battle specification for a replay participant."""

    preview_idx: int
    base_species_id: str
    display_species: str
    gender: str
    nick: str
    item_id: str
    ability_id: str
    moves: list[str]
    nature: str
    points: tuple[int, int, int, int, int, int]


class ReplaySetCompleter:
    """Infers complete compatible sets for closed-sheet replay teams strictly from Train pool."""

    def __init__(self, format_data: dict[str, Any], catalog: dict[str, Any], train_teams: list[str]) -> None:
        self.helper = FormatHelper(format_data)
        self.catalog = catalog
        self.species_to_cat = {to_id(s): i for i, s in enumerate(catalog["species_ids"])}
        self.set_catalog = OpponentSetCatalog.from_team_pools(
            catalog,
            format_data,
            human_teams=train_teams,
            ai_teams=(),
            human_weight=1.0,
            ai_weight=0.0,
        )
        # Index mega stone -> mega item id & reverse check
        self.mega_stone_to_base: dict[str, set[str]] = collections.defaultdict(set)
        for it_e in format_data.get("items") or []:
            ms = it_e.get("megaStone")
            if isinstance(ms, dict):
                it_id = to_id(str(it_e.get("id") or ""))
                for src_sp in ms.keys():
                    self.mega_stone_to_base[it_id].add(self.helper.base_species_key(str(src_sp)))

    def _species_cat_for_base(self, base_sid: str) -> int:
        sc = self.species_to_cat.get(base_sid)
        if sc is not None and sc > 0:
            return sc
        sp_id = self.helper.resolve_species(base_sid)
        return self.species_to_cat.get(sp_id, 0)

    def _fallback_moves(self, base_sid: str) -> list[str]:
        learn = self.helper.learnsets.get(base_sid) or self.helper.learnsets.get(self.helper.resolve_species(base_sid)) or []
        out: list[str] = []
        for mv in learn:
            if mv not in out and mv in self.helper.moves_by_id:
                out.append(mv)
                if len(out) >= 4:
                    break
        return out or ["tackle"]

    def _fallback_ability(self, base_sid: str) -> str:
        sp = self.helper.species_by_id.get(base_sid) or self.helper.species_by_id.get(self.helper.resolve_species(base_sid)) or {}
        abs_dict = sp.get("abilities") or {}
        for k in ("0", "1", "H"):
            if abs_dict.get(k):
                return self.helper.resolve_ability(str(abs_dict[k]))
        return "pressure"

    def _choose_candidate_set(
        self,
        base_sid: str,
        rev_moves: list[str],
        rev_item: str,
        rev_ability: str,
        mega_stone: str,
        used_items: set[str],
    ) -> CandidateSet | None:
        sc = self._species_cat_for_base(base_sid)
        cands = list(self.set_catalog.sets_for_species(sc))
        if not cands:
            return None
        rev_mv_set = set(rev_moves)
        target_item = mega_stone or rev_item

        best_cs: CandidateSet | None = None
        best_score = -1e18
        for cs in cands:
            score = math.log(max(1e-6, float(cs.prior_weight)))
            if target_item:
                if cs.item_id == target_item:
                    score += 8.0
                else:
                    score -= 4.0
            elif cs.item_id and cs.item_id in used_items:
                score -= 2.5
            if rev_ability:
                score += 4.0 if cs.ability_id == rev_ability else -3.0
            overlap = len(rev_mv_set & set(cs.move_ids))
            score += 3.0 * overlap - 0.5 * max(0, len(rev_mv_set) - overlap)
            if score > best_score:
                best_score = score
                best_cs = cs
        return best_cs

    def complete_team(
        self,
        preview_specs: list[tuple[str, str, str]],  # (base_sid, display_species, gender)
        rev_moves_by_idx: dict[int, list[str]],
        rev_item_by_idx: dict[int, str],
        rev_ab_by_idx: dict[int, str],
        mega_stone_by_idx: dict[int, str],
        nick_by_idx: dict[int, str],
    ) -> list[CompletedMon]:
        used_items: set[str] = {
            it for it in list(rev_item_by_idx.values()) + list(mega_stone_by_idx.values()) if it
        }
        # Fill mons with most revealed facts first so Item Clause allocates cleanly.
        order = sorted(
            range(len(preview_specs)),
            key=lambda i: (
                bool(mega_stone_by_idx.get(i) or rev_item_by_idx.get(i)),
                len(rev_moves_by_idx.get(i, ())),
            ),
            reverse=True,
        )
        completed_map: dict[int, CompletedMon] = {}
        for idx in order:
            base_sid, disp_sp, gender = preview_specs[idx]
            rmoves = [m for m in rev_moves_by_idx.get(idx, []) if m in self.helper.moves_by_id]
            ritem = rev_item_by_idx.get(idx, "")
            rab = rev_ab_by_idx.get(idx, "")
            mstone = mega_stone_by_idx.get(idx, "")
            cs = self._choose_candidate_set(base_sid, rmoves, ritem, rab, mstone, used_items)

            # Finalize item (respect known facts + Item Clause)
            if mstone:
                final_item = mstone
            elif ritem == "<none>":
                final_item = ""
            elif ritem:
                final_item = ritem
            elif cs is not None and cs.item_id and cs.item_id not in used_items:
                final_item = cs.item_id
            elif cs is not None and cs.item_id not in used_items:
                final_item = cs.item_id
            else:
                final_item = ""
            if final_item:
                used_items.add(final_item)

            # Finalize ability
            if rab:
                final_ab = rab
            elif cs is not None and cs.ability_id:
                final_ab = cs.ability_id
            else:
                final_ab = self._fallback_ability(base_sid)

            # Finalize 4 moves: observed moves first, then pad from chosen CandidateSet -> learnset
            final_moves: list[str] = []
            for mv in rmoves:
                if mv not in final_moves:
                    final_moves.append(mv)
            if cs is not None:
                for mv in cs.move_ids:
                    if mv not in final_moves and mv in self.helper.moves_by_id:
                        final_moves.append(mv)
                    if len(final_moves) >= 4:
                        break
            if len(final_moves) < 4:
                for mv in self._fallback_moves(base_sid):
                    if mv not in final_moves:
                        final_moves.append(mv)
                    if len(final_moves) >= 4:
                        break

            nature = cs.nature if cs is not None else "Serious"
            pts = cs.evs if cs is not None else (0, 0, 0, 0, 0, 0)
            sp_entry = self.helper.species_by_id.get(base_sid) or {}
            canon_disp = str(sp_entry.get("name") or disp_sp)
            nick = nick_by_idx.get(idx) or f"__bench_{idx}_{base_sid}"
            completed_map[idx] = CompletedMon(
                preview_idx=idx,
                base_species_id=base_sid,
                display_species=canon_disp,
                gender=gender,
                nick=nick,
                item_id=final_item,
                ability_id=final_ab,
                moves=final_moves[:4],
                nature=nature,
                points=pts,
            )
        return [completed_map[i] for i in range(len(preview_specs))]


def _compute_real_stats(mon: CompletedMon, cur_species_id: str, helper: FormatHelper) -> tuple[int, dict[str, int]]:
    base_entry = helper.species_by_id.get(mon.base_species_id) or {}
    cur_entry = helper.species_by_id.get(cur_species_id) or base_entry
    b_hp = int((base_entry.get("baseStats") or {}).get("hp", 80))
    # MaxHP uses base species' HP (Mega evolution never changes HP); Atk..Spe use current form.
    cur_bs = dict(cur_entry.get("baseStats") or {})
    cur_bs["hp"] = b_hp
    return compute_champions_stats(cur_bs, mon.points, mon.nature)


def _format_details(species_name: str, gender: str) -> str:
    return f"{species_name}, L50, {gender}" if gender in ("M", "F") else f"{species_name}, L50"


def _parse_one_side(
    *,
    replay_idx: int,
    replay_obj: dict[str, Any],
    side: str,
    dex: Any,
    helper: FormatHelper,
    completer: ReplaySetCompleter,
    catalog: dict[str, Any],
    target_encoder: TeamTargetEncoder,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse one player's perspective from a single replay into ``obs_v=2`` training steps."""
    import ninjask

    stats_cnt: dict[str, int] = collections.Counter()
    log = replay_obj.get("log", "")
    lines = log.splitlines()

    # Pass 1: header, winner, preview rosters, nicknames, revealed facts
    players: dict[str, str] = {}
    winner_name: str | None = None
    pokes: dict[str, list[tuple[str, str, str]]] = {"p1": [], "p2": []}
    for ln in lines:
        if ln.startswith("|player|"):
            parts = ln.split("|")
            if len(parts) >= 4 and parts[2] in ("p1", "p2") and parts[3]:
                players[parts[2]] = parts[3]
        elif ln.startswith("|win|"):
            winner_name = ln.split("|")[2] if len(ln.split("|")) >= 3 else None
        elif ln.startswith("|poke|"):
            parts = ln.split("|")
            if len(parts) >= 4 and parts[2] in ("p1", "p2"):
                d_parts = [x.strip() for x in parts[3].split(",")]
                disp = d_parts[0]
                gender = next((x for x in d_parts[1:] if x in ("M", "F")), "")
                base_sid = helper.base_species_key(disp)
                pokes[parts[2]].append((base_sid, disp, gender))

    if len(pokes["p1"]) != 6 or len(pokes["p2"]) != 6:
        stats_cnt["skip_bad_rosters"] += 1
        return [], stats_cnt
    if winner_name is None or winner_name not in (players.get("p1"), players.get("p2")):
        stats_cnt["skip_no_winner"] += 1
        return [], stats_cnt

    my_winner = 1.0 if players.get(side) == winner_name else -1.0
    elo_key = f"{side}_start_elo"
    elo = float(replay_obj.get(elo_key) or replay_obj.get("replay_rating") or 1240.0)
    opp_side = "p2" if side == "p1" else "p1"

    # Build quick base_species -> preview_idx maps for own & opp sides
    my_sp_to_idx: dict[str, int] = {}
    for idx, (bsid, _, _) in enumerate(pokes[side]):
        my_sp_to_idx.setdefault(bsid, idx)
    opp_sp_to_idx: dict[str, int] = {}
    for idx, (bsid, _, _) in enumerate(pokes[opp_side]):
        opp_sp_to_idx.setdefault(bsid, idx)

    my_nick_to_idx: dict[str, int] = {}
    opp_nick_to_idx: dict[str, int] = {}
    brought_indices: list[int] = []
    nick_by_idx: dict[int, str] = {}
    rev_moves_by_idx: dict[int, list[str]] = collections.defaultdict(list)
    rev_item_by_idx: dict[int, str] = {}
    rev_ab_by_idx: dict[int, str] = {}
    mega_stone_by_idx: dict[int, str] = {}
    foe_rev_item_by_idx: dict[int, int] = {}
    foe_rev_ab_by_idx: dict[int, int] = {}

    def _resolve_idx_from_details(s_side: str, nick: str, details: str) -> int | None:
        mp_nick = my_nick_to_idx if s_side == side else opp_nick_to_idx
        if nick in mp_nick:
            return mp_nick[nick]
        sp_raw = _parse_details_species(details)
        bsid = helper.base_species_key(sp_raw)
        sp_map = my_sp_to_idx if s_side == side else opp_sp_to_idx
        idx = sp_map.get(bsid)
        if idx is None:
            # Handle mega details if baseSpecies wasn't caught directly
            sid = helper.resolve_species(sp_raw)
            for bcand, icand in sp_map.items():
                if sid.startswith(bcand):
                    idx = icand
                    break
        if idx is not None:
            mp_nick[nick] = idx
        return idx

    for ln in lines:
        if not ln.startswith("|"):
            continue
        parts = ln.split("|")
        kind = parts[1] if len(parts) > 1 else ""
        if kind == "replace":
            ref = _parse_ref(parts[2]) if len(parts) > 2 else None
            if ref and ref[0] == side:
                stats_cnt["skip_illusion"] += 1
                return [], stats_cnt
        elif kind in ("switch", "drag") and len(parts) >= 4:
            ref = _parse_ref(parts[2])
            if ref:
                s_side, nick = ref
                idx = _resolve_idx_from_details(s_side, nick, parts[3])
                if s_side == side and idx is not None:
                    nick_by_idx.setdefault(idx, nick)
                    if idx not in brought_indices:
                        brought_indices.append(idx)
        elif kind == "move" and len(parts) >= 4:
            ref = _parse_ref(parts[2])
            from_v, _ = _parse_from_named(ln)
            if ref and ref[0] == side and (from_v is None or not from_v.startswith(("lockedmove", "ability:", "move:"))):
                idx = my_nick_to_idx.get(ref[1])
                mv_id = helper.resolve_move(parts[3])
                if idx is not None and mv_id != "struggle" and mv_id in helper.moves_by_id:
                    if mv_id not in rev_moves_by_idx[idx] and len(rev_moves_by_idx[idx]) < 4:
                        rev_moves_by_idx[idx].append(mv_id)
        elif kind == "-mega" and len(parts) >= 5:
            ref = _parse_ref(parts[2])
            if ref:
                s_side, nick = ref
                stone_id = helper.resolve_item(parts[4])
                if s_side == side:
                    idx = my_nick_to_idx.get(nick)
                    if idx is not None and stone_id in helper.items_by_id:
                        mega_stone_by_idx[idx] = stone_id
                else:
                    idx = opp_nick_to_idx.get(nick)
                    if idx is not None:
                        it_cat = target_encoder.it_id_to_cat.get(stone_id, 0)
                        if it_cat > 1:
                            foe_rev_item_by_idx[idx] = it_cat
        elif kind in ("-item", "-enditem") and len(parts) >= 4:
            ref = _parse_ref(parts[2])
            if ref:
                s_side, nick = ref
                it_id = helper.resolve_item(parts[3])
                if s_side == side:
                    idx = my_nick_to_idx.get(nick)
                    if idx is not None and it_id in helper.items_by_id:
                        rev_item_by_idx.setdefault(idx, it_id)
                else:
                    idx = opp_nick_to_idx.get(nick)
                    if idx is not None:
                        it_cat = target_encoder.it_id_to_cat.get(it_id, 0)
                        if it_cat > 1:
                            foe_rev_item_by_idx.setdefault(idx, it_cat)
        elif kind == "-ability" and len(parts) >= 4:
            ref = _parse_ref(parts[2])
            if ref:
                s_side, nick = ref
                ab_id = helper.resolve_ability(parts[3])
                if s_side == side:
                    idx = my_nick_to_idx.get(nick)
                    if idx is not None and ab_id in helper.abilities_by_id:
                        rev_ab_by_idx.setdefault(idx, ab_id)
                else:
                    idx = opp_nick_to_idx.get(nick)
                    if idx is not None:
                        ab_cat = target_encoder.ab_id_to_cat.get(ab_id, 0)
                        if ab_cat > 0:
                            foe_rev_ab_by_idx.setdefault(idx, ab_cat)

        # Also extract [from] item: / [from] ability:
        from_v, of_v = _parse_from_named(ln)
        if from_v:
            if from_v.startswith("item: "):
                it_id = helper.resolve_item(from_v[6:].strip())
                target_ref_str = of_v or (parts[2] if len(parts) > 2 else "")
                ref = _parse_ref(target_ref_str)
                if ref and it_id in helper.items_by_id:
                    if ref[0] == side:
                        idx = my_nick_to_idx.get(ref[1])
                        if idx is not None:
                            rev_item_by_idx.setdefault(idx, it_id)
                    else:
                        idx = opp_nick_to_idx.get(ref[1])
                        if idx is not None:
                            it_cat = target_encoder.it_id_to_cat.get(it_id, 0)
                            if it_cat > 1:
                                foe_rev_item_by_idx.setdefault(idx, it_cat)
            elif from_v.startswith("ability: "):
                ab_id = helper.resolve_ability(from_v[9:].strip())
                target_ref_str = of_v or (parts[2] if len(parts) > 2 else "")
                ref = _parse_ref(target_ref_str)
                if ref and ab_id in helper.abilities_by_id:
                    if ref[0] == side:
                        idx = my_nick_to_idx.get(ref[1])
                        if idx is not None:
                            rev_ab_by_idx.setdefault(idx, ab_id)
                    else:
                        idx = opp_nick_to_idx.get(ref[1])
                        if idx is not None:
                            ab_cat = target_encoder.ab_id_to_cat.get(ab_id, 0)
                            if ab_cat > 0:
                                foe_rev_ab_by_idx.setdefault(idx, ab_cat)

    if not brought_indices:
        stats_cnt["skip_no_brought"] += 1
        return [], stats_cnt

    all_3_brought = len(brought_indices) == 3
    if len(brought_indices) > 3:
        stats_cnt["skip_gt3_brought"] += 1
        return [], stats_cnt

    completed_6 = completer.complete_team(
        preview_specs=pokes[side],
        rev_moves_by_idx=rev_moves_by_idx,
        rev_item_by_idx=rev_item_by_idx,
        rev_ab_by_idx=rev_ab_by_idx,
        mega_stone_by_idx=mega_stone_by_idx,
        nick_by_idx=nick_by_idx,
    )

    brought_battle_indices = list(brought_indices)
    for cand_i in range(6):
        if len(brought_battle_indices) >= 3:
            break
        if cand_i not in brought_battle_indices:
            brought_battle_indices.append(cand_i)

    # Split protocol log into header (up to teampreview), pre-turn1 start lines, and turn blocks.
    pv_split = next((i for i, l in enumerate(lines) if l.startswith("|teampreview")), None)
    start_split = next((i for i, l in enumerate(lines) if l.startswith("|start")), None)
    turn1_idx = next((i for i, l in enumerate(lines) if l.startswith("|turn|")), len(lines))
    if pv_split is None or start_split is None:
        stats_cnt["skip_bad_structure"] += 1
        return [], stats_cnt

    pre_pv_lines = lines[: pv_split + 1]
    start_to_t1_lines = lines[pv_split + 1 : turn1_idx]
    turn_blocks: list[list[str]] = []
    cur_block: list[str] = []
    for l in lines[turn1_idx:]:
        if l.startswith("|turn|"):
            if cur_block:
                turn_blocks.append(cur_block)
            cur_block = [l]
        elif l.startswith("|win|") or l.startswith("|tie|"):
            if cur_block:
                cur_block.append(l)
        else:
            if cur_block:
                cur_block.append(l)
    if cur_block:
        turn_blocks.append(cur_block)

    # Live per-mon battle state for building accurate feed_request JSON
    live_state: dict[int, dict[str, Any]] = {}
    for m in completed_6:
        maxhp, st = _compute_real_stats(m, m.base_species_id, helper)
        maxpps = [max(1, int((helper.moves_by_id.get(mv) or {}).get("pp", 10))) for mv in m.moves]
        live_state[m.preview_idx] = {
            "cur_species_id": m.base_species_id,
            "cur_display": m.display_species,
            "maxhp": maxhp,
            "hp": maxhp,
            "stats": st,
            "status": "",
            "fainted": False,
            "item": m.item_id,
            "ability": m.ability_id,
            "base_ability": m.ability_id,
            "pp": list(maxpps),
            "maxpp": list(maxpps),
            "taunted": False,
            "choice_lock": None,
            "two_turn_locked": False,
        }

    mega_used = False
    active_pv_idx: int | None = None
    waiting_faint_switch = False

    def _build_mon_req_dict(pv_idx: int, *, is_active: bool) -> dict[str, Any]:
        m = completed_6[pv_idx]
        ls = live_state[pv_idx]
        if ls["fainted"]:
            cond = "0 fnt"
        else:
            cond = f"{max(1, int(ls['hp']))}/{ls['maxhp']}" + (f" {ls['status']}" if ls["status"] else "")
        return {
            "ident": f"{side}: {m.nick}",
            "details": _format_details(ls["cur_display"], m.gender),
            "condition": cond,
            "active": bool(is_active),
            "stats": ls["stats"],
            "moves": list(m.moves),
            "baseAbility": ls["base_ability"],
            "item": ls["item"],
            "pokeball": "pokeball",
            "ability": ls["ability"],
            "commanding": False,
            "reviving": False,
        }

    def _build_move_req(ordered_3: list[int], include_active: bool) -> str:
        req: dict[str, Any] = {
            "side": {
                "pokemon": [
                    _build_mon_req_dict(pidx, is_active=(k == 0 and include_active))
                    for k, pidx in enumerate(ordered_3)
                ]
            }
        }
        if include_active:
            a_idx = ordered_3[0]
            m = completed_6[a_idx]
            ls = live_state[a_idx]
            amoves = []
            for mi, mv_id in enumerate(m.moves):
                mv_e = helper.moves_by_id.get(mv_id) or {}
                amoves.append(
                    {
                        "move": str(mv_e.get("name") or mv_id),
                        "id": mv_id,
                        "pp": int(ls["pp"][mi]),
                        "maxpp": int(ls["maxpp"][mi]),
                        "target": str(mv_e.get("target") or "normal"),
                        "disabled": False,
                    }
                )
            req["active"] = [{"moves": amoves}]
        return json.dumps(req)

    # Precompute final foe item/ability target arrays (using ids order after preview)
    tracker = ninjask.Tracker(dex, side)
    tracker.feed(pre_pv_lines)

    # Preview request (6 mons)
    pv_req = {
        "teamPreview": True,
        "maxChosenTeamSize": 3,
        "side": {"pokemon": [_build_mon_req_dict(i, is_active=False) for i in range(6)]},
    }
    tracker.feed_request(json.dumps(pv_req))

    raw_steps: list[dict[str, Any]] = []

    if all_3_brought:
        lead = brought_indices[0]
        b1, b2 = sorted((brought_indices[1], brought_indices[2]))
        tgt_idx = _CANONICAL_PREVIEW_LOOKUP.get((lead, b1, b2))
        if tgt_idx is not None:
            pv_cands = [("team", list(ord_t), False) for ord_t in _CANONICAL_PREVIEW_ORDERS]
            try:
                ids, mf, gf, am, ac = encode_tracker_observed_obs(
                    tracker, pv_cands, is_preview=True, is_force_switch=False, obs_version=2, include_calc=True
                )
                raw_steps.append(
                    {
                        "ids": ids,
                        "mon_feat": mf.astype(np.float16),
                        "global_feat": gf.astype(np.float16),
                        "action_meta": am,
                        "action_calc": ac.astype(np.float16),
                        "target_idx": int(tgt_idx),
                        "preview": 1,
                        "force_switch": 0,
                        "tactical_flag": 0,
                    }
                )
                stats_cnt["preview_steps"] += 1
            except Exception:
                stats_cnt["err_preview_encode"] += 1

    def _update_state_for_line(ln: str) -> None:
        nonlocal active_pv_idx, waiting_faint_switch, mega_used
        if not ln.startswith("|"):
            return
        parts = ln.split("|")
        kind = parts[1] if len(parts) > 1 else ""
        if kind in ("switch", "drag") and len(parts) >= 5:
            ref = _parse_ref(parts[2])
            if ref and ref[0] == side:
                idx = my_nick_to_idx.get(ref[1])
                if idx is not None:
                    if active_pv_idx is not None and active_pv_idx != idx:
                        prev_ls = live_state[active_pv_idx]
                        prev_ls["taunted"] = False
                        prev_ls["choice_lock"] = None
                        prev_ls["two_turn_locked"] = False
                    active_pv_idx = idx
                    waiting_faint_switch = False
                    ls = live_state[idx]
                    pct, st, fnt = _parse_hp_token(parts[4])
                    ls["fainted"] = fnt
                    ls["hp"] = 0 if fnt else max(1, int(round(ls["maxhp"] * pct / 100.0)))
                    ls["status"] = st
                    sp_raw = _parse_details_species(parts[3])
                    sid = helper.resolve_species(sp_raw)
                    if sid in helper.species_by_id:
                        ls["cur_species_id"] = sid
                        ls["cur_display"] = str(helper.species_by_id[sid].get("name") or sp_raw)
                        _, new_st = _compute_real_stats(completed_6[idx], sid, helper)
                        ls["stats"] = new_st
        elif kind == "detailschange" and len(parts) >= 4:
            ref = _parse_ref(parts[2])
            if ref and ref[0] == side:
                idx = my_nick_to_idx.get(ref[1])
                if idx is not None:
                    sp_raw = _parse_details_species(parts[3])
                    sid = helper.resolve_species(sp_raw)
                    if sid in helper.species_by_id:
                        ls = live_state[idx]
                        ls["cur_species_id"] = sid
                        ls["cur_display"] = str(helper.species_by_id[sid].get("name") or sp_raw)
                        _, new_st = _compute_real_stats(completed_6[idx], sid, helper)
                        ls["stats"] = new_st
        elif kind == "-mega" and len(parts) >= 3:
            ref = _parse_ref(parts[2])
            if ref and ref[0] == side:
                mega_used = True
        elif kind in ("-damage", "-heal", "-sethp") and len(parts) >= 4:
            ref = _parse_ref(parts[2])
            if ref and ref[0] == side:
                idx = my_nick_to_idx.get(ref[1])
                if idx is not None:
                    ls = live_state[idx]
                    pct, st, fnt = _parse_hp_token(parts[3])
                    ls["fainted"] = fnt
                    ls["hp"] = 0 if fnt else max(1, int(round(ls["maxhp"] * pct / 100.0)))
                    if st:
                        ls["status"] = st
        elif kind == "faint" and len(parts) >= 3:
            ref = _parse_ref(parts[2])
            if ref and ref[0] == side:
                idx = my_nick_to_idx.get(ref[1])
                if idx is not None:
                    live_state[idx]["fainted"] = True
                    live_state[idx]["hp"] = 0
                    live_state[idx]["two_turn_locked"] = False
                    if active_pv_idx == idx:
                        waiting_faint_switch = True
        elif kind == "-status" and len(parts) >= 4:
            ref = _parse_ref(parts[2])
            if ref and ref[0] == side:
                idx = my_nick_to_idx.get(ref[1])
                if idx is not None:
                    live_state[idx]["status"] = parts[3].strip().lower()
        elif kind == "-curestatus" and len(parts) >= 3:
            ref = _parse_ref(parts[2])
            if ref and ref[0] == side:
                idx = my_nick_to_idx.get(ref[1])
                if idx is not None:
                    live_state[idx]["status"] = ""
        elif kind == "-enditem" and len(parts) >= 4:
            ref = _parse_ref(parts[2])
            if ref and ref[0] == side:
                idx = my_nick_to_idx.get(ref[1])
                if idx is not None:
                    ls = live_state[idx]
                    ls["item"] = ""
                    ls["choice_lock"] = None
                    if helper.resolve_item(parts[3]) == "powerherb":
                        ls["two_turn_locked"] = False
        elif kind == "-start" and len(parts) >= 4:
            ref = _parse_ref(parts[2])
            if ref and ref[0] == side and "Taunt" in parts[3]:
                idx = my_nick_to_idx.get(ref[1])
                if idx is not None:
                    live_state[idx]["taunted"] = True
        elif kind == "-end" and len(parts) >= 4:
            ref = _parse_ref(parts[2])
            if ref and ref[0] == side and "Taunt" in parts[3]:
                idx = my_nick_to_idx.get(ref[1])
                if idx is not None:
                    live_state[idx]["taunted"] = False
        elif kind == "-prepare" and len(parts) >= 3 and "[premajor]" not in ln:
            ref = _parse_ref(parts[2])
            if ref and ref[0] == side:
                idx = my_nick_to_idx.get(ref[1])
                if idx is not None:
                    live_state[idx]["two_turn_locked"] = True
        elif kind == "-anim" and len(parts) >= 3:
            ref = _parse_ref(parts[2])
            if ref and ref[0] == side:
                idx = my_nick_to_idx.get(ref[1])
                if idx is not None:
                    live_state[idx]["two_turn_locked"] = False
        elif kind == "move" and len(parts) >= 4:
            ref = _parse_ref(parts[2])
            from_v, _ = _parse_from_named(ln)
            if ref and ref[0] == side:
                idx = my_nick_to_idx.get(ref[1])
                if idx is not None:
                    ls = live_state[idx]
                    ls["two_turn_locked"] = False
                    if from_v is None or not from_v.startswith(("lockedmove", "ability:", "move:")):
                        mv_id = helper.resolve_move(parts[3])
                        if mv_id in completed_6[idx].moves:
                            mi = completed_6[idx].moves.index(mv_id)
                            ls["pp"][mi] = max(0, int(ls["pp"][mi]) - 1)
                        if ls["item"] in _CHOICE_ITEMS and mv_id != "struggle":
                            ls["choice_lock"] = mv_id

    for ln in start_to_t1_lines:
        tracker.feed([ln])
        _update_state_for_line(ln)

    def _ordered_3() -> list[int]:
        cur = active_pv_idx if active_pv_idx in brought_battle_indices else brought_battle_indices[0]
        rest = [i for i in brought_battle_indices if i != cur]
        return [cur] + rest

    def _detect_turn_voluntary_action(block: list[str], cur_active: int, ordered_3: list[int]) -> tuple[tuple[str, list[int], bool] | None, int]:
        """Inspect turn lines before upkeep/faint to find ``side``'s voluntary decision."""
        did_mega_turn = False
        saw_action_line = False
        obs_action: tuple[str, list[int], bool] | None = None
        tac_flag = 0

        for ln in block[1:]:
            if not ln.startswith("|"):
                continue
            parts = ln.split("|")
            kind = parts[1] if len(parts) > 1 else ""
            if kind == "upkeep":
                break
            if kind in ("faint", "drag") and len(parts) >= 3:
                ref = _parse_ref(parts[2])
                if ref and ref[0] == side and not saw_action_line:
                    return None, 0
            if kind == "-mega" and len(parts) >= 3:
                ref = _parse_ref(parts[2])
                if ref and ref[0] == side:
                    did_mega_turn = True
            elif kind == "cant" and len(parts) >= 3:
                ref = _parse_ref(parts[2])
                if ref and ref[0] == side and not saw_action_line:
                    return None, 0
            elif kind == "switch" and len(parts) >= 4:
                ref = _parse_ref(parts[2])
                from_v, _ = _parse_from_named(ln)
                if ref and ref[0] == side and from_v is None and not saw_action_line:
                    sw_idx = my_nick_to_idx.get(ref[1])
                    if sw_idx is not None and sw_idx in ordered_3 and sw_idx != cur_active:
                        pos = ordered_3.index(sw_idx)
                        return ("switch", [pos], False), 0
                    return None, 0
            elif kind == "move" and len(parts) >= 4:
                ref = _parse_ref(parts[2])
                from_v, _ = _parse_from_named(ln)
                if ref and ref[0] == side and not saw_action_line:
                    if from_v is not None and from_v.startswith(("lockedmove", "ability:", "move:")):
                        return None, 0
                    saw_action_line = True
                    mv_id = helper.resolve_move(parts[3])
                    if mv_id == "struggle":
                        obs_action = ("struggle", [], False)
                    elif mv_id in completed_6[cur_active].moves:
                        mslot = completed_6[cur_active].moves.index(mv_id)
                        obs_action = ("move", [mslot], bool(did_mega_turn))
                        if mv_id in _TRICKROOM_MOVES:
                            tac_flag = 2
                        elif mv_id in _TACTICAL_MOVES:
                            tac_flag = 1
                    else:
                        return None, 0
        return obs_action, tac_flag

    def _can_mega_now(pv_idx: int) -> bool:
        if mega_used:
            return False
        ls = live_state[pv_idx]
        it = ls["item"]
        if not it or it not in completer.mega_stone_to_base:
            return False
        return completed_6[pv_idx].base_species_id in completer.mega_stone_to_base[it]

    # Walk turns chronologically
    for block in turn_blocks:
        tracker.feed([block[0]])  # |turn|T
        _update_state_for_line(block[0])

        if active_pv_idx is not None and not live_state[active_pv_idx]["two_turn_locked"]:
            ord3 = _ordered_3()
            cur_a = ord3[0]
            obs_act, tac_flag = _detect_turn_voluntary_action(block, cur_a, ord3)
            if obs_act is not None:
                ls = live_state[cur_a]
                cands: list[tuple[str, list[int], bool]] = []
                if obs_act[0] == "struggle":
                    cands.append(("struggle", [], False))
                else:
                    can_mg = _can_mega_now(cur_a)
                    locked_mv = ls["choice_lock"]
                    if obs_act[0] == "move":
                        obs_mv_id = completed_6[cur_a].moves[obs_act[1][0]]
                        if locked_mv is not None and locked_mv != obs_mv_id:
                            locked_mv = None
                        if ls["taunted"]:
                            mv_e = helper.moves_by_id.get(obs_mv_id) or {}
                            if str(mv_e.get("category") or "") == "Status":
                                ls["taunted"] = False
                    for mi, mv_id in enumerate(completed_6[cur_a].moves):
                        if ls["pp"][mi] <= 0 and not (obs_act[0] == "move" and obs_act[1][0] == mi):
                            continue
                        if locked_mv is not None and mv_id != locked_mv:
                            continue
                        if ls["taunted"]:
                            mv_e = helper.moves_by_id.get(mv_id) or {}
                            if str(mv_e.get("category") or "") == "Status":
                                continue
                        cands.append(("move", [mi], False))
                        if can_mg:
                            cands.append(("move", [mi], True))
                for pos in (1, 2):
                    b_idx = ord3[pos]
                    if not live_state[b_idx]["fainted"] and live_state[b_idx]["hp"] > 0:
                        cands.append(("switch", [pos], False))
                if obs_act not in cands:
                    cands.append(obs_act)
                if len(cands) >= 2:
                    tgt_i = cands.index(obs_act)
                    try:
                        tracker.feed_request(_build_move_req(ord3, include_active=True))
                        ids, mf, gf, am, ac = encode_tracker_observed_obs(
                            tracker, cands, is_preview=False, is_force_switch=False, obs_version=2, include_calc=True
                        )
                        raw_steps.append(
                            {
                                "ids": ids,
                                "mon_feat": mf.astype(np.float16),
                                "global_feat": gf.astype(np.float16),
                                "action_meta": am,
                                "action_calc": ac.astype(np.float16),
                                "target_idx": int(tgt_i),
                                "preview": 0,
                                "force_switch": 0,
                                "tactical_flag": int(tac_flag),
                            }
                        )
                        stats_cnt["battle_steps"] += 1
                    except Exception:
                        stats_cnt["err_battle_encode"] += 1

        # Feed turn outcomes line-by-line, capturing forced switches BEFORE feeding the switch line
        for ln in block[1:]:
            if ln.startswith("|switch|"):
                parts = ln.split("|")
                ref = _parse_ref(parts[2]) if len(parts) > 2 else None
                from_v, _ = _parse_from_named(ln)
                is_voluntary_pivot = False
                if from_v is not None:
                    fv_id = to_id(from_v.replace("move:", "").replace("item:", "").replace("ability:", ""))
                    is_voluntary_pivot = fv_id in _PIVOT_FROM_MOVES or fv_id in _PIVOT_FROM_ITEMS_OR_ABS
                if ref and ref[0] == side and (waiting_faint_switch or is_voluntary_pivot) and active_pv_idx is not None:
                    sw_idx = my_nick_to_idx.get(ref[1])
                    ord3 = _ordered_3()
                    if sw_idx is not None and sw_idx in ord3 and sw_idx != ord3[0]:
                        sw_cands = [
                            ("switch", [pos], False)
                            for pos in (1, 2)
                            if not live_state[ord3[pos]]["fainted"] and live_state[ord3[pos]]["hp"] > 0
                        ]
                        obs_sw = ("switch", [ord3.index(sw_idx)], False)
                        if len(sw_cands) >= 2 and obs_sw in sw_cands:
                            try:
                                tracker.feed_request(_build_move_req(ord3, include_active=False))
                                ids, mf, gf, am, ac = encode_tracker_observed_obs(
                                    tracker,
                                    sw_cands,
                                    is_preview=False,
                                    is_force_switch=True,
                                    obs_version=2,
                                    include_calc=True,
                                )
                                raw_steps.append(
                                    {
                                        "ids": ids,
                                        "mon_feat": mf.astype(np.float16),
                                        "global_feat": gf.astype(np.float16),
                                        "action_meta": am,
                                        "action_calc": ac.astype(np.float16),
                                        "target_idx": int(sw_cands.index(obs_sw)),
                                        "preview": 0,
                                        "force_switch": 1,
                                        "tactical_flag": 0,
                                    }
                                )
                                stats_cnt["force_switch_steps"] += 1
                            except Exception:
                                stats_cnt["err_fs_encode"] += 1
            tracker.feed([ln])
            _update_state_for_line(ln)

    if not raw_steps:
        stats_cnt["skip_zero_steps"] += 1
        return [], stats_cnt

    # Finalize episode metadata (aux targets + strictly revealed-only foe item/ability targets)
    n_steps = len(raw_steps)
    fg = raw_steps[-1]["global_feat"].astype(np.float32)
    own_alive_norm = float(np.clip(float(fg[6]) * 2.0 - 1.0, -1.0, 1.0))
    alive_diff = float(np.clip(float(fg[6]) - float(fg[7]), -1.0, 1.0))
    hp_diff = float(np.clip(float(fg[8]) - float(fg[9]), -1.0, 1.0))

    # Map foe preview indices -> foe tracker slots (via species cat on ids[6:12, 0])
    foe_sp_cat_to_vals: dict[int, tuple[int, int]] = {}
    for f_pv_idx, (f_bsid, _, _) in enumerate(pokes[opp_side]):
        f_it = foe_rev_item_by_idx.get(f_pv_idx, 0)
        f_ab = foe_rev_ab_by_idx.get(f_pv_idx, 0)
        if f_it > 1 or f_ab > 0:
            sc = target_encoder.sp_id_to_cat.get(f_bsid) or target_encoder.sp_id_to_cat.get(
                helper.resolve_species(f_bsid), 0
            )
            if sc > 0:
                foe_sp_cat_to_vals[sc] = (f_it, f_ab)

    for t, st in enumerate(raw_steps):
        rem_norm = float(np.clip((n_steps - 1 - t) / 20.0, 0.0, 1.0)) * 2.0 - 1.0
        st["aux_target"] = np.array([own_alive_norm, alive_diff, hp_diff, rem_norm], dtype=np.float32)
        st["value_target"] = float(my_winner)
        st["replay_idx"] = int(replay_idx)
        st["elo"] = float(elo)
        st["is_winner"] = int(my_winner > 0.0)

        f_it_arr = np.zeros(6, dtype=np.int16)
        f_ab_arr = np.zeros(6, dtype=np.int16)
        ids_row = st["ids"]
        for slot in range(6):
            sp_c = int(ids_row[6 + slot, 0])
            if sp_c > 0:
                bk = target_encoder.sp_cat_to_base_key.get(sp_c)
                if bk:
                    sc_base = target_encoder.sp_id_to_cat.get(bk, sp_c)
                    vals = foe_sp_cat_to_vals.get(sc_base) or foe_sp_cat_to_vals.get(sp_c)
                    if vals is not None:
                        f_it_arr[slot] = vals[0]
                        f_ab_arr[slot] = vals[1]
        st["foe_item"] = f_it_arr
        st["foe_ability"] = f_ab_arr
        # Never inject negative move labels from incomplete sheets.
        st["foe_moves"] = np.zeros((6, 4), dtype=np.int16)

    stats_cnt["sides_ok"] += 1
    return raw_steps, stats_cnt


_PARSE_WORKER_CTX: dict[str, Any] = {}


def _parse_worker_init(cfg: dict[str, Any]) -> None:
    import ninjask

    dex = ninjask.Dex.load(cfg["format_json"])
    format_data = load_format_json(cfg["format_json"])
    catalog = build_catalog(format_data)
    train_teams = _load_teams(cfg["train_pool"])
    _PARSE_WORKER_CTX.clear()
    _PARSE_WORKER_CTX.update(
        {
            "dex": dex,
            "helper": FormatHelper(format_data, dex),
            "catalog": catalog,
            "completer": ReplaySetCompleter(format_data, catalog, train_teams),
            "target_encoder": TeamTargetEncoder(format_data),
        }
    )


def _pack_steps_chunk(steps: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    if not steps:
        return {}
    lens = np.asarray([len(s["action_meta"]) for s in steps], dtype=np.int32)
    ends = np.cumsum(lens, dtype=np.int64)
    starts = np.empty(len(steps), dtype=np.int64)
    starts[0] = 0
    if len(steps) > 1:
        starts[1:] = ends[:-1]
    return {
        "ids": np.stack([s["ids"] for s in steps], axis=0).astype(np.int16),
        "mon_feat": np.stack([s["mon_feat"] for s in steps], axis=0).astype(np.float16),
        "global_feat": np.stack([s["global_feat"] for s in steps], axis=0).astype(np.float16),
        "action_meta": np.concatenate([s["action_meta"] for s in steps], axis=0).astype(np.int8),
        "action_calc": np.concatenate([s["action_calc"] for s in steps], axis=0).astype(np.float16),
        "action_start": starts,
        "action_len": lens,
        "target_idx": np.asarray([s["target_idx"] for s in steps], dtype=np.int16),
        "preview": np.asarray([s["preview"] for s in steps], dtype=np.uint8),
        "force_switch": np.asarray([s["force_switch"] for s in steps], dtype=np.uint8),
        "tactical_flag": np.asarray([s["tactical_flag"] for s in steps], dtype=np.uint8),
        "value_target": np.asarray([s["value_target"] for s in steps], dtype=np.float32),
        "aux_target": np.stack([s["aux_target"] for s in steps], axis=0).astype(np.float32),
        "replay_idx": np.asarray([s["replay_idx"] for s in steps], dtype=np.int32),
        "elo": np.asarray([s["elo"] for s in steps], dtype=np.float32),
        "is_winner": np.asarray([s["is_winner"] for s in steps], dtype=np.uint8),
        "foe_item": np.stack([s["foe_item"] for s in steps], axis=0).astype(np.int16),
        "foe_ability": np.stack([s["foe_ability"] for s in steps], axis=0).astype(np.int16),
        "foe_moves": np.stack([s["foe_moves"] for s in steps], axis=0).astype(np.int16),
    }


def _parse_worker_chunk(chunk: list[tuple[int, dict[str, Any]]]) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    ctx = _PARSE_WORKER_CTX
    all_steps: list[dict[str, Any]] = []
    agg: dict[str, int] = collections.Counter()
    for r_idx, robj in chunk:
        agg["replays_seen"] += 1
        any_side = False
        for s in ("p1", "p2"):
            s_steps, cnt = _parse_one_side(
                replay_idx=r_idx,
                replay_obj=robj,
                side=s,
                dex=ctx["dex"],
                helper=ctx["helper"],
                completer=ctx["completer"],
                catalog=ctx["catalog"],
                target_encoder=ctx["target_encoder"],
            )
            for k, v in cnt.items():
                agg[k] += int(v)
            if s_steps:
                any_side = True
                all_steps.extend(s_steps)
        if any_side:
            agg["replays_parsed"] += 1
    return _pack_steps_chunk(all_steps), dict(agg)


def _merge_csr_chunks(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    valid = [c for c in chunks if c and len(c["target_idx"]) > 0]
    if not valid:
        raise RuntimeError("No valid replay steps parsed!")
    step_keys = (
        "ids",
        "mon_feat",
        "global_feat",
        "action_len",
        "target_idx",
        "preview",
        "force_switch",
        "tactical_flag",
        "value_target",
        "aux_target",
        "replay_idx",
        "elo",
        "is_winner",
        "foe_item",
        "foe_ability",
        "foe_moves",
    )
    out: dict[str, np.ndarray] = {k: np.concatenate([c[k] for c in valid], axis=0) for k in step_keys}
    out["action_meta"] = np.concatenate([c["action_meta"] for c in valid], axis=0)
    out["action_calc"] = np.concatenate([c["action_calc"] for c in valid], axis=0)
    ends = np.cumsum(out["action_len"], dtype=np.int64)
    starts = np.empty(len(out["action_len"]), dtype=np.int64)
    starts[0] = 0
    if len(starts) > 1:
        starts[1:] = ends[:-1]
    out["action_start"] = starts
    return out


def parse_replays_to_npz(
    *,
    replays_path: Path,
    format_json_path: Path,
    train_pool_path: Path,
    out_npz_path: Path,
    out_stats_path: Path,
    max_replays: int = 0,
    workers: int = 1,
) -> dict[str, Any]:
    """Parse human replays into a compressed CSR ``.npz`` BC dataset."""
    import ninjask

    t0 = time.perf_counter()
    dex = ninjask.Dex.load(str(format_json_path))
    format_data = load_format_json(str(format_json_path))
    train_teams = _load_teams(str(train_pool_path))
    verify_champions_stats_parity(dex, format_data, train_teams[0])

    replays: list[tuple[int, dict[str, Any]]] = []
    with gzip.open(replays_path, "rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if max_replays > 0 and idx >= max_replays:
                break
            replays.append((idx, json.loads(line)))

    cfg = {
        "format_json": str(format_json_path),
        "train_pool": str(train_pool_path),
    }

    agg: dict[str, int] = collections.Counter()
    packed_chunks: list[dict[str, np.ndarray]] = []
    n_workers = max(1, int(workers))
    if n_workers == 1 or len(replays) < 100:
        _parse_worker_init(cfg)
        chunk_sz = 500
        for s in range(0, len(replays), chunk_sz):
            ck, cnt = _parse_worker_chunk(replays[s : s + chunk_sz])
            if ck:
                packed_chunks.append(ck)
            for k, v in cnt.items():
                agg[k] += int(v)
    else:
        chunk_sz = max(50, math.ceil(len(replays) / (n_workers * 4)))
        tasks = [replays[s : s + chunk_sz] for s in range(0, len(replays), chunk_sz)]
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers, mp_context=ctx, initializer=_parse_worker_init, initargs=(cfg,)
        ) as pool:
            for ck, cnt in pool.map(_parse_worker_chunk, tasks):
                if ck:
                    packed_chunks.append(ck)
                for k, v in cnt.items():
                    agg[k] += int(v)

    merged = _merge_csr_chunks(packed_chunks)

    # Strict finite & shape assertions
    assert merged["ids"].shape[1:] == (NUM_MON_SLOTS, MON_ID_FIELDS_V2)
    assert merged["mon_feat"].shape[1:] == (NUM_MON_SLOTS, RICH_MON_DIM_V2)
    assert merged["global_feat"].shape[1:] == (RICH_GLOBAL_DIM_V2,)
    assert merged["action_meta"].shape[1:] == (ACTION_META_DIM,)
    assert merged["action_calc"].shape[1:] == (ACTION_CALC_DIM_V2,)
    assert np.isfinite(merged["mon_feat"].astype(np.float32)).all(), "Non-finite mon_feat!"
    assert np.isfinite(merged["global_feat"].astype(np.float32)).all(), "Non-finite global_feat!"
    assert np.isfinite(merged["action_calc"].astype(np.float32)).all(), "Non-finite action_calc!"

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_npz_path), **merged)

    tac = merged["tactical_flag"]
    wall_s = time.perf_counter() - t0
    stats = {
        "replays_input": len(replays),
        "replays_parsed": int(agg.get("replays_parsed", 0)),
        "sides_ok": int(agg.get("sides_ok", 0)),
        "total_steps": int(len(merged["target_idx"])),
        "total_action_rows": int(len(merged["action_meta"])),
        "preview_steps": int((merged["preview"] == 1).sum()),
        "battle_steps": int(((merged["preview"] == 0) & (merged["force_switch"] == 0)).sum()),
        "force_switch_steps": int((merged["force_switch"] == 1).sum()),
        "tactical_tr_steps": int((tac == 2).sum()),
        "tactical_other_steps": int((tac == 1).sum()),
        "revealed_foe_item_slots": int((merged["foe_item"] > 1).sum()),
        "revealed_foe_ability_slots": int((merged["foe_ability"] > 0).sum()),
        "wall_s": round(wall_s, 2),
        "file_size_mb": round(out_npz_path.stat().st_size / (1024 * 1024), 2),
        "counters": dict(sorted(agg.items())),
    }
    out_stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


def _collect_full_sheet_belief_buffer(
    *,
    teams: list[str],
    format_data: dict[str, Any],
    dex: Any,
    n_games: int,
    seed: int,
    n_env: int = 128,
) -> dict[str, np.ndarray]:
    """Collect rapid heuristic/random full-sheet games for unbiased 4-move+item+ability Belief."""
    import ninjask

    rng = np.random.default_rng(seed)
    target_encoder = TeamTargetEncoder(format_data)
    active_n = min(max(2, int(n_env)), max(2, int(n_games)))
    b = ninjask.Batch(dex, active_n)
    b.turn_limit = 60

    slot_teams: list[tuple[str, str]] = [
        (teams[int(rng.integers(len(teams)))], teams[int(rng.integers(len(teams)))])
        for _ in range(active_n)
    ]
    b.reset_many(
        list(range(active_n)),
        [p[0] for p in slot_teams],
        [p[1] for p in slot_teams],
        [int(seed + 1000 + i) for i in range(active_n)],
    )
    games_started = active_n
    games_done = 0
    active_slots = np.ones(active_n, dtype=bool)
    refused: dict[tuple[int, int], np.ndarray] = {}
    foe_cache: dict[tuple[str, bytes], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    ids_l, mf_l, gf_l, fit_l, fab_l, fmv_l = [], [], [], [], [], []
    ticks = 0
    while active_slots.any() and ticks < max(500, n_games * 80):
        ticks += 1
        raw_obs = observe_batch(b, False, 2)
        n = int(raw_obs["n"])
        if n == 0:
            break
        unpacked = unpack_rich_obs(raw_obs, 2)
        who = unpacked["who"]
        off = unpacked["offsets"]

        # Record subsample (every decision on preview + every 2nd battle tick) for speed & compactness
        picks = np.zeros(n, dtype=np.int64)
        for d in range(n):
            env_i, side_i = int(who[d, 0]), int(who[d, 1])
            s0, s1 = int(off[d]), int(off[d + 1])
            k_d = s1 - s0
            rm = refused.get((env_i, side_i))
            if rm is not None and len(rm) == k_d and (~rm).any():
                valid_idx = np.flatnonzero(~rm)
            else:
                valid_idx = np.arange(k_d, dtype=np.int64)
            picks[d] = int(rng.choice(valid_idx))

            if int(unpacked["preview"][d]) == 1 or ((ticks + d) % 2 == 0):
                opp_pk = slot_teams[env_i][1 - side_i]
                ids_row = unpacked["ids"][d]
                ck = (opp_pk, ids_row[6:12, 0].tobytes())
                tgt = foe_cache.get(ck)
                if tgt is None:
                    tgt = target_encoder.extract_foe_targets(ids_row, opp_pk)
                    foe_cache[ck] = tgt
                ids_l.append(ids_row.copy())
                mf_l.append(unpacked["mon_feat"][d].astype(np.float16))
                gf_l.append(unpacked["global_feat"][d].astype(np.float16))
                fit_l.append(tgt[0])
                fab_l.append(tgt[1])
                fmv_l.append(tgt[2])

        flags = np.frombuffer(b.step(picks.tolist()), dtype=np.uint8)
        for d in range(n):
            key = (int(who[d, 0]), int(who[d, 1]))
            if flags[d] & 1:
                k_d = int(off[d + 1] - off[d])
                rm = refused.get(key)
                if rm is None or len(rm) != k_d:
                    rm = np.zeros(k_d, dtype=bool)
                rm[int(picks[d])] = True
                refused[key] = rm
            else:
                refused.pop(key, None)

        dones = np.frombuffer(b.dones(), dtype=np.uint8)
        done_envs = np.flatnonzero((dones != 0) & active_slots)
        if len(done_envs) > 0:
            to_reset = []
            for ei_np in done_envs:
                ei = int(ei_np)
                games_done += 1
                refused.pop((ei, 0), None)
                refused.pop((ei, 1), None)
                if games_started < n_games:
                    slot_teams[ei] = (
                        teams[int(rng.integers(len(teams)))],
                        teams[int(rng.integers(len(teams)))],
                    )
                    to_reset.append(ei)
                    games_started += 1
                else:
                    active_slots[ei] = False
            if to_reset:
                b.reset_many(
                    to_reset,
                    [slot_teams[ei][0] for ei in to_reset],
                    [slot_teams[ei][1] for ei in to_reset],
                    [int(seed + 50000 + games_started + j) for j, _ in enumerate(to_reset)],
                )

    return {
        "ids": np.stack(ids_l, axis=0).astype(np.int16),
        "mon_feat": np.stack(mf_l, axis=0).astype(np.float16),
        "global_feat": np.stack(gf_l, axis=0).astype(np.float16),
        "foe_item": np.stack(fit_l, axis=0).astype(np.int16),
        "foe_ability": np.stack(fab_l, axis=0).astype(np.int16),
        "foe_moves": np.stack(fmv_l, axis=0).astype(np.int16),
    }


def _gather_csr_minibatch(
    data: dict[str, np.ndarray],
    idx_arr: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    lens = data["action_len"][idx_arr].astype(np.int64)
    starts = data["action_start"][idx_arr].astype(np.int64)
    total_rows = int(lens.sum())
    max_k = int(lens.max())

    row_parts = [np.arange(s, s + l, dtype=np.int64) for s, l in zip(starts, lens)]
    row_offsets = np.concatenate(row_parts, axis=0) if total_rows > 0 else np.zeros((0,), dtype=np.int64)
    group_idx = np.repeat(np.arange(len(idx_arr), dtype=np.int64), lens)
    cand_col = np.concatenate([np.arange(l, dtype=np.int64) for l in lens], axis=0)

    return {
        "ids": torch.as_tensor(data["ids"][idx_arr], dtype=torch.long, device=device),
        "mon_feat": torch.as_tensor(data["mon_feat"][idx_arr], dtype=torch.float32, device=device),
        "global_feat": torch.as_tensor(data["global_feat"][idx_arr], dtype=torch.float32, device=device),
        "action_meta": torch.as_tensor(data["action_meta"][row_offsets], dtype=torch.long, device=device),
        "action_calc": torch.as_tensor(data["action_calc"][row_offsets], dtype=torch.float32, device=device),
        "valid_flat": torch.ones((total_rows,), dtype=torch.bool, device=device),
        "group_idx": torch.as_tensor(group_idx, dtype=torch.long, device=device),
        "cand_col": torch.as_tensor(cand_col, dtype=torch.long, device=device),
        "cand_len": torch.as_tensor(lens, dtype=torch.long, device=device),
        "max_k": max_k,
        "target_idx": torch.as_tensor(data["target_idx"][idx_arr], dtype=torch.long, device=device),
        "preview": torch.as_tensor(data["preview"][idx_arr], dtype=torch.long, device=device),
        "force_switch": torch.as_tensor(data["force_switch"][idx_arr], dtype=torch.long, device=device),
        "tactical_flag": torch.as_tensor(data["tactical_flag"][idx_arr], dtype=torch.long, device=device),
        "value_target": torch.as_tensor(data["value_target"][idx_arr], dtype=torch.float32, device=device),
        "aux_target": torch.as_tensor(data["aux_target"][idx_arr], dtype=torch.float32, device=device),
        "elo": torch.as_tensor(data["elo"][idx_arr], dtype=torch.float32, device=device),
        "is_winner": torch.as_tensor(data["is_winner"][idx_arr], dtype=torch.float32, device=device),
        "foe_item": torch.as_tensor(data["foe_item"][idx_arr], dtype=torch.long, device=device),
        "foe_ability": torch.as_tensor(data["foe_ability"][idx_arr], dtype=torch.long, device=device),
        "foe_moves": torch.as_tensor(data["foe_moves"][idx_arr], dtype=torch.long, device=device),
    }


def _reinit_policy_heads(model: PokeZeroNet, npz_path: Path, device: torch.device) -> None:
    """Re-initialize policy projections & heads from fresh weights while keeping backbone/value/belief."""
    fresh = PokeZeroNet.from_npz(npz_path, config=model.config).to(device)
    pol_prefixes = (
        "state_pol.",
        "state_pol_ln.",
        "preview_state_pol.",
        "preview_state_pol_ln.",
        "action_in.",
        "action_in_ln.",
        "preview_action_in.",
        "preview_action_in_ln.",
        "policy_head1.",
        "policy_head2.",
        "preview_head1.",
        "preview_head2.",
    )
    f_sd = fresh.state_dict()
    m_sd = model.state_dict()
    reset_cnt = 0
    for k in list(m_sd.keys()):
        if k.startswith(pol_prefixes):
            m_sd[k] = f_sd[k].clone()
            reset_cnt += 1
    model.load_state_dict(m_sd, strict=True)
    del fresh
    print(f"[bc] Warm-reset policy heads: re-initialized {reset_cnt} parameter tensors.", flush=True)


@torch.no_grad()
def _eval_full_sheet_belief(
    model: PokeZeroNet,
    belief_buf: dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, float]:
    if not model.config.use_belief_head:
        return {}
    model.eval()
    tables = model.compute_entity_tables()
    n = len(belief_buf["ids"])
    acc = collections.defaultdict(float)
    cnt = 0
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        mb = {
            "ids": torch.as_tensor(belief_buf["ids"][s:e], dtype=torch.long, device=device),
            "mon_feat": torch.as_tensor(belief_buf["mon_feat"][s:e], dtype=torch.float32, device=device),
            "global_feat": torch.as_tensor(belief_buf["global_feat"][s:e], dtype=torch.float32, device=device),
            "foe_item": torch.as_tensor(belief_buf["foe_item"][s:e], dtype=torch.long, device=device),
            "foe_ability": torch.as_tensor(belief_buf["foe_ability"][s:e], dtype=torch.long, device=device),
            "foe_moves": torch.as_tensor(belief_buf["foe_moves"][s:e], dtype=torch.long, device=device),
        }
        _, _, _, mon_toks, _ = model.encode_state(mb["ids"], mb["mon_feat"], mb["global_feat"], tables, need_value=False, need_aux=False)
        b_out = model.predict_opponent_belief(mon_toks, tables)
        _, bm = compute_belief_loss(b_out, mb, label_smoothing=0.0)
        bsz = e - s
        for k, v in bm.items():
            acc[k] += float(v) * bsz
        cnt += bsz
    return {k: round(v / max(1, cnt), 4) for k, v in acc.items()}


@torch.no_grad()
def _check_tactic_unlock_raw(
    model: PokeZeroNet,
    val_teams: list[str],
    format_data: dict[str, Any],
    dex: Any,
    device: torch.device,
    n_games: int = 60,
    seed: int = 7777,
) -> dict[str, Any]:
    """Quick raw-policy check measuring mean Turn-1 move prior & deployment rate for key tactics."""
    import ninjask

    helper = FormatHelper(format_data)
    cat = build_catalog(format_data)
    mv_ids = list(cat["move_ids"])
    tracked = ("stealthrock", "trickroom", "toxicspikes", "protect", "recover", "roost", "yawn", "willowisp")
    tracked_teams: dict[str, list[str]] = {mv: [] for mv in tracked}
    for pk in val_teams:
        mvs = {helper.resolve_move(m) for mon in parse_packed_team(pk) for m in mon.moves}
        for mv in tracked:
            if mv in mvs:
                tracked_teams[mv].append(pk)

    model.eval()
    tables = model.compute_entity_tables()
    rng = np.random.default_rng(seed)
    res: dict[str, Any] = {}
    for mv in ("stealthrock", "trickroom", "toxicspikes", "protect", "recover"):
        holders = tracked_teams[mv]
        if not holders:
            continue
        prior_sum = 0.0
        can_use_cnt = 0
        used_cnt = 0
        games_to_run = min(max(12, n_games), len(holders) * 6)
        b = ninjask.Batch(dex, min(32, games_to_run))
        b.turn_limit = 50
        p1s = [holders[i % len(holders)] for i in range(b.size())] if hasattr(b, "size") else [holders[i % len(holders)] for i in range(min(32, games_to_run))]
        # Use single Batch wave for speed
        active_n = len(p1s)
        p2s = [val_teams[int(rng.integers(len(val_teams)))] for _ in range(active_n)]
        b.reset_many(list(range(active_n)), p1s, p2s, [seed + 100 + i for i in range(active_n)])
        active_slots = np.ones(active_n, dtype=bool)
        seen_can = set()
        seen_used = set()
        ticks = 0
        while active_slots.any() and ticks < 120:
            ticks += 1
            raw_obs = observe_batch(b, True, 2)
            n = int(raw_obs["n"])
            if n == 0:
                break
            unp = unpack_rich_obs(raw_obs, 2)
            who = unp["who"]
            off = unp["offsets"]
            lens = (off[1:] - off[:-1]).astype(np.int64)
            ids_t = torch.as_tensor(unp["ids"], dtype=torch.long, device=device)
            mf_t = torch.as_tensor(unp["mon_feat"], dtype=torch.float32, device=device)
            gf_t = torch.as_tensor(unp["global_feat"], dtype=torch.float32, device=device)
            am_t = torch.as_tensor(unp["action_meta"], dtype=torch.long, device=device)
            ac_t = torch.as_tensor(unp["action_calc"], dtype=torch.float32, device=device)
            g_t = torch.as_tensor(np.repeat(np.arange(n, dtype=np.int64), lens), dtype=torch.long, device=device)
            cl_t = torch.as_tensor(lens, dtype=torch.long, device=device)
            _, _, h_sp, mtok, oact = model.encode_state(ids_t, mf_t, gf_t, tables, need_value=False, need_aux=False)
            fl = model.score_actions(ids_t, tables[1], h_sp, mtok, oact, am_t, ac_t, g_t, cl_t).float().cpu().numpy()
            picks = np.zeros(n, dtype=np.int64)
            for d in range(n):
                s0, s1 = int(off[d]), int(off[d + 1])
                loc_l = fl[s0:s1]
                loc_l = loc_l - loc_l.max()
                p = np.exp(np.clip(loc_l, -40.0, 0.0))
                p /= p.sum()
                picks[d] = int(np.argmax(p))
                if int(who[d, 1]) == 0 and int(unp["preview"][d]) == 0:
                    ei = int(who[d, 0])
                    am_d = unp["action_meta"][s0:s1]
                    for ci in range(s1 - s0):
                        if am_d[ci, 0] == 1 and 0 <= am_d[ci, 3] < 4:
                            mid_c = int(unp["ids"][d, am_d[ci, 1], 3 + am_d[ci, 3]])
                            if 0 < mid_c < len(mv_ids) and to_id(mv_ids[mid_c]) == mv:
                                can_use_cnt += 1
                                seen_can.add(ei)
                                prior_sum += float(p[ci])
                                if picks[d] == ci:
                                    seen_used.add(ei)
                                break
            b.step(picks.tolist())
            dones = np.frombuffer(b.dones(), dtype=np.uint8)
            active_slots &= (dones == 0)
        used_cnt = len(seen_used)
        res[mv] = {
            "holder_teams": len(holders),
            "can_use_decisions": can_use_cnt,
            "mean_raw_prob": round(prior_sum / max(1, can_use_cnt), 4),
            "deploy_rate_games": round(used_cnt / max(1, len(seen_can)), 4),
        }
    return res


def train_bc_from_npz(
    *,
    npz_path: Path,
    format_json_path: Path,
    embeddings_path: Path,
    train_pool_path: Path,
    val_pool_path: Path,
    save_dir: Path,
    init_mode: str = "scratch",
    init_checkpoint: str = "",
    baseline_checkpoint: str = "",
    epochs: int = 8,
    batch_size: int = 512,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    value_coef: float = 0.5,
    aux_coef: float = 0.2,
    belief_coef: float = 0.25,
    preview_weight: float = 3.5,
    belief_games: int = 1500,
    val_belief_games: int = 300,
    eval_games: int = 200,
    seed: int = 2028,
    device_str: str = "auto",
    smoke: bool = False,
) -> dict[str, Any]:
    """Train a Gen-0 PokeZeroNet (obs_v2) from parsed human replay BC + 624-team Full-Sheet Belief."""
    import ninjask

    if smoke:
        epochs = 2
        batch_size = min(batch_size, 128)
        belief_games = min(belief_games, 24)
        val_belief_games = min(val_belief_games, 16)
        eval_games = min(eval_games, 16)

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str)
    _configure_cuda_perf(device)

    dex = ninjask.Dex.load(str(format_json_path))
    format_data = load_format_json(str(format_json_path))
    train_teams = _load_teams(str(train_pool_path))
    val_teams = _load_teams(str(val_pool_path))

    raw = np.load(str(npz_path))
    data = {k: raw[k] for k in raw.files}
    if smoke and len(data["target_idx"]) > 1500:
        # Take a balanced slice preserving both train & val replays in smoke mode
        keep_n = 1500
        end_row = int(data["action_start"][keep_n - 1] + data["action_len"][keep_n - 1])
        trimmed: dict[str, np.ndarray] = {}
        for k, v in data.items():
            if k in ("action_meta", "action_calc"):
                trimmed[k] = v[:end_row]
            else:
                trimmed[k] = v[:keep_n]
        data = trimmed

    # Deterministic 95/5 split by replay_idx
    uniq_replays = np.unique(data["replay_idx"])
    rng = np.random.default_rng(seed)
    perm_r = rng.permutation(uniq_replays)
    n_r_val = max(1, int(round(0.05 * len(perm_r))))
    val_rep_set = set(int(x) for x in perm_r[:n_r_val])
    is_val_step = np.array([int(r) in val_rep_set for r in data["replay_idx"]], dtype=bool)
    train_idx_all = np.flatnonzero(~is_val_step)
    val_idx_all = np.flatnonzero(is_val_step)

    print(
        f"[bc] Loaded {npz_path.name}: total_steps={len(data['target_idx'])}, "
        f"train_steps={len(train_idx_all)}, replay_val_steps={len(val_idx_all)}, "
        f"device={device}, init_mode={init_mode}",
        flush=True,
    )

    # Full-Sheet 624-Team & Val-120 Belief buffers
    train_belief_buf = _collect_full_sheet_belief_buffer(
        teams=train_teams, format_data=format_data, dex=dex, n_games=belief_games, seed=seed + 100
    )
    val_belief_buf = _collect_full_sheet_belief_buffer(
        teams=val_teams, format_data=format_data, dex=dex, n_games=val_belief_games, seed=seed + 200
    )
    print(
        f"[bc] Collected Full-Sheet Belief buffers: train_rows={len(train_belief_buf['ids'])}, "
        f"val120_rows={len(val_belief_buf['ids'])}",
        flush=True,
    )

    if init_mode == "scratch":
        cfg = PokeZeroConfig(
            species_dim=48,
            move_dim=48,
            ability_dim=32,
            item_dim=32,
            token_dim=256,
            num_heads=8,
            ffn_dim=512,
            num_attn_layers=5,
            hidden_dim=512,
            policy_dim=192,
            text_dropout=0.05,
            id_dropout=0.15,
            hidden_dropout=0.10,
            use_belief_head=True,
            obs_version=2,
            separate_preview_head=True,
            belief_mlp_layers=2,
            belief_label_smoothing=0.05,
            pp_aware_move_pool=True,
        )
        model = PokeZeroNet.from_npz(str(embeddings_path), config=cfg).to(device)
        opt, _ = _make_adamw(model.parameters(), lr=lr, weight_decay=weight_decay, device=device)
    elif init_mode == "warm_reset_policy":
        if not init_checkpoint:
            raise ValueError("--init-checkpoint is required when --init-mode=warm_reset_policy")
        model, _ = load_checkpoint(init_checkpoint, map_location=device, npz_path=str(embeddings_path))
        model.to(device)
        _reinit_policy_heads(model, Path(embeddings_path), device)
        model.set_dropout(hidden_dropout=0.10, text_dropout=0.05, id_dropout=0.15)
        pol_prefixes = (
            "state_pol.",
            "state_pol_ln.",
            "preview_state_pol.",
            "preview_state_pol_ln.",
            "action_in.",
            "action_in_ln.",
            "preview_action_in.",
            "preview_action_in_ln.",
            "policy_head1.",
            "policy_head2.",
            "preview_head1.",
            "preview_head2.",
        )
        head_params = [p for n, p in model.named_parameters() if n.startswith(pol_prefixes) and p.requires_grad]
        body_params = [p for n, p in model.named_parameters() if not n.startswith(pol_prefixes) and p.requires_grad]
        opt, _ = _make_adamw(
            [{"params": body_params, "lr": lr * 0.30}, {"params": head_params, "lr": lr}],
            lr=lr,
            weight_decay=weight_decay,
            device=device,
        )
    else:
        raise ValueError(f"Unsupported init_mode={init_mode!r}")

    save_dir.mkdir(parents=True, exist_ok=True)
    use_amp, amp_dtype = _select_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
    n_train_b = max(1, len(train_idx_all) // batch_size)
    total_opt_steps = max(1, epochs * n_train_b)
    warmup_steps = max(1, n_train_b // 2)
    step_i = 0

    best_val_score = 1e18
    epoch_logs: list[dict[str, Any]] = []
    n_bel_train = len(train_belief_buf["ids"])

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        perm = rng.permutation(train_idx_all)
        tr_pol, tr_val, tr_bel, tr_n = 0.0, 0.0, 0.0, 0
        for s in range(0, len(perm), batch_size):
            mb_idx = perm[s : s + batch_size]
            if len(mb_idx) < 4:
                continue
            step_i += 1
            for pg, blr in zip(opt.param_groups, base_lrs):
                if step_i <= warmup_steps:
                    pg["lr"] = blr * (step_i / warmup_steps)
                else:
                    prog = min(1.0, (step_i - warmup_steps) / max(1, total_opt_steps - warmup_steps))
                    pg["lr"] = blr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

            mb = _gather_csr_minibatch(data, mb_idx, device)
            bsz = len(mb_idx)

            # Sample matching Full-Sheet Belief minibatch
            bel_idx = rng.integers(0, n_bel_train, size=min(256, n_bel_train))
            bel_mb = {
                "ids": torch.as_tensor(train_belief_buf["ids"][bel_idx], dtype=torch.long, device=device),
                "mon_feat": torch.as_tensor(train_belief_buf["mon_feat"][bel_idx], dtype=torch.float32, device=device),
                "global_feat": torch.as_tensor(train_belief_buf["global_feat"][bel_idx], dtype=torch.float32, device=device),
                "foe_item": torch.as_tensor(train_belief_buf["foe_item"][bel_idx], dtype=torch.long, device=device),
                "foe_ability": torch.as_tensor(train_belief_buf["foe_ability"][bel_idx], dtype=torch.long, device=device),
                "foe_moves": torch.as_tensor(train_belief_buf["foe_moves"][bel_idx], dtype=torch.long, device=device),
            }

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                val_out, aux_out, flat_logits, rep_belief = model(
                    ids=mb["ids"],
                    mon_feat=mb["mon_feat"],
                    global_feat=mb["global_feat"],
                    action_meta=mb["action_meta"],
                    action_calc=mb["action_calc"],
                    group_idx=mb["group_idx"],
                    cand_len=mb["cand_len"],
                    use_id_residual=True,
                    return_belief=True,
                )
                tables_b = model.compute_entity_tables()
                _, _, _, bel_toks, _ = model.encode_state(
                    bel_mb["ids"], bel_mb["mon_feat"], bel_mb["global_feat"], tables_b, need_value=False, need_aux=False
                )
                fs_belief = model.predict_opponent_belief(bel_toks, tables_b)

            _, log_probs, _, _ = padded_logits_stats(
                flat_logits.float(), mb["group_idx"], mb["cand_col"], mb["valid_flat"], bsz, mb["max_k"]
            )
            tgt_lp = log_probs[torch.arange(bsz, device=device), mb["target_idx"]]
            # Sample weighting: Elo + Winner + Stage + Tactic
            elo_w = torch.clamp(0.6 + (mb["elo"] - 1200.0) / 250.0, 0.5, 2.0)
            win_w = torch.where(mb["is_winner"] > 0.5, elo_w.new_full((bsz,), 1.25), elo_w.new_full((bsz,), 0.80))
            stage_w = torch.where(
                mb["preview"] == 1,
                elo_w.new_full((bsz,), float(preview_weight)),
                torch.where(mb["force_switch"] == 1, elo_w.new_full((bsz,), 1.5), elo_w.new_full((bsz,), 1.0)),
            )
            tac_w = torch.where(
                mb["tactical_flag"] == 2,
                elo_w.new_full((bsz,), 2.0),
                torch.where(mb["tactical_flag"] == 1, elo_w.new_full((bsz,), 1.4), elo_w.new_full((bsz,), 1.0)),
            )
            w = elo_w * win_w * stage_w * tac_w
            pol_loss = (-(tgt_lp) * w).sum() / w.sum().clamp(min=1e-6)
            v_loss = F.smooth_l1_loss(val_out.float(), mb["value_target"], beta=0.25)
            a_loss = F.mse_loss(aux_out.float(), mb["aux_target"])
            bel_fs_loss, _ = compute_belief_loss(
                fs_belief, bel_mb, label_smoothing=float(model.config.belief_label_smoothing)
            )
            # Replay revealed-only item/ability belief (foe_moves are 0, so mv_valid is all False!)
            bel_rep_loss, _ = compute_belief_loss(
                rep_belief, mb, label_smoothing=float(model.config.belief_label_smoothing)
            )
            b_loss = bel_fs_loss + 0.25 * bel_rep_loss
            loss = (
                pol_loss
                + float(value_coef) * v_loss
                + float(aux_coef) * a_loss
                + float(belief_coef) * b_loss
                + 1e-5 * model.id_l2_loss().float()
            )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            scaler.step(opt)
            scaler.update()

            tr_pol += float(pol_loss.detach()) * bsz
            tr_val += float(v_loss.detach()) * bsz
            tr_bel += float(bel_fs_loss.detach()) * bsz
            tr_n += bsz

        # Evaluate on Replay Val split + Full-Sheet Val-120 Belief
        model.eval()
        v_pol, v_val_l, v_pv_hit, v_pv_n, v_bt_hit, v_bt_n, v_fs_hit, v_fs_n = 0.0, 0.0, 0, 0, 0, 0, 0, 0
        v_pv_ent, v_bt_ent, v_n = 0.0, 0.0, 0
        with torch.no_grad():
            for s in range(0, len(val_idx_all), batch_size):
                mb_idx = val_idx_all[s : s + batch_size]
                if len(mb_idx) == 0:
                    continue
                mb = _gather_csr_minibatch(data, mb_idx, device)
                bsz = len(mb_idx)
                val_out, _, flat_logits = model(
                    ids=mb["ids"],
                    mon_feat=mb["mon_feat"],
                    global_feat=mb["global_feat"],
                    action_meta=mb["action_meta"],
                    action_calc=mb["action_calc"],
                    group_idx=mb["group_idx"],
                    cand_len=mb["cand_len"],
                    use_id_residual=True,
                    return_belief=False,
                )
                logits_m, log_probs, _, ent = padded_logits_stats(
                    flat_logits.float(), mb["group_idx"], mb["cand_col"], mb["valid_flat"], bsz, mb["max_k"]
                )
                ce = -log_probs[torch.arange(bsz, device=device), mb["target_idx"]].mean()
                vl = F.smooth_l1_loss(val_out.float(), mb["value_target"], beta=0.25)
                pred = torch.argmax(logits_m, dim=-1)
                hits = (pred == mb["target_idx"]).cpu().numpy()
                pv_np = mb["preview"].cpu().numpy()
                fs_np = mb["force_switch"].cpu().numpy()
                ent_np = ent.cpu().numpy()
                for i in range(bsz):
                    if pv_np[i] == 1:
                        v_pv_n += 1
                        v_pv_hit += int(hits[i])
                        v_pv_ent += float(ent_np[i])
                    elif fs_np[i] == 1:
                        v_fs_n += 1
                        v_fs_hit += int(hits[i])
                    else:
                        v_bt_n += 1
                        v_bt_hit += int(hits[i])
                        v_bt_ent += float(ent_np[i])
                v_pol += float(ce) * bsz
                v_val_l += float(vl) * bsz
                v_n += bsz

        val120_bel = _eval_full_sheet_belief(model, val_belief_buf, device)
        val_metric = (v_pol / max(1, v_n)) + 0.5 * (v_val_l / max(1, v_n))
        rec = {
            "epoch": ep,
            "epoch_s": round(time.perf_counter() - t_ep, 2),
            "train_pol": round(tr_pol / max(1, tr_n), 4),
            "train_val": round(tr_val / max(1, tr_n), 4),
            "train_bel": round(tr_bel / max(1, tr_n), 4),
            "val_pol": round(v_pol / max(1, v_n), 4),
            "val_vloss": round(v_val_l / max(1, v_n), 4),
            "val_pv_top1": round(v_pv_hit / max(1, v_pv_n), 4),
            "val_bt_top1": round(v_bt_hit / max(1, v_bt_n), 4),
            "val_fs_top1": round(v_fs_hit / max(1, v_fs_n), 4),
            "val_pv_ent": round(v_pv_ent / max(1, v_pv_n), 4),
            "val_bt_ent": round(v_bt_ent / max(1, v_bt_n), 4),
            "val120_belief": val120_bel,
        }
        epoch_logs.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

        if val_metric < best_val_score:
            best_val_score = val_metric
            save_checkpoint(save_dir / "best.pt", model, extra={"bc_epoch": ep, "bc_rec": rec})

    save_checkpoint(save_dir / "last.pt", model, extra={"bc_epoch": epochs, "epoch_logs": epoch_logs})

    # Load best checkpoint for post-BC tactic unlock & quick eval
    best_model, _ = load_checkpoint(save_dir / "best.pt", map_location=device, npz_path=str(embeddings_path))
    best_model.to(device)
    tactic_unlock = _check_tactic_unlock_raw(best_model, val_teams, format_data, dex, device, n_games=40, seed=seed + 900)

    post_eval: dict[str, Any] = {}
    if eval_games > 0:
        n_env_ev = min(64, max(2, eval_games))
        post_eval["vs_heuristic_val_greedy"] = evaluate_agent(
            batch_cls=ninjask.Batch,
            dex=dex,
            model=best_model,
            teams=val_teams,
            opponent_kind="heuristic",
            opponent_model=None,
            n_games=eval_games,
            n_env=n_env_ev,
            seed=seed + 3000,
            device=device,
            greedy=True,
            turn_limit=120,
        )
        if baseline_checkpoint and Path(baseline_checkpoint).is_file():
            base_m, _ = load_checkpoint(baseline_checkpoint, map_location=device, npz_path=str(embeddings_path))
            base_m.to(device)
            post_eval["vs_baseline_val_greedy"] = evaluate_agent(
                batch_cls=ninjask.Batch,
                dex=dex,
                model=best_model,
                teams=val_teams,
                opponent_kind="snapshot",
                opponent_model=base_m,
                n_games=eval_games,
                n_env=n_env_ev,
                seed=seed + 4000,
                device=device,
                greedy=True,
                turn_limit=120,
            )
            post_eval["vs_baseline_val_t035"] = evaluate_agent(
                batch_cls=ninjask.Batch,
                dex=dex,
                model=best_model,
                teams=val_teams,
                opponent_kind="snapshot",
                opponent_model=base_m,
                n_games=eval_games,
                n_env=n_env_ev,
                seed=seed + 5000,
                device=device,
                greedy=False,
                temperature=0.35,
                turn_limit=120,
            )

    summary = {
        "init_mode": init_mode,
        "best_checkpoint": str(save_dir / "best.pt"),
        "epochs": epoch_logs,
        "tactic_unlock_raw": tactic_unlock,
        "post_eval": post_eval,
    }
    (save_dir / "bc_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary}, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Human replay obs_v2 BC parser & Gen-0 trainer.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("parse", help="Parse replays.jsonl.gz into CSR .npz")
    root = Path(__file__).resolve().parent.parent
    drive_art = Path(r"G:\マイドライブ\pokemonAI\artifacts")
    pp.add_argument("--replays", default=str(root / "replay_pools" / "reg_mc_bo1_top6000" / "replays.jsonl.gz"))
    pp.add_argument("--format-json", default=str(drive_art / "gen9championsbssregmc.json"))
    pp.add_argument("--train-pool", default=str(root / "artifacts" / "singles_pool_train_v2.txt"))
    pp.add_argument("--out-npz", default=str(root / "artifacts" / "replay_bc_v2.npz"))
    pp.add_argument("--out-stats", default=str(root / "artifacts" / "replay_bc_v2_stats.json"))
    pp.add_argument("--max-replays", type=int, default=0)
    pp.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2))))

    pt = sub.add_parser("train", help="Train Gen-0 BC model from replay_bc_v2.npz")
    pt.add_argument("--npz", required=True)
    pt.add_argument("--format-json", required=True)
    pt.add_argument("--embeddings", required=True)
    pt.add_argument("--train-pool", required=True)
    pt.add_argument("--val-pool", required=True)
    pt.add_argument("--save-dir", required=True)
    pt.add_argument("--init-mode", choices=["scratch", "warm_reset_policy"], default="scratch")
    pt.add_argument("--init-checkpoint", default="")
    pt.add_argument("--baseline-checkpoint", default="")
    pt.add_argument("--epochs", type=int, default=8)
    pt.add_argument("--batch-size", type=int, default=512)
    pt.add_argument("--lr", type=float, default=3e-4)
    pt.add_argument("--weight-decay", type=float, default=1e-4)
    pt.add_argument("--value-coef", type=float, default=0.5)
    pt.add_argument("--aux-coef", type=float, default=0.2)
    pt.add_argument("--belief-coef", type=float, default=0.25)
    pt.add_argument("--preview-weight", type=float, default=3.5)
    pt.add_argument("--belief-games", type=int, default=1500)
    pt.add_argument("--val-belief-games", type=int, default=300)
    pt.add_argument("--eval-games", type=int, default=200)
    pt.add_argument("--seed", type=int, default=2028)
    pt.add_argument("--device", default="auto")
    pt.add_argument("--smoke", action="store_true")

    args = p.parse_args()
    if args.cmd == "parse":
        stats = parse_replays_to_npz(
            replays_path=Path(args.replays),
            format_json_path=Path(args.format_json),
            train_pool_path=Path(args.train_pool),
            out_npz_path=Path(args.out_npz),
            out_stats_path=Path(args.out_stats),
            max_replays=args.max_replays,
            workers=args.workers,
        )
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    elif args.cmd == "train":
        train_bc_from_npz(
            npz_path=Path(args.npz),
            format_json_path=Path(args.format_json),
            embeddings_path=Path(args.embeddings),
            train_pool_path=Path(args.train_pool),
            val_pool_path=Path(args.val_pool),
            save_dir=Path(args.save_dir),
            init_mode=args.init_mode,
            init_checkpoint=args.init_checkpoint,
            baseline_checkpoint=args.baseline_checkpoint,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            value_coef=args.value_coef,
            aux_coef=args.aux_coef,
            belief_coef=args.belief_coef,
            preview_weight=args.preview_weight,
            belief_games=args.belief_games,
            val_belief_games=args.val_belief_games,
            eval_games=args.eval_games,
            seed=args.seed,
            device_str=args.device,
            smoke=bool(args.smoke),
        )


if __name__ == "__main__":
    main()
