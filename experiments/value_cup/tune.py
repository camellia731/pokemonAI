"""Gen-8 set repair. All proposals start from registration, never a mutated battle."""

import argparse
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import torch

import ninjask
from pokezero.cycle_runner import freeze, hashes, read
from pokezero.duo_battle import validate_team
from pokezero.search_leaves import _run_leaf_batch_settle_and_eval
from pokezero.teams import FormatHelper, to_id

from .practice import FILES, SIDES, Path, active, fingerprint, pilot

# Order H,A,B,C,D,S. Include the incumbent in addition to all 12 generic builds.
SPREADS = [
    (nature, points)
    for points, natures in [
        ("2,32,,,,32", ("Adamant", "Jolly")),
        ("2,,,32,,32", ("Modest", "Timid")),
        ("32,32,,,,2", ("Adamant", "Brave")),
        ("32,,,32,,2", ("Modest", "Quiet")),
        ("32,,32,,,2", ("Bold", "Impish")),
        ("32,,,,32,2", ("Calm", "Careful")),
    ]
    for nature in natures
]


@lru_cache(maxsize=1)
def resources():
    torch.set_num_threads(1)
    dex = ninjask.Dex.load(str(FILES["format_json"]))
    return FormatHelper(read(FILES["format_json"]), dex), pilot()


def positions(games, actor):
    # Interleave first appearances across games before taking additional turns.
    grouped = [
        [(i, s) for s in g["states"] if s["actor"] == actor]
        for i, g in enumerate(games)
    ]
    return [rows[t] for t in range(24) for rows in grouped if len(rows) > t][:24]


def replay(dex, team, games, contexts, verify=False, used=None):
    """Yield only reachable, matched requests. A changed prefix can end early."""
    targets = defaultdict(dict)
    for j, (i, state) in enumerate(contexts):
        targets[i][state["at"]] = (j, state)
    for i, by_step in targets.items():
        game = games[i]
        b = ninjask.Battle(dex, team, game["foe"], game["seed"])
        b.set_logging(True)
        trackers = [ninjask.Tracker(dex, side) for side in SIDES]
        mark = 0
        last = max(by_step)
        for t in range(last + 1):
            if b.ended:
                break
            for side, tr in zip(SIDES, trackers, strict=True):
                tr.feed(b.log(side, mark))
                if b.needs_choice(side):
                    tr.feed_battle(b)
            mark = b.log_len()
            if t in by_step:
                j, st = by_step[t]
                if verify and fingerprint(b) != st["board"]:
                    raise ValueError("Practice replay diverged")
                if (
                    b.turn == st["turn"]
                    and all(b.needs_choice(side) for side in SIDES)
                    and active(b, "p1") == st["actor"]
                    and active(b, "p2") == st["target"]
                    and all(r in b.legal_choices("p2") for r, _ in st["samples"])
                ):
                    yield j, b.copy(), trackers[0].copy(), trackers[1].copy()
            if t == last:
                break
            pair = game["history"][t]
            if any(
                bool(c) != b.needs_choice(s) or (c and c not in b.legal_choices(s))
                for s, c in zip(SIDES, pair, strict=True)
            ):
                break
            if (
                used is not None
                and pair[0].startswith("move ")
                and active(b, "p1") == contexts[0][1]["actor"]
            ):
                used.add(int(pair[0].split()[1]) - 1)
            try:
                for side, cmd in zip(SIDES, pair, strict=True):
                    if cmd:
                        b.choose(side, cmd)
            except ValueError as e:
                if "Unavailable choice" not in str(e):
                    raise
                break


@torch.inference_mode()
def score(teams, games, contexts, *, used=None, move=None, fixed=None):
    """One step, including forced replacement choices. Average replies before maximizing."""
    helper, model = resources()
    results = [[{} for _ in contexts] for _ in teams]
    nodes, specs, keys = [], [], []
    matched = set()

    def flush():
        if not specs:
            return
        lb = ninjask.LeafBatch.fork_and_step(
            *map(list, zip(*nodes, strict=True)), specs
        )
        status, term, ix, v = _run_leaf_batch_settle_and_eval(
            lb, model.v, model.net, model.tables, model.device
        )
        values = np.where(status == 1, term, np.nan)
        values[ix] = v
        for (k, j, cmd), q in zip(keys, values.reshape(-1, 2).mean(1), strict=True):
            if np.isfinite(q):
                results[k][j][cmd] = float(q)
        nodes.clear()
        specs.clear()
        keys.clear()

    for k, team in enumerate(teams):
        for j, b, t1, t2 in replay(
            helper.dex, team, games, contexts, used is not None, used
        ):
            matched.add(j)
            cmds = b.legal_choices("p1")
            if move is not None:
                cmds = [c for c in cmds if c.split()[:2] == ["move", str(move + 1)]]
            if fixed is not None:
                cmds = [c for c in cmds if c == fixed[j]]
            if not cmds:
                continue
            ix = len(nodes)
            nodes.append((b, t1, t2))
            for c in cmds:
                keys.append((k, j, c))
                for r, seed in contexts[j][1]["samples"]:
                    specs.append((ix, ix, ix, 0, c, r, seed, 0))
            if len(specs) >= 768:
                flush()
    flush()
    if used is not None and (
        len(matched) != len(contexts) or any(not x for x in results[0])
    ):
        raise ValueError("Unmatched baseline decision")
    return results


def choose(contexts, deltas):
    """One vote per practice game. Abstain on divergent states, keep incumbent on ties."""
    ids = np.array([i for i, _ in contexts])
    delta = np.asarray(deltas)
    coverage = np.isfinite(delta).mean(1)
    by_game = np.stack(
        [np.nan_to_num(delta[:, ids == i]).mean(1) for i in np.unique(ids)], axis=1
    )
    gain = by_game.mean(1)
    support = (by_game > 0.02).sum(1)
    allowed = (support >= 2) & (coverage >= 0.8) & (gain > 0.02)
    if not allowed.any():
        return None, {}
    k = int(np.argmax(np.where(allowed, gain, -np.inf)))
    return k, {
        "gain": float(gain[k]),
        "support": int(support[k]),
        "matched": float(coverage[k]),
    }


def with_set(team, slot, fields):
    parts = team.split("]")
    parts[slot] = "|".join(fields)
    return "]".join(parts)


def peak(rows):
    return np.array([max(row.values(), default=np.nan) for row in rows])


def edit_slot(original, slot, games, occupied):
    h, _ = resources()
    fields = original.split("]")[slot].split("|")
    sid = fields[1] or fields[0]
    contexts = positions(games, sid)
    n = len({i for i, _ in contexts})
    log = {"actor": sid, "positions": len(contexts), "games": n}
    if n < 2:
        return fields, fields, log

    used = set()
    (base,) = score([original], games, contexts, used=used)
    old = fields[4].split(",")
    # One local maximum-coverage swap. Never reinterpret any earlier move command.
    rests = {}
    for m in range(4):
        if m not in used:
            rests[m] = np.array(
                [
                    max(
                        (
                            v
                            for c, v in row.items()
                            if c.split()[:2] != ["move", str(m + 1)]
                        ),
                        default=-1.0,
                    )
                    for row in base
                ]
            )
    pool = sorted(h.supported_moves.intersection(h.learnsets[sid]).difference(old))
    if rests and pool:
        slot_id = max(rests, key=lambda m: rests[m].mean())
        choices = [
            fields[:4]
            + [",".join(old[:slot_id] + [v] + old[slot_id + 1 :])]
            + fields[5:]
            for v in pool
        ]
        variants = [with_set(original, slot, x) for x in choices]
        rows = score(variants, games, contexts, move=slot_id)
        q = np.fmax([peak(row) for row in rows], rests[slot_id])
        best, stats = choose(contexts, q - peak(base))
        log.update(move_tests=len(pool))
        if best is not None:
            fields = choices[best]
            log["move"] = dict(stats, removed=old[slot_id], added=pool[best])
            (base,) = score([variants[best]], games, contexts)
    moved = fields
    abilities = sorted(
        set(map(to_id, h.species_by_id[sid]["abilities"].values()))
        & h.supported_abilities
    )
    for stage in ("build", "item"):
        if stage == "build":
            styles = list(dict.fromkeys([tuple(fields[5:7])] + SPREADS))
            choices = [
                fields[:3] + [a, fields[4], nature, pts] + fields[7:]
                for a in abilities
                for nature, pts in styles
            ]
        else:
            # Preserve Mega roles and do not take another slot's item.
            if h.items_by_id.get(fields[2], {}).get("megaStone"):
                continue
            choices = [
                fields[:2] + [it] + fields[3:]
                for it in sorted(h.items_by_id)
                if it in h.supported_items
                and it not in occupied
                and not h.items_by_id[it].get("megaStone")
            ]
        choices = [x for x in choices if x != fields]
        if not choices:
            continue
        # Keep our best command fixed within this comparison. Do not grant edits
        # a new legal command when an item, ability or speed changes the prefix.
        fixed = [max(row, key=row.get) if row else None for row in base]
        variants = [with_set(original, slot, x) for x in choices]
        rows = score(variants, games, contexts, fixed=fixed)
        best, stats = choose(contexts, np.array([peak(r) for r in rows]) - peak(base))
        log[stage + "_tests"] = len(variants)
        if best is not None:
            fields = choices[best]
            log[stage] = stats
            if stage == "build":
                (base,) = score([variants[best]], games, contexts)
    return moved, fields, log


def tune(args):
    out, i, original = args
    dest = out / "edits" / f"{i:03d}.json"
    if dest.exists():
        return
    began = time.monotonic()
    h, _ = resources()
    games = read(out / "practice" / dest.name)
    occupied = {s.split("|")[2] for s in original.split("]")}
    moves, full, logs = [], [], []
    for slot in range(6):
        m, f, log = edit_slot(original, slot, games, occupied)
        moves.append("|".join(m))
        full.append("|".join(f))
        occupied.add(f[2])
        logs.append(log)
    body = []
    for old, new in zip(original.split("]"), full, strict=True):
        fields = new.split("|")
        fields[4] = old.split("|")[4]
        body.append("|".join(fields))
    variants = {
        k: validate_team(h.dex, h, sets, 6)
        for k, sets in (("moves", moves), ("full", full), ("body", body))
    }
    freeze(dest, dict(original=original, logs=logs, **variants))
    print(
        i,
        round(time.monotonic() - began, 1),
        "s",
        [sum(k in r for r in logs) for k in ("move", "build", "item")],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    plan = read(args.out / "plan.json")
    if plan["hashes"] != hashes(FILES):
        raise ValueError("Changed weights")
    jobs = [
        (args.out, i, team) for i, team in enumerate(plan["original"][: args.limit])
    ]
    if args.workers == 1:
        for job in jobs:
            tune(job)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(tune, jobs))
