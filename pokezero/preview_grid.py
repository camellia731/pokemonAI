"""Score candidate teams against frozen public previews.

Rows follow pool order. Columns follow history, then targets in JSON insertion
order. Each entry estimates the candidate's win probability before selection.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import ninjask
from pokezero.cycle_candidates import _check_roster, _probabilities
from pokezero.model import encode_tracker_state, load_checkpoint, model_obs_version


def _view(dex, own, foe, version):
    battle = ninjask.Battle(dex, own, foe, 0)
    battle.set_logging(True)
    tracker = ninjask.Tracker(dex, "p1")
    tracker.feed(battle.log("p1", 0))
    tracker.feed_battle(battle)
    ids, features, global_state = encode_tracker_state(tracker, True, False, version)
    side = len(ids) // 2
    if global_state[1] != 1 or ids[side:, 1:].any():
        raise ValueError("Expected team preview with only public opposing species IDs")
    return ids, features, global_state


def _halves(dex, pool, foes, version, device):
    # Before the first choice each side's features are independent of the other
    # six. Check the fixed half and shared state as we populate both caches.
    ids, mon, g = _view(dex, pool[0], foes[0], version)
    size = len(ids) // 2

    def collect(pairs, kept, fixed):
        rows = []
        for own, foe in pairs:
            i, m, glob = _view(dex, own, foe, version)
            if not (
                np.array_equal(g, glob)
                and np.array_equal(ids[fixed], i[fixed])
                and np.array_equal(mon[fixed], m[fixed])
            ):
                raise ValueError("Preview features cannot be factored by team")
            rows.append((i[kept], m[kept]))
        return tuple(
            torch.as_tensor(np.stack(xs), device=device)
            for xs in zip(*rows, strict=True)
        )

    left, right = slice(None, size), slice(size, None)
    own = collect(((t, foes[0]) for t in pool), left, right)
    other = collect(((pool[0], t) for t in foes), right, left)
    return own, other, torch.as_tensor(g, device=device)


@torch.inference_mode()
def preview_grid(plan, *, player, format_json, embeddings, device="cpu"):
    pool, history, targets = plan["pool"], plan["history"], plan["targets"]
    _check_roster(pool)
    _check_roster(history)
    if len(pool) < 2 or not isinstance(targets, dict) or not targets:
        raise ValueError("Expected at least two candidates and one named target")
    for t in targets.values():
        _check_roster([t])
    p = _probabilities(plan["p"])
    if p.shape != (len(history),) or not np.isclose(p.sum(), 1):
        raise ValueError("Invalid league weights")
    for key, path in (
        ("player", player),
        ("format_json", format_json),
        ("embeddings", embeddings),
    ):
        with Path(path).open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if plan.get("hashes", {}).get(key) != digest:
            raise ValueError(f"Plan hash mismatch for {key}")

    dex = ninjask.Dex.load(str(format_json))
    model, _ = load_checkpoint(player, map_location="cpu", npz_path=embeddings)
    model = model.eval().to(device)
    # Production nominates against the league itself. Score each card once.
    league_only = history == list(targets.values())
    foes = history if league_only else history + list(targets.values())
    (own_ids, own_mon), (foe_ids, foe_mon), g = _halves(
        dex, pool, foes, model_obs_version(model), device
    )
    tables = model.compute_entity_tables()
    n = len(foes)
    result = torch.empty((len(pool), n), device=device, dtype=torch.float32)
    for i in range(len(pool)):
        ids = torch.cat([own_ids[i].expand(n, -1, -1), foe_ids], dim=1).long()
        mon = torch.cat([own_mon[i].expand(n, -1, -1), foe_mon], dim=1)
        value = model.encode_state(ids, mon, g.expand(n, -1), tables, need_aux=False)[0]
        result[i] = (1 + value) / 2
    grid = result.cpu().numpy()
    if not ((0 <= grid) & (grid <= 1)).all():
        raise ValueError("Invalid model probabilities")
    return np.concatenate([grid, grid], axis=1) if league_only else grid


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--player", type=Path, required=True)
    cli.add_argument("--format-json", type=Path, required=True)
    cli.add_argument("--embeddings", type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    grid = preview_grid(
        plan,
        player=args.player,
        format_json=args.format_json,
        embeddings=args.embeddings,
        device=args.device,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.save(f, grid, allow_pickle=False)


if __name__ == "__main__":
    main()
