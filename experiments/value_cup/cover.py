"""Choose moves by their incremental value across first appearances in practice."""

import json
from random import Random

import numpy as np

import ninjask

from .play import SIDES, actions, branch, game, lab, model, policy, step


def greedy(q, switch, k=4):
    """Columns represent moves. Break zero-gain ties in input order (incumbents first)."""
    best, chosen = np.asarray(switch).copy(), []
    for _ in range(k):
        gain = np.maximum(q - best[:, None], 0).sum(axis=0)
        gain[chosen] = -1
        j = int(gain.argmax())
        chosen.append(j)
        best = np.maximum(best, q[:, j])
    return chosen


def active(b):
    return json.loads(b.request("p1"))["side"]["pokemon"][0]["ident"].split(": ")[1]


def contexts(team, foes, value, rng):
    """Return the first normal decision of each brought member. Never use the
    opponent's realized simultaneous command to evaluate a hypothetical move.
    """
    found = {mon.split("|")[0]: [] for mon in team.split("]")}
    for foe in foes:
        seed = rng.randrange(2**31)
        history = game(team, foe, seed, value)["history"]
        b = ninjask.Battle(lab().dex, team, foe, seed)
        seen = set()
        for t, pair in enumerate(history):
            if t and b.needs_choice("p1") and b.needs_choice("p2"):
                choices = [actions(b, s) for s in SIDES]
                sid = active(b)
                if sid not in seen and any(c.startswith("move ") for c in choices[0]):
                    seen.add(sid)
                    _, mix = policy(b, value, choices, rng.getrandbits(48))
                    replies = [
                        (a, rng.getrandbits(48))
                        for a in rng.choices(choices[1], mix, k=2)
                    ]
                    found[sid].append((foe, seed, history[:t], replies))
            step(b, *pair)
    return found


def replay(team, sid, context):
    foe, seed, history, replies = context
    b = ninjask.Battle(lab().dex, team, foe, seed)
    b.set_logging(False)
    for a, c in history:
        if (
            b.ended
            or (a and a not in b.legal_choices("p1"))
            or (c and c not in b.legal_choices("p2"))
        ):
            return None
        try:
            step(b, a, c)
        except ValueError as e:
            if "Unavailable choice" not in str(e):
                raise
            return None
    if b.ended or not all(b.needs_choice(s) for s in SIDES) or active(b) != sid:
        return None
    if any(c not in actions(b, "p2") for c, _ in replies):
        return None
    return b


def table(teams, sid, context, value, single):
    # Rebuild from registration to reflect item triggers, choice locks and switch-in costs.
    # Use the same reply samples for all candidates and average before taking the maximum.
    replies = context[-1]
    rows, leaves, index = [], [], []
    for i, team in enumerate(teams):
        b = replay(team, sid, context)
        if b is None:
            rows.append(None)
            continue
        cmds = actions(b, "p1")
        if single:
            cmds = ["move 1"] if "move 1" in cmds else []
        rows.append(cmds)
        for a in cmds:
            index.append(i)
            leaves.extend(branch(b, a, c, seed) for c, seed in replies)
    q = np.array([-np.inf if r is None else -1.0 for r in rows])
    if leaves:
        np.maximum.at(q, index, value(leaves).reshape(-1, len(replies)).mean(1))
    return q


def cover_moves(team, slot, states, value):
    mon = team.split("]")[slot].split("|")
    sid, old = mon[0], mon[4].split(",")
    moves = list(dict.fromkeys(old + lab().moves(sid)))
    variants = [
        lab().edit(team, slot, moves=[m, *[x for x in old if x != m][:3]])
        for m in moves
    ]
    qs, baseline = [], []
    for ctx in states:
        b = replay(team, sid, ctx)
        if b is None:
            continue
        q = table(variants, sid, ctx, value, True)
        if not np.isfinite(q).all():
            continue
        qs.append(q)
        switch = (
            [branch(b, "switch 2", c, seed) for c, seed in ctx[-1]]
            if "switch 2" in actions(b, "p1")
            else []
        )
        baseline.append(float(value(switch).mean()) if switch else -1.0)
    if not qs:
        return old, old, {}
    q = np.array(qs)
    ids = greedy(q, baseline)
    avg = np.argsort(-q.mean(0), kind="stable")[:4]

    def stats(indices):
        curve = np.maximum(q[:, indices], np.array(baseline)[:, None])
        gain = curve.max(1).mean()
        return [
            float(gain),
            int(
                sum(
                    (curve[:, j] > np.delete(curve, j, axis=1).max(1)).any()
                    for j in range(4)
                )
            ),
        ]

    return (
        [moves[j] for j in ids],
        [moves[j] for j in avg],
        {
            "opportunities": len(qs),
            "moves": len(moves),
            "old": stats(range(4)),
            "cover": stats(ids),
            "mean": stats(avg),
        },
    )


def choose_item(team, slot, states, value):
    parts = [s.split("|") for s in team.split("]")]
    sid, item = parts[slot][0], parts[slot][2]
    other = {p[2] for i, p in enumerate(parts) if i != slot}
    items = list(dict.fromkeys([item, ""] + [s for s in lab().items if s not in other]))
    choices = [lab().edit(team, slot, item=s) for s in items]
    scores = np.mean([table(choices, sid, ctx, value, False) for ctx in states], axis=0)
    # A divergent prefix supplies no comparable estimate. Keep the set if all diverged.
    return choices[int(scores.argmax())] if np.isfinite(scores).any() else team


def edit(task):
    path, team, foes, seed = task
    value = model(path).evaluate
    states = contexts(team, foes, value, Random(seed))
    cover = mean = team
    records = {}
    for slot, (sid, rows) in enumerate(states.items()):
        if not rows:
            continue
        selected, avg, meta = cover_moves(team, slot, rows, value)
        cover = lab().edit(cover, slot, moves=selected)
        mean = lab().edit(mean, slot, moves=avg)
        records[sid] = meta
    tuned = cover
    for slot, rows in enumerate(states.values()):
        if rows:
            tuned = choose_item(tuned, slot, rows, value)
    return {
        "cover": lab().validate(cover),
        "mean": lab().validate(mean),
        "tuned": lab().validate(tuned),
        "edits": records,
    }


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("--seed", type=int, default=93333)
    args = cli.parse_args()
    rng = Random(args.seed)
    original = lab().team(rng)
    edited = edit(
        (args.weights, original, [lab().team(rng) for _ in range(8)], args.seed)
    )
    for old, new in zip(original.split("]"), edited["tuned"].split("]"), strict=True):
        sid, _, item, _, moves, *_ = old.split("|")
        after = new.split("|")
        seen = edited["edits"].get(sid, {}).get("opportunities", 0)
        print(f"{sid} ({seen}/8)  {item}  {moves}")
        print(f"  -> {after[2] or '(empty)'}  {after[4]}")
