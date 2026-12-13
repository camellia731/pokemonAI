"""Two-decision offline discovery probe. Run python -B -m review.joint_probe.

Use the first 12 archived pairs in order and lead the first three on each side.
Positive indices request the lead's move without Mega, zero leaves Raw in charge.
Unusable suggestions fall back to Raw, including after a knockout. The second
study uses a separate seed panel and was designed after seeing the first.
"""

import os

os.environ.setdefault("RAYON_NUM_THREADS", "2")
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

import ninjask
from pokezero.model import observe_batch, unpack_rich_obs
from review.partner_probe import DECK, Pilot

root = Path("artifacts/phase4/league_cycle/runs/003")
plan = json.loads((root / "prepared/plan.json").read_bytes())
pairs = list(zip(plan["pool"][:12], plan["history"][:12], strict=True))
moves = [t.split("|")[4].split(",") for t, f in pairs]
actions = list(product(range(5), repeat=2))
singles = [p for p in actions if not all(p)]
double = [p for p in actions if all(p)]


def reply_test(b, side, tick, instruction):
    # The second study only changes commands at the first two simultaneous
    # decisions. If an immediate replacement intervenes, leave play to Raw.
    a, stay_or_switch, reply = instruction
    if tick >= 2 or b.turn != tick + 1:
        return None
    if side == 1:
        return f"move {reply}" if tick == 1 and reply else None
    if tick == 0 or not stay_or_switch:
        return f"move {a}"
    return f"switch {stay_or_switch + 1}"


def wave(pilot, specs):
    batch = ninjask.Batch(DECK, len(specs))
    batch.turn_limit = 120
    cases = [(*(pairs[i][::-1] if seat else pairs[i]), seed, 0, 0) for i, _, seed, seat in specs]
    batch.reset_many_with_preview(list(range(len(cases))), *map(list, zip(*cases, strict=True)))
    denied = {}
    tried = [set() for _ in specs]
    applied = [set() for _ in specs]
    for tick in range(300):
        obs = unpack_rich_obs(observe_batch(batch, True, pilot.v), pilot.v)
        if not obs["n"]:
            break
        scores = pilot.forward(obs)[0]
        rows = list(map(tuple, obs["who"].tolist()))
        forced = {}
        picks = []
        for row, (g, s) in enumerate(rows):
            st, end = obs["offsets"][row : row + 2]
            ls = scores[st:end].copy()
            for deny in denied.get((g, s), ()):
                if deny < len(ls):
                    ls[deny] = -np.inf
            assert np.isfinite(ls).any()
            pick = int(ls.argmax())
            idx, policy, _, seat = specs[g]
            if len(policy) == 3:
                if tick < 2:
                    b = batch.battle(g)
                    name = reply_test(b, int(s != seat), tick, policy)
                    if name:
                        pick = b.legal_choices(f"p{s + 1}").index(name)
                        if s == seat:
                            forced[g] = tick + 1
            elif s == seat and batch.turn(g) in (1, 2):
                t = batch.turn(g)
                cmd = policy[t - 1]
                if cmd and t not in tried[g]:
                    b = batch.battle(g)
                    who = "p" + str(seat + 1)
                    req = json.loads(b.request(who))
                    if "active" in req and not req.get("forceSwitch"):
                        tried[g].add(t)
                        actor = req["side"]["pokemon"][0]["ident"].split(": ", 1)[-1]
                        if actor == pairs[idx][0].split("|")[0]:
                            ids = [m["id"] for m in req["active"][0]["moves"]]
                            target = moves[idx][cmd - 1]
                            if target in ids:
                                legal = b.legal_choices(who)
                                name = "move " + str(ids.index(target) + 1)
                                if name in legal and np.isfinite(ls[legal.index(name)]):
                                    pick = legal.index(name)
                                    forced[g] = t
            picks.append(pick)
        flags = np.frombuffer(batch.step(picks), np.uint8)
        for (g, s), flag, pick in zip(rows, flags, picks, strict=True):
            if flag & 1:
                assert len(specs[g][1]) != 3 or tick >= 2
                denied.setdefault((g, s), set()).add(pick)
            else:
                denied.pop((g, s), None)
                if s == specs[g][3] and g in forced:
                    applied[g].add(forced[g])
    assert all(batch.dones())
    out = []
    for g, (_, _, _, seat) in enumerate(specs):
        w = batch.winner(g)
        assert w is not None or batch.battle(g).ended
        out.append((0.5 if w is None else int(w == "p" + str(seat + 1)), len(applied[g])))
    return out


def play(pilot, choices, seeds):
    records = [
        (i, p, k, s) for i, group in choices.items() for p in group for k in seeds for s in (0, 1)
    ]
    results = {}
    for offset in range(0, len(records), 128):
        chunk = records[offset : offset + 128]
        for (i, p, k, s), v in zip(chunk, wave(pilot, chunk), strict=True):
            results.setdefault((i, p), []).append(v)
    return results


def study(pilot):
    train = play(pilot, dict.fromkeys(range(len(pairs)), actions), range(572000, 572003))
    chosen = {}
    best_single = {}
    for i in range(len(pairs)):

        def score(p, i=i):
            return sum(x for x, _ in train[i, p])

        def rank(p):
            # If training scores tie, prefer the least redundant two instructions.
            a, b = p
            return score(p), -max(score((a, 0)), score((0, b))), -score((a, 0)) - score((0, b))

        p = max(double, key=rank)
        q = best_single[i] = max(singles, key=score)
        a, b = p
        chosen[i] = list(dict.fromkeys([p, (a, 0), (0, b), (0, 0), q]))
        print(
            i, p, q, [score(r) for r in chosen[i]], pairs[i][0].split("|")[0], moves[i], flush=True
        )
    held = play(pilot, chosen, range(573000, 573016))
    total = np.zeros(3)
    for i, group in chosen.items():
        scores = {r: sum(x for x, _ in held[i, r]) for r in group}
        total += [scores[0, 0], scores[best_single[i]], scores[group[0]]]
        print(i, scores, "both submitted", sum(n == 2 for _, n in held[i, group[0]]))
    print("Raw, best training single or Raw, training double", total, flush=True)

    # Post hoc: full tables for two cases that looked promising at discovery.
    check = play(pilot, {i: actions for i in (3, 7)}, range(574000, 574016))
    for i in (3, 7):
        print(
            i, np.array([sum(x for x, _ in check[i, r]) for r in actions]).reshape(5, 5), flush=True
        )

    # Scarf lead on card 3: repeat the locked move or switch to slot 2/3.
    # The omitted third move locks continuation automatically.
    grid = list(product((1, 2, 4), range(3), range(5)))
    result = play(pilot, {3: grid}, range(575000, 575016))
    for a in (1, 2, 4):
        print("T1", a, "rows: stay, switch 2/3. columns: Raw, opponent moves 1-4")
        for h in range(3):
            cells = [result[3, (a, h, r)] for r in range(5)]
            print(
                [sum(x for x, _ in cell) for cell in cells],
                "both submitted",
                [sum(n == 2 for _, n in cell) for cell in cells],
            )


if __name__ == "__main__":
    torch.set_num_threads(2)
    study(Pilot())
