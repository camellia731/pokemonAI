"""Offline diagnostic. No league results or training examples are written."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import ninjask
from pokezero.catalog import load_format_json
from pokezero.cycle_candidates import _legal, _sets
from pokezero.model import (
    load_checkpoint,
    observe_batch,
    unpack_rich_obs,
)
from pokezero.pilot_replay import Pilot as FrozenPilot
from pokezero.teams import FormatHelper
from review import counterplay_probe as cp

INPUT = Path("artifacts/phase4/direct_comparison/runs/paired003/inputs")
DECK = cp.DEX


class Pilot(FrozenPilot):
    def __init__(self):
        super().__init__(
            load_checkpoint(
                INPUT / "player.pt", map_location="cpu", npz_path=INPUT / "target.npz"
            )[0]
        )


def run_batch(pilot, cases, preview=False, force=None):
    # Each case = (packed, policy over public histories, foe script, seed, number of scripted turns)
    n = len(cases)
    wave = ninjask.Batch(DECK, n)
    wave.turn_limit = 120
    if preview:
        # Here cases are (left, right, seed) with the studied team in alternating seats.
        wave.reset_many(
            list(range(n)),
            [c[0] for c in cases],
            [c[1] for c in cases],
            [c[2] for c in cases],
        )
    else:
        wave.reset_many_with_preview(
            list(range(n)),
            [c[0] for c in cases],
            [cp.FOE] * n,
            [c[3] for c in cases],
            [0] * n,
            [0] * n,
        )
    previews = {}
    onward = [preview] * n
    seen = [""] * n
    mark = [0] * n
    values = [None] * n
    refused = {}
    for tick in range(300):
        data = unpack_rich_obs(observe_batch(wave, True, pilot.v), pilot.v)
        if not data["n"]:
            break
        logits, v = pilot.forward(data)
        forced = {}
        picks = []
        labels = []
        for row, (g, s) in enumerate(data["who"].tolist()):
            if not onward[g] and g not in forced:
                _, policy, op, _, limit = cases[g]
                if tick >= limit:
                    onward[g] = True
                else:
                    battle = wave.battle(g)
                    lines = battle.log("p1", mark[g])
                    mark[g] = battle.log_len()
                    if 1 <= tick <= 4:
                        seen[g] += next(
                            (
                                cp.MOVES.get(x.split("|")[3], "?")
                                for x in lines
                                if x.startswith("|move|p2a:")
                            ),
                            "?",
                        )
                    legal = [battle.legal_choices(side) for side in ("p1", "p2")]
                    c = cp.CMDS[int(cp.action(policy, seen[g]))]
                    d = cp.CMDS[int(op[min(tick, 3)])]
                    if (
                        battle.turn != tick + 1
                        or any(x.startswith("|faint|") for x in lines)
                        or c not in legal[0]
                        or d not in legal[1]
                    ):
                        onward[g] = True
                    else:
                        forced[g] = (legal[0].index(c), legal[1].index(d))
            lo, hi = data["offsets"][row : row + 2]
            scores = logits[lo:hi].copy()
            if onward[g]:
                if values[g] is None and s == 0:
                    values[g] = float((1 + v[row]) / 2)
                for ix in refused.get((g, s), ()):
                    if ix < len(scores):
                        scores[ix] = -np.inf
                if not np.isfinite(scores).any():
                    raise RuntimeError("no choice")
                choice = int(scores.argmax())
            else:
                choice = forced[g][s]
            if data["preview"][row]:
                legal = wave.battle(g).legal_choices("p" + str(s + 1))
                if force is not None and (force == "both" or s == g % 2):
                    choice = legal.index(
                        "team " + ("123" if force in ("both", "ours") else force[g])
                    )
                previews[g, s] = legal[choice].split()[1]
            labels.append((g, s))
            picks.append(choice)
        flags = np.frombuffer(wave.step(picks), np.uint8)
        for label, pick, flag in zip(labels, picks, flags, strict=True):
            if flag & 1:
                onward[label[0]] = True
                refused.setdefault(label, set()).add(pick)
            else:
                refused.pop(label, None)
    assert all(np.frombuffer(wave.dones(), np.uint8))
    if preview:
        return [(wave.winner(g), previews[g, 0], previews[g, 1]) for g in range(n)]
    return [(wave.winner(i), wave.turn(i), values[i]) for i in range(n)]


def run(pilot, cases, bs=128):
    return [
        result
        for i in range(0, len(cases), bs)
        for result in run_batch(pilot, cases[i : i + bs])
    ]


OPPONENTS = ["3444", "3334", "3434", "3344"]


def policy(scripts):
    return cp.compile_policy({op: (seq, None) for op, seq in scripts.items()})


def d1(net, limit=4):
    arms = [
        (cp.ORIGINAL, "02300"),
        (cp.ORIGINAL, policy({"3444": "04230", "3434": "04234", "3334": "04234"})),
        (
            cp.ORIGINAL,
            policy(
                {"3444": "02430", "3434": "02420", "3334": "02234", "3344": "02230"}
            ),
        ),
        (
            cp.HELMET,
            policy(
                {"3444": "02410", "3434": "02420", "3334": "02320", "3344": "02300"}
            ),
        ),
    ]
    seeds = range(41001, 41033)
    cases = [
        (team, p, op, i, limit) for team, p in arms for op in OPPONENTS for i in seeds
    ]
    rows = run(net, cases)
    for k in range(0, len(cases), len(seeds)):
        sub = rows[k : k + len(seeds)]
        w = Counter(r[0] for r in sub)
        local = cp.stats(*cases[k][:3], seeds)[0]
        print(
            "D1",
            k // (4 * len(seeds)),
            cases[k][2],
            local,
            round(np.mean([r[2] for r in sub]), 3),
            w["p1"],
            w["p2"],
            w[None],
            max(r[1] for r in sub),
        )


def proposals():
    helper = FormatHelper(load_format_json(INPUT / "fmt.json"), dex=DECK)
    data = json.loads(
        Path("artifacts/phase4/league_cycle/runs/003/prepared/plan.json").read_bytes()
    )
    pool = {}
    for team in data["pool"] + data["history"]:
        for m in team.split("]"):
            fields = m.split("|")
            sid = fields[1] or fields[0]
            if sid in pool:
                continue
            fields[0], fields[1] = sid, ""
            members = cp.ORIGINAL.split("]")
            members[2] = "|".join(fields)
            candidate = "]".join(members)
            if _legal(helper, candidate, _sets(candidate)):
                pool[sid] = candidate
    assert pool["hydreigon"] == cp.ORIGINAL
    return pool


def discover(pilot):
    pool = proposals()
    seeds = [43001, 43002]
    cases = [(team, "04234", "3334", i, 16) for team in pool.values() for i in seeds]
    rows = run(pilot, cases)
    scored = []
    for i, sid in enumerate(pool):
        outcomes = rows[i * len(seeds) : (i + 1) * len(seeds)]
        v = np.mean([r[2] for r in outcomes])
        w = sum(r[0] == "p1" for r in outcomes)
        scored.append((float(v), w, sid))
    print(
        "candidates",
        len(pool),
        Counter(w for v, w, sid in scored),
        Counter(x[0] for x in rows),
    )
    print("top by value", sorted(scored, reverse=True)[:6])
    print(
        "top by wins then value",
        sorted(scored, key=lambda r: (r[1], r[0]), reverse=True)[:6],
    )
    print("original", [r for r in scored if r[2] == "hydreigon"])
    print(
        "outcomes by V quartile",
        [
            sum(r[1] for r in p) / len(p) / len(seeds)
            for p in np.array_split(np.array(sorted((v, w) for v, w, _ in scored)), 4)
        ],
    )

    stones = {
        m["id"]
        for m in json.loads((INPUT / "fmt.json").read_bytes())["items"]
        if m.get("megaStone")
    }
    allowed = [
        r
        for r in scored
        if sum(m.split("|")[2] in stones for m in pool[r[2]].split("]")) <= 2
    ]
    best = max(allowed, key=lambda r: (r[1], r[0]))
    print("best with <= 2 mega stones", best)
    return best[2]


def preview_batch(pilot, cases, force=None):
    return run_batch(pilot, cases, preview=True, force=force)


def confirm(pilot):
    pool = proposals()
    names = ["hydreigon", "bellibolt"]
    for sid in names:
        print(sid, pool[sid].split("]")[2])
    seeds = range(45001, 45065)
    cases = [(pool[s], "04234", "3334", i, 16) for s in names for i in seeds]
    rows = run(pilot, cases)
    for ix, s in enumerate(names):
        vals = rows[ix * len(seeds) : (ix + 1) * len(seeds)]
        print(s, Counter(v[0] for v in vals), np.mean([v[2] for v in vals]))


def compare(pilot):
    pool = proposals()
    for sid in ("hydreigon", "bellibolt"):
        cases = []
        for i in range(47001, 47033):
            cases.extend([(pool[sid], cp.FOE, i), (cp.FOE, pool[sid], i)])
        for mode in ("both", "ours", None):
            results = preview_batch(pilot, cases, mode)
            print(
                sid,
                mode,
                sum(z[0] == "p" + str(i % 2 + 1) for i, z in enumerate(results)),
                sum(z[0] is None for z in results),
                Counter((v[1 + i % 2], v[2 - i % 2]) for i, v in enumerate(results)),
            )


def variant(pilot):
    pool = proposals()
    raw = ninjask.Battle(DECK, pool["bellibolt"], cp.FOE, 1)
    lineups = [
        v.split()[1] for v in raw.legal_choices("p1") if set(v.split()[1]) < set("3456")
    ]

    def test(sid, plans, seeds):
        cases = []
        force = []
        for sel in plans:
            for i in seeds:
                cases.extend([(pool[sid], cp.FOE, i), (cp.FOE, pool[sid], i)])
                force.extend([sel, sel])
        results = []
        for i in range(0, len(cases), 96):
            results.extend(preview_batch(pilot, cases[i : i + 96], force[i : i + 96]))
        assert all(r[2 - i % 2] == "214" for i, r in enumerate(results))
        out = Counter({k: 0 for k in plans})
        for i, row in enumerate(results):
            out[force[i]] += (
                0.5 if row[0] is None else float(row[0] == "p" + str(i % 2 + 1))
            )
        print(sid, len(seeds) * 2, dict(out), flush=True)
        return out

    scored = test("bellibolt", lineups, range(48001, 48009))
    best = max((l for l in lineups if "3" in l), key=lambda l: scored[l])
    for s in ("bellibolt", "hydreigon"):
        test(s, [best, "645"], range(49001, 49033))


def mixture():
    other = policy({"3444": "04230", "3434": "04234", "3334": "04234"})
    base = policy({"3444": "02430", "3434": "02420", "3334": "02234", "3344": "02230"})
    late = {**base, **{k: v for k, v in other.items() if k.startswith("34")}}
    for seeds in (cp.TRAIN, cp.TEST, range(32001, 33025)):
        print("prefix comparison", seeds)
        for p in (other, base, late):
            print([cp.stats(cp.ORIGINAL, p, o, seeds)[0] for o in OPPONENTS])


if __name__ == "__main__":
    torch.set_num_threads(2)
    pilot = Pilot()
    mixture()
    d1(pilot, 4)
    d1(pilot, 16)
    assert discover(pilot) == "bellibolt"
    confirm(pilot)
    compare(pilot)
    variant(pilot)
