"""Offline paired replay. Discover a switch or move to test, then freeze it for new seeds."""

import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from typing import NamedTuple

import numpy as np

from pokezero.pilot_study import label
from review.bench_probe import g, observe, rosters
from review.innovation_ablation import cases

OUT = Path("review/branch_results.json")


class Edit(NamedTuple):
    step: int
    turn: int
    role: str
    actor: str
    phase: str
    before: str
    after: str


def choose(turn, step, role, req, options, greedy, script):
    actor = req["side"]["pokemon"][0]["ident"].split(": ", 1)[-1]
    phase = "replacement" if req.get("forceSwitch") else "action"
    name = label(req, options[greedy])
    key = (role, actor, phase, name)
    for edit in script:
        if edit[2:-1] == key and (edit.step < 0 or edit[:2] == (step, turn)):
            legal = [
                i for i, opt in enumerate(options) if label(req, opt) == edit.after
            ]
            if len(legal) == 1:
                return legal[0], (actor, phase, edit.after), "applied"
            return greedy, (actor, phase, name), "unavailable"
    return greedy, (actor, phase, name), None


def replay(side, opponent, seeds, script=()):
    """One batch per condition. No counterpart trajectory or opponent request enters choose()."""
    team, row = side
    enemy, col = opponent
    batch = g.ninjask.Batch(g.pp.DECK, len(seeds) * 2)
    batch.turn_limit = 120
    pairs = []
    for s in seeds:
        pairs.extend(
            [
                (team, enemy, s, g.ids[row], g.ids[col]),
                (enemy, team, s, g.ids[col], g.ids[row]),
            ]
        )
    batch.reset_many_with_preview(list(range(len(pairs))), *map(list, zip(*pairs)))
    traces = [[] for _ in pairs]
    applied = [{} for _ in pairs]
    refused = {}
    for _ in range(300):
        obs = observe(batch)
        if not obs["n"]:
            break
        scores = g.pilot.forward(obs)[0]
        pending = obs["who"].tolist()
        frames = {}
        attempted = {}
        picks = []
        for i, (k, seat) in enumerate(pending):
            if k not in frames:
                b = batch.battle(k)
                frames[k] = (b, b.log_len(), {})
            b, start, decisions = frames[k]
            which = "p" + str(seat + 1)
            role = "us" if k % 2 == seat else "foe"
            req = json.loads(b.request(which))
            legal = b.legal_choices(which)
            lo, hi = obs["offsets"][i : i + 2]
            logits = scores[lo:hi].copy()
            assert len(legal) == len(logits)
            for j in refused.get((k, seat), ()):
                if j < len(logits):
                    logits[j] = -np.inf
            assert np.isfinite(logits).any()
            step = len(traces[k])
            # One attempt per edit, even when the desired command isn't available.
            current = script[len(applied[k]) : len(applied[k]) + 1]
            pick, decision, status = choose(
                b.turn, step, role, req, legal, int(logits.argmax()), current
            )
            if status:
                attempted[k] = (seat, status)
            decisions[role] = decision
            picks.append(pick)
        flags = np.frombuffer(batch.step(picks), np.uint8)
        for (k, seat), pick, flag in zip(pending, picks, flags, strict=True):
            if flag & 1:
                refused.setdefault((k, seat), set()).add(pick)
                if attempted.get(k) == (seat, "applied"):
                    attempted[k] = (seat, "refused")
            else:
                refused.pop((k, seat), None)
        for k, (b, start, decisions) in frames.items():
            if k in attempted:
                applied[k][len(traces[k])] = attempted[k][1]
            events = batch.battle(k).log("spectator", start)
            traces[k].append((b.turn, decisions, events))
    assert all(np.frombuffer(batch.dones(), np.uint8))
    outcomes = "".join(
        "D"
        if batch.winner(i) is None
        else ("W" if batch.winner(i) == "p" + str(i % 2 + 1) else "L")
        for i in range(len(pairs))
    )
    return outcomes, traces, applied


def divergence(reference, candidate):
    """Compare decision requests before comparing their public consequences."""
    for step, (x, y) in enumerate(zip_longest(reference, candidate)):
        if x is None or y is None or x[0] != y[0] or x[1].keys() != y[1].keys():
            return "flow", step
        turn, source, ev1 = x
        _, dest, ev2 = y
        changes = [s for s in source if source[s] != dest[s]]
        if len(changes) > 1:
            return "simultaneous", step
        if changes:
            role = changes[0]
            actor, phase, before = dest[role]
            if source[role][:2] != (actor, phase):
                return "actor_or_phase", step
            return "decision", Edit(
                step, turn, role, actor, phase, before, source[role][2]
            )
        for a, b in zip_longest(ev1, ev2):
            if a != b:
                return "event", (step, turn, a, b)
    return "same", None


def diagnose(reference, candidate, opponent, train, test, depth):
    assert set(train).isdisjoint(test)
    script = []
    results = {}
    for split, seeds in [("discover", train), ("verify", test)]:
        baseline, targets, _ = replay(reference, opponent, seeds)
        levels = []
        for stage in range(depth + 1 if split == "discover" else len(script) + 1):
            scores, traces, status = replay(candidate, opponent, seeds, script[:stage])
            first = [divergence(a, b) for a, b in zip(targets, traces, strict=True)]
            counts = Counter(info for kind, info in first if kind == "decision")
            levels.append({"scores": scores, "statuses": status, "first": first})
            print(
                split,
                stage,
                g.score(baseline),
                g.score(scores),
                Counter(k for k, _ in first),
                counts.most_common(2),
                flush=True,
            )
            if split == "discover" and stage < depth:
                proposed = [c for c in counts if not script or c.step > script[-1].step]
                if not proposed:
                    break
                script.append(max(proposed, key=counts.get))
        results[split] = {"seeds": list(seeds), "reference": baseline, "levels": levels}
    return {"script": script, **results}


def transfer(reference, candidate, opponent, script, seeds):
    """Replay a frozen edit once on its first matching action, irrespective of turn."""
    baseline, targets, _ = replay(reference, opponent, seeds)
    results = {"seeds": list(seeds), "reference": baseline}
    for k, rules in [
        ("base", ()),
        ("timed", script),
        ("first_match", [e._replace(step=-1, turn=-1) for e in script]),
    ]:
        scores, traces, status = replay(candidate, opponent, seeds, rules)
        first = [divergence(a, b) for a, b in zip(targets, traces, strict=True)]
        print(
            "transfer",
            k,
            g.score(baseline),
            g.score(scores),
            Counter(s for r in status for s in r.values()),
            Counter(k for k, _ in first),
            flush=True,
        )
        results[k] = {"scores": scores, "statuses": status, "first": first}
    return results


def main():
    g.init()
    teams = rosters()
    items = cases()
    pairs = {
        "bench": (teams["tox"], teams["gar"]),
        "item": (items["E"], items["E_empty"]),
    }
    train = range(86000, 86008)
    test = range(86100, 86132)
    report = {}
    opponent = (g.FOE, "625")
    for name, (ref, cand) in pairs.items():
        print(name)
        report[name] = diagnose(ref, cand, opponent, train, test, depth=2)
    report["transfer"] = transfer(
        *pairs["item"], opponent, report["item"]["script"], range(86200, 86232)
    )
    OUT.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
