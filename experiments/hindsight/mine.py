"""Select decision points from both wins and losses. Replay legal upstream changes."""

from experiments.condition_search.discover import sid
from pokezero.cycle_candidates import _legal, _sets

from .replay import atoms, evaluate, replay


def edits(lab, game, nodes, target):
    # Past action, including earlier replacement decisions.
    for n in nodes:
        if n.step >= target:
            break
        for entry in n.labels:
            if entry != game["steps"][n.step][0]:
                yield {"kind": "action", "at": n.step, "to": entry}
    # Reselect the lead from the same trio. Only keep canonical legal orders.
    order = game["steps"][0][0][3].split()[1]
    for lead in order[1:]:
        yield {
            "kind": "preview",
            "at": 0,
            "to": [0, "", False, "team " + lead + "".join(sorted(order.replace(lead, "")))],
        }
    mons = game["team"].split("]")
    for idx in map(int, order):
        m = mons[idx - 1]
        if m.split("|")[2]:
            yield {"kind": "item", "at": idx - 1, "to": ""}
        for a in lab.skills[sid(m)]:
            if a != m.split("|")[3]:
                yield {"kind": "ability", "at": idx - 1, "to": a}


def update(team, edit):
    """A roster edit is always applied before preview and the tracker is rebuilt."""
    if edit["kind"] in ("original", "preview", "action"):
        return team
    mons = team.split("]")
    pos = edit["at"]
    if edit["kind"] == "member":
        mons[pos] = edit["to"]
        return "]".join(mons)
    z = mons[pos].split("|")
    if edit["kind"] == "move":
        moves = z[4].split(",")
        moves[edit["slot"]] = edit["to"]
        z[4] = ",".join(moves)
    else:
        z[{"item": 2, "ability": 3}[edit["kind"]]] = edit["to"]
    mons[pos] = "|".join(z)
    return "]".join(mons)


def variant(lab, game, target, change):
    team = game["team"]
    for edit in change:
        team = update(team, edit)
    if team != game["team"] and not _legal(lab.helper, team, _sets(team)):
        return None
    cmd = next(((e["at"], e["to"]) for e in change if e["kind"] in ("action", "preview")), None)
    return replay(lab.dex, game, team, cmd, target)


def score_edits(lab, pilot, game, target, variations, seeds, stats):
    pending = []
    for change in variations:
        stats["attempted"] += 1
        n = variant(lab, game, target, change)
        if n is None:
            stats["diverged"] += 1
            continue
        pending.append((change, n))
    scored = []
    for i in range(0, len(pending), 64):
        batch = pending[i : i + 64]
        values = evaluate(pilot, [n for _, n in batch], seeds)
        for (ed, n), q in zip(batch, values, strict=True):
            scored.append({"edits": ed, "q": q, "state": atoms(n.b, n.seat)})
    return scored


def difference(low, high):
    return {
        k: (low.get(k), high.get(k))
        for k in sorted(low.keys() | high.keys())
        if low.get(k) != high.get(k)
    }


def contrast(low, high, actions=None):
    """Pick opposite winners on a common support, then freeze both action identities."""
    x, y = low["q"], high["q"]
    common = [k for k in x if k in y]
    if len(common) < 2:
        return None
    a, b = actions or (max(common, key=x.get), max(common, key=y.get))
    if a not in common or b not in common:
        return None
    # Discovery needs a reversal. Transfer tests the SAME two actions, even
    # if changing a moveslot also shifted the baseline policy's preference.
    if actions is None and x[a] <= x[b]:
        return None
    gain = y[b] - max(x[a], x[b], y[a])
    interaction = (y[b] - y[a]) - (x[b] - x[a])
    if gain <= 0 or interaction <= 0:
        return None
    delta = difference(low["state"], high["state"])
    if not delta:
        return None
    return {
        "low": low,
        "high": high,
        "actions": [a, b],
        "gain": gain,
        "interaction": interaction,
        "delta": delta,
    }


def research(lab, pilot, game, seeds, stats):
    nodes = replay(lab.dex, game)
    if not nodes:
        return []
    targets = [n for n in nodes if not n.labels[0][2]]
    values = evaluate(pilot, targets, seeds)
    stats["positions"] += len(targets)
    shortlist = []
    for n, q in zip(targets, values, strict=True):
        chosen = game["steps"][n.step][0][3]
        stats["input_options"] += len(n.labels)
        stats["scored_options"] += len(q)
        if len(q) < 2 or chosen not in q:
            continue
        best, next_best = sorted(q.values(), reverse=True)[:2]
        priority = max(best - next_best, best - q[chosen])
        shortlist.append((priority, n, q))
    if not shortlist:
        return []
    _, n, q = max(shortlist, key=lambda row: row[0])
    base = {"edits": [], "q": q, "state": atoms(n.b, n.seat)}
    alts = score_edits(
        lab, pilot, game, n.step, ([e] for e in edits(lab, game, nodes, n.step)), seeds, stats
    )
    return [
        dict(step=n.step, **pair)
        for alt in alts
        for l, h in [(base, alt), (alt, base)]
        if (pair := contrast(l, h))
    ]
