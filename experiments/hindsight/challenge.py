"""Challenge a retrospective plan with simultaneous replies and unseen legal abilities."""

import hashlib
import json
from itertools import product

import numpy as np
import torch

import ninjask
from experiments.condition_search.discover import Lab, player, read, sid
from pokezero.model import encode_tracker_battle_obs
from pokezero.search_leaves import _run_leaf_batch_settle_and_eval

from .ablate import ROOT
from .mine import update
from .play import options
from .replay import replay


def view_key(n, pilot):
    """Only what the player has seen, before either command goes in."""
    side = f"p{1 + n.seat}"
    h = hashlib.sha256(json.dumps([n.b.log(side, 0), n.b.request(side), n.labels]).encode())
    for arr in encode_tracker_battle_obs(n.obs[0], n.b, False, n.labels[0][2], pilot.v):
        h.update(arr.tobytes())
    return h.hexdigest()


def variants(lab, g, c):
    """One edit to the opponent active at B. The unedited world is always first."""
    foe = g["foe"]
    if not g["steps"][c["step"]][1]:
        yield "original", g
        return
    actor = g["steps"][c["step"]][1][1]
    pos = next(i for i, m in enumerate(foe.split("]")) if m.split("|")[0] == actor)
    mon = foe.split("]")[pos]
    for a in dict.fromkeys([mon.split("|")[3]] + lab.skills[sid(mon)]):
        t = update(foe, {"kind": "ability", "at": pos, "to": a})
        if not lab.dex.team_problems(t):
            yield a, {**g, "foe": t}


@torch.inference_mode()
def payoff(pilot, node, seeds):
    """Force a single simultaneous pair, then greedy self-play to terminal."""
    own, opp = (f"p{1 + node.seat}", f"p{2 - node.seat}")
    pairs = list(product(node.b.legal_choices(own), node.b.legal_choices(opp)))
    if not pairs:
        raise ValueError("Expected a simultaneous decision")
    specs = [(0, 0, 0, node.seat, a, b, s, 120) for a, b in pairs for s in seeds]
    scores = []
    for start in range(0, len(specs), 256):
        leaves = ninjask.LeafBatch.fork_and_step(
            [node.b], [node.obs[0]], [node.obs[1]], specs[start : start + 256]
        )
        status, terminal, _, _ = _run_leaf_batch_settle_and_eval(
            leaves, pilot.v, pilot.net, pilot.tables, torch.device("cpu")
        )
        if not np.all(status == 1):
            raise RuntimeError("Missing terminal outcomes")
        scores.extend(((terminal + 1) / 2).tolist())
    return np.array(scores).reshape(len(node.labels), -1, len(seeds))


def grid(lab, pilot, g, c, index, seeds):
    rows = []
    for a, changed in variants(lab, g, c):
        n = replay(lab.dex, changed, target=index)
        if n is None:
            continue
        table = payoff(pilot, n, seeds)
        rows.append(
            {
                "ability": a,
                "view": view_key(n, pilot),
                "actions": [x[3] for x in n.labels],
                "replies": [x[3] for x in options(n.b, f"p{2 - n.seat}")],
                "scores": table.tolist(),
            }
        )
        print(index, a, table.mean(-1).round(2), flush=True)
    return rows


def experiments():
    games = read(ROOT / "games.json")
    original = {
        r["case"]["game"]: r["case"]
        for r in read(ROOT / "confirm.json")
        if r["case"]["group"] == "primary"
    }
    for r in read(ROOT / "ablate.json"):
        if "branch" in r and r["game"] in original:
            c = original[r["game"]]
            game = games[c["game"]]
            first = next((e["at"] for e in c["high"]["edits"] if e["kind"] == "action"), None)
            index = r["branch"]["step"]
            if (
                first is not None
                and first < index < len(game["steps"])
                and game["steps"][index][0] == r["branch"]["left"]
                and game["steps"][index][1]
                and game["steps"][first][1]
            ):
                yield game, c, r["branch"]


def counterexamples(train, check, base, alt, reply):
    """Freeze the most adverse one-change reply and ability on screen seeds only."""
    if not train or len(train) != len(check):
        raise ValueError("Missing world")
    candidates = []
    for i, (x, y) in enumerate(zip(train, check, strict=True)):
        if any(x[k] != y[k] for k in ("ability", "view", "actions", "replies")):
            raise ValueError("Different confirmation matrix")
        a, b = (x["actions"].index(cmd) for cmd in (base, alt))
        for j, r in enumerate(x["replies"]):
            if i and r != reply:
                continue
            kind = "ability" if i else ("observed" if r == reply else "reply")
            scores = [[sum(matrix["scores"][act][j]) for act in (a, b)] for matrix in (x, y)]
            candidates.append(
                {
                    "change": kind,
                    "ability": x["ability"],
                    "reply": r,
                    "same_view": x["view"] == train[0]["view"],
                    "screen": scores[0],
                    "check": scores[1],
                }
            )
    return [
        min(
            (r for r in candidates if r["change"] == kind),
            key=lambda r: r["screen"][1] - r["screen"][0],
        )
        for kind in sorted({r["change"] for r in candidates})
    ]


def analyze(g, c, branch, screen, check):
    a = next(e for e in c["high"]["edits"] if e["kind"] == "action")
    rows = []
    for index, action, discovery, holdout in zip(
        (a["at"], branch["step"]), (a["to"], branch["right"]), screen, check, strict=True
    ):
        own, enemy = g["steps"][index]
        if action[:3] != own[:3] or not enemy:
            raise ValueError("Different decision")
        rows.append(
            {
                "index": index,
                "original": own,
                "proposal": action,
                "challenges": counterexamples(discovery, holdout, own[3], action[3], enemy[3]),
                "screen": discovery,
                "check": holdout,
            }
        )
    return {"game": c["game"], "targets": rows}


if __name__ == "__main__":
    lab, pilot = Lab(), player()
    output = []
    for g, c, branch in experiments():
        first = next(e["at"] for e in c["high"]["edits"] if e["kind"] == "action")
        matrices = [
            [grid(lab, pilot, g, c, i, seeds) for i in (first, branch["step"])]
            for seeds in (range(852000, 852016), range(853000, 853032))
        ]
        output.append(analyze(g, c, branch, *matrices))
    (ROOT / "challenge.json").write_text(json.dumps(output, allow_nan=False), encoding="utf-8")
