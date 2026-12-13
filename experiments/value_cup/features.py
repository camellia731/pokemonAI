"""Symmetric full-information features for two selected singles per side."""

from json import loads

import numpy as np

# fmt: off
TYPES = [
    "Bug", "Dark", "Dragon", "Electric", "Fairy", "Fighting", "Fire", "Flying",
    "Ghost", "Grass", "Ground", "Ice", "Normal", "Poison", "Psychic", "Rock",
    "Steel", "Stellar", "Water",
]
STATS = ["atk", "def", "spa", "spd", "spe"]
BOOSTS = STATS + ["accuracy", "evasion"]
STATUS = ["brn", "par", "psn", "tox", "slp", "frz"]
WEATHER = ["raindance", "sunnyday", "sandstorm", "snowscape", "hail"]
TERRAIN = ["electricterrain", "grassyterrain", "mistyterrain", "psychicterrain"]
ROOMS = ["trickroom", "magicroom", "wonderroom", "gravity"]
SIDE = [
    "reflect", "lightscreen", "auroraveil", "tailwind",
    "spikes", "toxicspikes", "stealthrock", "stickyweb",
]
VOLATILES = [
    "confusion", "substitute", "taunt", "encore", "leechseed",
    "twoturnmove", "choicelock", "mustrecharge", "yawn",
]
# fmt: on


def _mon(m):
    return [
        m["hp"] > 0,
        m["hp"] / m["maxhp"],
        m["maxhp"] / 250,
        bool(m["item"]),
        *(m["storedStats"][k] / 250 for k in STATS),
        *(t in m["types"] for t in TYPES),
        *(m["status"] == s for s in STATUS),
    ]


def _moves(b, side, active):
    # A forced continuation may be "move 1" even if the move was learnt in slot 3.
    commands = b.legal_choices(side)
    if len(commands) == 1 and commands[0].startswith("move "):
        options = loads(b.request(side))["active"][0]["moves"]
        return [
            m["id"] for m in options if not m.get("disabled") and m["id"] != "recharge"
        ]
    return [
        m["id"] for i, m in enumerate(active["moves"], 1) if f"move {i}" in commands
    ]


def _damage(b, actor, target, moves):
    # The engine's expected damage is conditional on hitting. KO includes accuracy.
    # Compare order to an ordinary priority-zero attack, including reversed speed.
    dmg = ko = ko2 = fast_dmg = fast_ko = 0.0
    for move in moves:
        c = loads(b.damage(actor, move, target))
        if not c["damaging"]:
            continue
        first = b.order(actor, move, target, "priority:0")[0]
        hit = c["accuracy"] * min(1.0, c["expected"] / c["targetHp"])
        dmg, ko, ko2 = max(dmg, hit), max(ko, c["ko"]), max(ko2, c["ko2"])
        fast_dmg = max(fast_dmg, hit * first)
        fast_ko = max(fast_ko, c["ko"] * first)
    return [len(moves) / 4, dmg, ko, ko2, fast_dmg, fast_ko]


def _rows(b):
    state = loads(b.projection())
    sides, field = state["sides"], state["field"]
    speeds = loads(b.speeds())
    shared = [
        *(field["weather"] == k for k in WEATHER),
        *(field["terrain"] == k for k in TERRAIN),
        *(k in field["pseudoWeather"] for k in ROOMS),
        field["weatherState"].get("duration", 0) / 8,
        field["terrainState"].get("duration", 0) / 8,
    ]
    # On faint/replacement requests one active slot can be empty.
    ready = state["requestState"] == "move" and all(
        s["pokemon"][0]["hp"] for s in sides
    )
    for side, target in zip(sides, reversed(sides), strict=True):
        active, bench = side["pokemon"]
        actor = side["id"] + "a"
        moves = _moves(b, side["id"], active) if ready else ()
        yield [
            *_mon(active),
            *_mon(bench),
            *(active["boosts"][k] / 6 for k in BOOSTS),
            *(k in active["volatiles"] for k in VOLATILES),
            *(k in side["sideConditions"] for k in SIDE),
            *shared,
            bool(side["forceSwitch"]),
            speeds.get(actor, 0) / 400,
            *_damage(b, actor, target["id"] + "a", moves),
        ]


DIM = (
    2 * (4 + len(STATS) + len(TYPES) + len(STATUS))
    + len(BOOSTS)
    + len(VOLATILES)
    + len(SIDE)
    + len(WEATHER)
    + len(TERRAIN)
    + len(ROOMS)
    + 2
    + 2
    + 6
)


def features(battles):
    """Return (batch, 2, DIM) float32 features in p1, p2 order after preview."""
    rows = [row for battle in battles for row in _rows(battle)]
    return np.asarray(rows, dtype=np.float32).reshape(-1, 2, DIM)
