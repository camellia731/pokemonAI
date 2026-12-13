"""Native 4-pick-2 singles with random legal sets and no rental teams."""

import json
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import ninjask
from pokezero.duo_battle import validate_team
from pokezero.teams import FormatHelper, to_id

# fmt: off
POOL = (
    "garchomp", "golisopod", "basculegion", "archaludon", "goodrahisui",
    "pelipper", "politoed", "pincurchin", "raichualola", "indeedee",
    "rillaboom", "sneasler", "mimikyu", "corviknight", "primarina",
    "ninetalesalola", "torkoal", "venusaur", "tyranitar", "excadrill",
    "dondozo", "rotomwash", "toxapex", "kingambit",
)
# fmt: on
HOLDOUT = ("dragonite", "dragapult", "gholdengo", "metagross", "hatterene", "hydreigon")


def _spread(rng):
    """Partition all 66 points into 6 positive allocations within the 32 cap."""
    while True:
        edges = [0, *sorted(rng.sample(range(1, 66), 5)), 66]
        points = [b - a for a, b in pairwise(edges)]
        if max(points) <= 32:
            return ",".join(map(str, points))


class Lab:
    def __init__(self):
        self.data = json.loads(
            Path("artifacts/gen9championsbssregmd.json").read_bytes()
        )
        fmt = self.data["format"]
        fmt.update(minTeamSize=4, maxTeamSize=4, pickedTeamSize=2)
        fmt["valueRules"].update(minteamsize="4", maxteamsize="4", pickedteamsize="2")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "format.json"
            path.write_text(json.dumps(self.data), encoding="utf-8")
            self.dex = ninjask.Dex.load(str(path))
        h = self.helper = FormatHelper(self.data, self.dex)
        self.items = sorted(
            k
            for k, v in h.items_by_id.items()
            if k in h.supported_items and not v.get("megaStone")
        )
        self.natures = sorted(h.natures)

    def moves(self, sid):
        return sorted(
            self.helper.supported_moves.intersection(self.helper.learnsets[sid])
        )

    def abilities(self, sid):
        possible = self.helper.species_by_id[sid]["abilities"].values()
        return sorted(
            self.helper.supported_abilities.intersection(map(to_id, possible))
        )

    def team(self, rng, species=None):
        species = rng.sample(POOL, 4) if species is None else species
        members = []
        for sid, item in zip(species, rng.sample(self.items, 4), strict=True):
            ability = rng.choice(self.abilities(sid))
            moves = ",".join(rng.sample(self.moves(sid), 4))
            nature = rng.choice(self.natures)
            members.append(
                f"{sid}||{item}|{ability}|{moves}|{nature}|{_spread(rng)}||||50|"
            )
        return self.validate("]".join(members))

    def validate(self, team):
        sets = team.split("]")
        if any(s.count("|") < 5 for s in sets):
            raise ValueError("Malformed packed set")
        if any(s.split("|")[2] not in self.items + [""] for s in sets):
            raise ValueError("Unsupported item in 4-pick-2")
        return validate_team(self.dex, self.helper, sets, 4)

    @staticmethod
    def edit(team, slot, *, moves=None, item=None, ability=None, species=None):
        """Fast edits of generated sets. Validate the final team before play."""
        parts = team.split("]")
        fields = parts[slot].split("|")
        if species is not None:
            fields[0], fields[1] = species, ""
        if item is not None:
            fields[2] = item
        if ability is not None:
            fields[3] = ability
        if moves is not None:
            fields[4] = ",".join(moves)
        parts[slot] = "|".join(fields)
        return "]".join(parts)
