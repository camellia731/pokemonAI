"""Native singles rules and team validation for the 2, 3 and 6 member cups."""

from collections import defaultdict
from pathlib import Path

from pokezero.cycle_runner import freeze, read
from pokezero.mini_cup import rentals
from pokezero.teams import parse_packed_team, to_id


def duo_files(files: dict, out: Path, size=2) -> dict:
    """Use native two or three member singles, or the original 6-pick-3 format."""
    data = read(files["format_json"])
    fmt = data["format"]
    if fmt["gameType"] != "singles":
        raise ValueError("Expected singles rules")
    if size == 6:
        if fmt["pickedTeamSize"] != 3 or fmt["maxTeamSize"] != 6:
            raise ValueError("Expected the original 6-pick-3 format")
        return files
    if size not in (2, 3):
        raise ValueError("Invalid singles team size")
    fmt.update(minTeamSize=size, maxTeamSize=size, pickedTeamSize=size)
    fmt["valueRules"].update(minteamsize=str(size), maxteamsize=str(size), pickedteamsize=str(size))
    path = out / "duo_format.json"
    freeze(path, data)
    return {**files, "format_json": path}


def validate_set(helper, raw: str):
    """Ninjask checks engine support but does not check learnsets or stat limits."""
    if not isinstance(raw, str) or not raw.strip() or "]" in raw:
        raise ValueError("Invalid packed set")
    (mon,) = parse_packed_team(raw)
    species = helper.resolve_species(mon.species)
    info = helper.species_by_id.get(species)
    if not info or info.get("battleOnly"):
        raise ValueError("Invalid starting species")
    if helper.resolve_ability(mon.ability) not in {
        helper.resolve_ability(a) for a in info["abilities"].values()
    }:
        raise ValueError("Illegal ability")
    moves = {helper.resolve_move(m) for m in mon.moves}
    if not 1 <= len(moves) == len(mon.moves) <= 4 or not moves.issubset(helper.learnsets[species]):
        raise ValueError("Illegal moves")
    if (
        to_id(mon.nature) not in helper.natures
        or sum(mon.points) > 66
        or not all(0 <= p <= 32 for p in mon.points)
    ):
        raise ValueError("Invalid Champions stat allocation")
    return mon


def validate_pair(dex, helper, first: str, second: str) -> str:
    return validate_team(dex, helper, [first, second], 2)


def validate_team(dex, helper, sets, size):
    """Join packed sets after enforcing species, item and engine legality."""
    if len(sets) != size:
        raise ValueError("Incorrect team size")
    mons = [validate_set(helper, s) for s in sets]
    if len({helper.base_species_key(m.species) for m in mons}) != size:
        raise ValueError("Duplicate base species")
    items = [helper.resolve_item(m.item) for m in mons if m.item]
    if len(set(items)) != len(items):
        raise ValueError("Duplicate item")
    team = "]".join(sets)
    problems = dex.team_problems(team)
    if problems:
        raise ValueError(f"Illegal team: {problems}")
    return team


def legal_pool(helper):
    pool = defaultdict(list)
    excluded = []
    for base, sets in rentals(helper).items():
        for raw in sets:
            try:
                validate_set(helper, raw)
            except ValueError as e:
                excluded.append([raw, str(e)])
            else:
                pool[base].append(raw)
    return pool, excluded
