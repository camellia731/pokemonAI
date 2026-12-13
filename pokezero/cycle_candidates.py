"""Shared identity and legality checks for packed teams in the active league."""

import numpy as np

from pokezero.teams import parse_packed_team


def _probabilities(array):
    a = np.asarray(array)
    if a.dtype.kind not in "iuf" or not ((0 <= a) & (a <= 1)).all():
        raise ValueError("Expected finite probabilities in [0, 1]")
    return a.astype(float, copy=False)


def _index(value, limit):
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and 0 <= value < limit
    )


def _sets(team):
    """Set identities in team order, ignoring move order within each set."""
    return [
        (
            m.species,
            m.item,
            m.ability,
            tuple(sorted(m.moves)),
            m.nature,
            tuple(m.points),
        )
        for m in parse_packed_team(team)
    ]


def _legal(helper, team, sets):
    species = {helper.base_species_key(m[0]) for m in sets}
    items = [helper.resolve_item(m[1]) for m in sets if m[1]]
    return (
        len(species) == 6
        and len(set(items)) == len(items)
        and not helper.dex.team_problems(team)
    )


def _check_roster(roster):
    """Catch malformed inputs and reordered clones without loading a battle engine."""
    if not isinstance(roster, list) or not roster:
        raise ValueError("Expected a nonempty packed roster")
    seen = set()
    for team in roster:
        if not isinstance(team, str) or team.count("]") != 5:
            raise ValueError("Expected packed six-member teams")
        sets = _sets(team)
        if len(sets) != 6 or any(
            not species or not 1 <= len(moves) <= 4
            for species, _, _, moves, _, _ in sets
        ):
            raise ValueError("Invalid packed team")
        key = tuple(sorted(sets))
        if key in seen:
            raise ValueError("Duplicate team in roster")
        seen.add(key)
