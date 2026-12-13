"""Poke-Zero catalog, entity embeddings, and Champions singles training helpers."""

from pokezero.catalog import (
    ABILITY_STAT_DIM,
    CANONICAL_TYPES_18,
    ITEM_STAT_DIM,
    MOVE_STAT_DIM,
    SPECIES_STAT_DIM,
    build_catalog,
    load_format_json,
    load_text_json,
    verify_against_dex,
)

__all__ = [
    "ABILITY_STAT_DIM",
    "CANONICAL_TYPES_18",
    "ITEM_STAT_DIM",
    "MOVE_STAT_DIM",
    "SPECIES_STAT_DIM",
    "build_catalog",
    "load_format_json",
    "load_text_json",
    "verify_against_dex",
]
