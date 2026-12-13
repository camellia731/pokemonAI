"""Precompute Dex-aligned entity stat vectors and E5 text embeddings for Poke-Zero."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pokezero.catalog import (
    ABILITY_STAT_DIM,
    ITEM_STAT_DIM,
    MOVE_STAT_DIM,
    SPECIAL_COUNTS,
    SPECIES_STAT_DIM,
    build_catalog,
    load_format_json,
    load_text_json,
    verify_against_dex,
)

_PROBE_IDS: dict[str, tuple[str, ...]] = {
    "species": ("garchomp", "charizard", "dragapult", "rotomwash", "kingambit"),
    "move": ("earthquake", "uturn", "stealthrock", "protect", "swordsdance"),
    "ability": ("intimidate", "levitate", "roughskin", "prankster"),
    "item": ("focussash", "choicescarf", "leftovers", "lifeorb"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute Dex-aligned entity stat arrays and SentenceTransformer embeddings for Poke-Zero."
    )
    parser.add_argument(
        "--format-json",
        required=True,
        help="Path to format JSON exported by Ninjask/refsim/export_format.js",
    )
    parser.add_argument(
        "--text-json",
        default="",
        help="Optional Showdown English description JSON from pokezero/export_showdown_text.js",
    )
    parser.add_argument(
        "--output",
        default="pokezero-embeddings.npz",
        help="Output compressed .npz path",
    )
    parser.add_argument(
        "--model",
        default="intfloat/multilingual-e5-large",
        help="HuggingFace SentenceTransformer model name",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Encoding batch size")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, or cpu")
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Skip SentenceTransformer loading and write zero dummy text embeddings",
    )
    parser.add_argument(
        "--dummy-dim",
        type=int,
        default=16,
        help="Embedding dimension when --stats-only is set",
    )
    parser.add_argument(
        "--verify-ninjask",
        action="store_true",
        help="Verify exact ID and vocab alignment against ninjask.Dex",
    )
    return parser.parse_args()


def print_semantic_sanity_check(
    catalog: dict[str, Any],
    embeddings_by_table: dict[str, np.ndarray],
) -> None:
    """Print top-3 cosine nearest neighbors for representative entities in each table."""
    print("\n=== Semantic Nearest-Neighbor Sanity Check ===")
    for table in ("species", "move", "ability", "item"):
        ids: list[str] = catalog[f"{table}_ids"]
        names: list[str] = catalog[f"{table}_names"]
        special_count = SPECIAL_COUNTS[table]
        emb_f32 = embeddings_by_table[table].astype(np.float32)

        n_real = len(ids) - special_count
        if n_real < 2:
            print(f"\n--- {table} (skipped: {n_real} non-special entries) ---")
            continue

        id_to_idx = {eid: idx for idx, eid in enumerate(ids) if idx >= special_count}
        selected = [id_to_idx[pid] for pid in _PROBE_IDS[table] if pid in id_to_idx]
        for fallback_idx in range(special_count, len(ids)):
            if len(selected) >= 4:
                break
            if fallback_idx not in selected:
                selected.append(fallback_idx)

        print(f"\n--- {table} ({n_real} entries) ---")
        for idx in selected:
            scores = emb_f32 @ emb_f32[idx]
            scores[:special_count] = -np.inf
            scores[idx] = -np.inf
            order = np.argsort(scores)[::-1]
            neighbors = [int(n) for n in order[:3] if np.isfinite(scores[n])]
            print(f"\n[{ids[idx]}] {names[idx]}")
            for rank, n_idx in enumerate(neighbors, start=1):
                print(
                    f"  {rank}. sim={float(scores[n_idx]):.3f} [{ids[n_idx]}] {names[n_idx]}"
                )


def _encode_table(
    texts: list[str],
    special_count: int,
    model: Any,
    text_dim: int,
    batch_size: int,
    use_e5_prefix: bool,
) -> np.ndarray:
    out = np.zeros((len(texts), text_dim), dtype=np.float32)
    real_texts = texts[special_count:]
    if not real_texts:
        return out
    if use_e5_prefix:
        real_texts = [f"passage: {t}" for t in real_texts]
    encoded = model.encode(
        real_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    encoded_f32 = np.asarray(encoded, dtype=np.float32)
    if encoded_f32.shape != (len(real_texts), text_dim):
        raise ValueError(
            f"Encoded shape {encoded_f32.shape} != expected {(len(real_texts), text_dim)}"
        )
    out[special_count:] = encoded_f32
    return out


def main() -> None:
    args = parse_args()
    format_json_path = Path(args.format_json)
    format_data = load_format_json(format_json_path)
    text_data = load_text_json(args.text_json) if args.text_json else None
    catalog = build_catalog(format_data, text_data=text_data)
    cov = catalog["text_coverage"]
    print(
        f"Effect text coverage: moves {cov['move'][0]}/{cov['move'][1]}, "
        f"abilities {cov['ability'][0]}/{cov['ability'][1]}, "
        f"items {cov['item'][0]}/{cov['item'][1]}"
    )

    if args.verify_ninjask:
        import ninjask

        dex = ninjask.Dex.load(str(format_json_path))
        verify_against_dex(catalog, dex)
        print("Verified catalog IDs and vocab sizes match ninjask.Dex.")

    embeddings_by_table: dict[str, np.ndarray] = {}
    if args.stats_only:
        text_dim = int(args.dummy_dim)
        if text_dim <= 0:
            raise ValueError("--dummy-dim must be positive")
        for table in ("species", "move", "ability", "item"):
            n_rows = len(catalog[f"{table}_ids"])
            embeddings_by_table[table] = np.zeros((n_rows, text_dim), dtype=np.float32)
    else:
        import torch
        from sentence_transformers import SentenceTransformer

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        use_e5_prefix = "e5" in args.model.lower()
        print(f"Loading text embedding model '{args.model}' on device={device}...")
        model = SentenceTransformer(args.model, device=device)
        get_dim = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension"
        )
        dim_opt = get_dim()
        text_dim = int(dim_opt) if dim_opt is not None else 0

        for table in ("species", "move", "ability", "item"):
            special_count = SPECIAL_COUNTS[table]
            texts = catalog[f"{table}_texts"]
            real_count = len(texts) - special_count
            print(f"Encoding {table}: {real_count} entries (+{special_count} special zero rows)...")
            if text_dim == 0 and real_count > 0:
                probe_text = f"passage: {texts[special_count]}" if use_e5_prefix else texts[special_count]
                probe = model.encode([probe_text], normalize_embeddings=True, convert_to_numpy=True)
                text_dim = int(np.asarray(probe).shape[1])
            embeddings_by_table[table] = _encode_table(
                texts=texts,
                special_count=special_count,
                model=model,
                text_dim=text_dim,
                batch_size=args.batch_size,
                use_e5_prefix=use_e5_prefix,
            )

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        str(out_path),
        format_id=np.array([catalog["format_id"]]),
        model_name=np.array([args.model]),
        stats_only=np.array([bool(args.stats_only)], dtype=np.bool_),
        has_text_enrichment=np.array([text_data is not None], dtype=np.bool_),
        species_ids=np.asarray(catalog["species_ids"], dtype=str),
        species_stats=catalog["species_stats"].astype(np.float32),
        species_embeddings=embeddings_by_table["species"].astype(np.float16),
        move_ids=np.asarray(catalog["move_ids"], dtype=str),
        move_stats=catalog["move_stats"].astype(np.float32),
        move_embeddings=embeddings_by_table["move"].astype(np.float16),
        ability_ids=np.asarray(catalog["ability_ids"], dtype=str),
        ability_stats=catalog["ability_stats"].astype(np.float32),
        ability_embeddings=embeddings_by_table["ability"].astype(np.float16),
        item_ids=np.asarray(catalog["item_ids"], dtype=str),
        item_stats=catalog["item_stats"].astype(np.float32),
        item_embeddings=embeddings_by_table["item"].astype(np.float16),
        text_dim=np.array([text_dim], dtype=np.int32),
        species_stat_dim=np.array([SPECIES_STAT_DIM], dtype=np.int32),
        move_stat_dim=np.array([MOVE_STAT_DIM], dtype=np.int32),
        ability_stat_dim=np.array([ABILITY_STAT_DIM], dtype=np.int32),
        item_stat_dim=np.array([ITEM_STAT_DIM], dtype=np.int32),
    )

    size_kb = os.path.getsize(out_path) / 1024.0
    print(
        f"\nSaved embeddings to {out_path} ({size_kb:.1f} KB): "
        f"format={catalog['format_id']!r}, text_dim={text_dim}, "
        f"species={len(catalog['species_ids'])}, moves={len(catalog['move_ids'])}, "
        f"abilities={len(catalog['ability_ids'])}, items={len(catalog['item_ids'])}, "
        f"stats_only={args.stats_only}"
    )

    if not args.stats_only:
        print_semantic_sanity_check(catalog, embeddings_by_table)


if __name__ == "__main__":
    main()
