"""Audit trainable tensor dimensions against the four entity catalogs."""
import argparse
from pathlib import Path

import ninjask

from pokezero.catalog import load_format_json
from pokezero.model import load_checkpoint
from pokezero.teambuilder import TeamCatalogIndex, NeuralTeamDrafter


def audit(model, sizes):
    hits = [(name, tuple(p.shape)) for name,p in model.named_parameters()
            if p.requires_grad and sizes.intersection(p.shape)]
    if hits:
        raise ValueError(f"{type(model).__name__}: {hits}")
    print(type(model).__name__, "PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","embeddings","format"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    player,_ = load_checkpoint(args.checkpoint, npz_path=args.embeddings)
    idx = TeamCatalogIndex(load_format_json(args.format), dex=ninjask.Dex.load(str(args.format)),
                           npz_path=args.embeddings)
    sizes = {e.num_entities for e in (player.species_enc,player.move_enc,player.item_enc,player.ability_enc)}
    sizes.add(len(idx.legal_species))
    for module in (player, NeuralTeamDrafter(idx)):
        audit(module,sizes)
