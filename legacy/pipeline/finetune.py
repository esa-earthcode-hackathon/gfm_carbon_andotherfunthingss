"""Fine-tune TerraMind on the LiDAR canopy height model.

OWNER: fine-tuning team member.

CONTRACT
--------
get_finetuned_checkpoint(cfg, chm) -> str | None
    Returns the path of a fine-tuned encoder checkpoint, or None if unavailable
    (the fine-tuned arm is then skipped).

Recommended setup (CPU hub): terramind_v1_tiny/small, S2 chips matched to the
LiDAR acquisition date (same season), pixel-wise regression head (UPerNet/UNet),
masked MSE/Huber loss on CHM pixels, encoder mostly frozen, spatial block split.
"""
from __future__ import annotations

from .config import is_mock

import os


def get_finetuned_checkpoint(cfg: dict, chm) -> str | None:
    if is_mock(cfg, "finetune"):
        return "mock-checkpoint"

    ckpt = cfg["paths"].get("finetuned_checkpoint")
    if ckpt and os.path.exists(ckpt):
        return ckpt
    if chm is None:
        print("[finetune] no CHM available -> fine-tuned arm skipped")
        return None
    # TODO(fine-tuning owner): call the training routine here, e.g. a TerraTorch
    # `terratorch fit -c finetune_chm.yaml` run, and return the saved checkpoint path.
    print("[finetune] no checkpoint configured yet -> fine-tuned arm skipped")
    return None
