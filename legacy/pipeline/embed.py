"""TerraMind embeddings at the towers (frozen or fine-tuned encoder).

OWNER: pipeline (Kripan); encoder checkpoint from the fine-tuning owner.

CONTRACT
--------
embed_chips(inputs, cfg, checkpoint=None) -> float32 (n, dim)
    inputs     : dict modality -> array, e.g. {"S2L2A": (n,12,224,224) reflectance x 10000,
                 "S1GRD": (n,2,224,224) dB}; all modalities share the same chip grid
    checkpoint : None = frozen pretrained TerraMind; path = fine-tuned encoder weights
    returns    : one pooled vector per chip (dim = 192 tiny / 384 small / 768 base)

The plain TerraTorch backbone does NOT standardise inputs, so each modality is
standardised here with TerraMind's v1 pre-training statistics.
"""
from __future__ import annotations

import numpy as np

from .config import is_mock

STATS_KEY = {"S2L2A": "untok_sen2l2a@224", "S1GRD": "untok_sen1grd@224", "S1RTC": "untok_sen1rtc@224"}


def embed_chips(inputs: dict, cfg: dict, checkpoint: str | None = None) -> np.ndarray:
    if is_mock(cfg, "embed"):
        return _mock_embed(inputs, cfg, finetuned=checkpoint is not None)

    import torch
    from terratorch import BACKBONE_REGISTRY

    tm = cfg["terramind"]
    mods = list(inputs)
    model = BACKBONE_REGISTRY.build(tm["model"], pretrained=True, modalities=mods)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu")
        state = state.get("state_dict", state)
        # TODO(fine-tuning owner): adjust the key prefix to match your Lightning checkpoint
        state = {k.split("encoder.", 1)[-1]: v for k, v in state.items() if "encoder" in k}
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[embed] loaded {checkpoint} (missing={len(missing)}, unexpected={len(unexpected)})")
    model.eval()

    std = {m: standardize(inputs[m], m) for m in mods}
    n, bs, out = len(next(iter(std.values()))), tm["batch_size"], []
    with torch.no_grad():
        for i in range(0, n, bs):
            batch = {m: torch.from_numpy(std[m][i:i + bs]) for m in mods}
            tokens = model(batch)[-1]                    # last layer: (b, 196, dim)
            out.append(pool_tokens(tokens.numpy(), tm["pool"]))
    print(f"[embed] {n} chips, modalities {mods}, checkpoint={'yes' if checkpoint else 'no'}")
    return np.concatenate(out).astype("float32")


def standardize(x: np.ndarray, modality: str) -> np.ndarray:
    from terratorch.models.backbones.terramind.model.terramind_register import (
        v1_pretraining_mean, v1_pretraining_std)
    key = STATS_KEY[modality]
    mean = np.asarray(v1_pretraining_mean[key], dtype="float32")[None, :, None, None]
    std = np.asarray(v1_pretraining_std[key], dtype="float32")[None, :, None, None]
    return ((x - mean) / std).astype("float32")


def pool_tokens(tokens: np.ndarray, how: str) -> np.ndarray:
    """(b, 196, dim) -> (b, dim). The tower sits at the chip centre."""
    b, n, d = tokens.shape
    g = int(np.sqrt(n))
    grid = tokens.reshape(b, g, g, d)
    c = g // 2
    if how == "center2x2":
        sel = grid[:, c - 1:c + 1, c - 1:c + 1]
    elif how == "center4x4":
        sel = grid[:, c - 2:c + 2, c - 2:c + 2]
    elif how == "mean":
        sel = grid
    else:
        raise ValueError(f"unknown pool: {how}")
    return sel.mean(axis=(1, 2))


def _mock_embed(inputs: dict, cfg: dict, finetuned: bool) -> np.ndarray:
    rng = np.random.default_rng(cfg["seed"] + int(finetuned))
    feats = np.concatenate([a[:, :, 96:128, 96:128].mean(axis=(2, 3)) for a in inputs.values()], axis=1)
    feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-6)
    proj = rng.normal(0, 1, (feats.shape[1], 192)).astype("float32")
    return (feats @ proj + rng.normal(0, 0.5, (len(feats), 192))).astype("float32")
