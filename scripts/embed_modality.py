#!/usr/bin/env python
"""Re-embed an existing pair archive with a different TerraMind modality set (e.g. S2 only).

Uses the cached openEO downloads in <src>/<site>/raw/ and exactly the dates already in
<src>/<site>/<year>.npz, so the new archive differs from the source only in the modalities.

Output : OUT/<site>/<year>.npz  dates, emb (T,192,14,14) float16, clear, s1_n  (same keys as embed_pairs.py)
         OUT/<site>/meta.json

Usage:
  python scripts/embed_modality.py --modalities S2L2A --out ~/data/emb_archive_s2only
  python scripts/embed_modality.py --modalities S1GRD --out ~/data/emb_archive_s1only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_pairs import S2_BANDS, SITES, build_inputs, chip_grid, open_on_grid  # noqa: E402

STATS = {"S2L2A": "untok_sen2l2a@224", "S1GRD": "untok_sen1grd@224"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Embedder:
    def __init__(self, model_name, modalities):
        import torch
        from terratorch import BACKBONE_REGISTRY
        from terratorch.models.backbones.terramind.model.terramind_register import (
            v1_pretraining_mean as M, v1_pretraining_std as S)
        self.torch, self.mods = torch, modalities
        self.mean = {m: np.asarray(M[STATS[m]], "float32")[None, :, None, None] for m in modalities}
        self.std = {m: np.asarray(S[STATS[m]], "float32")[None, :, None, None] for m in modalities}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = BACKBONE_REGISTRY.build(model_name, pretrained=True,
                                             modalities=modalities).eval().to(self.device)

    def __call__(self, arrays, batch=8):
        """arrays: {"S2L2A": (T,12,224,224) refl x 1e4, "S1GRD": (T,2,224,224) dB} -> (T,dim,14,14) float16."""
        n, out = len(next(iter(arrays.values()))), []
        with self.torch.no_grad():
            for i in range(0, n, batch):
                x = {m: self.torch.from_numpy((arrays[m][i:i + batch] - self.mean[m]) / self.std[m]).to(self.device)
                     for m in self.mods}
                tok = self.model(x)[-1].float().cpu().numpy()      # (b, 196, dim), last layer
                b, t, d = tok.shape
                out.append(tok.reshape(b, 14, 14, d).transpose(0, 3, 1, 2))
        return np.concatenate(out).astype("float16")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="~/data/emb_archive_pairs", help="archive with raw/ downloads and dates")
    ap.add_argument("--out", required=True)
    ap.add_argument("--modalities", nargs="+", default=["S2L2A"], choices=list(STATS))
    ap.add_argument("--model", default="terramind_v1_tiny")
    ap.add_argument("--s1-days", type=int, default=3, help="same S1 window as the source archive")
    args = ap.parse_args()

    src = Path(os.path.expanduser(args.src))
    out = Path(os.path.expanduser(args.out))
    embedder = Embedder(args.model, args.modalities)
    log(f"modalities {args.modalities} on {embedder.device}")

    summary = []
    for site in SITES:
        files = sorted((src / site).glob("*.npz"))
        if not files:
            continue
        g = chip_grid(*SITES[site])
        (out / site).mkdir(parents=True, exist_ok=True)
        for f in files:
            year = f.stem
            old = np.load(f)
            dates = pd.DatetimeIndex(old["dates"].astype(str))
            s2_days, s2_arr = open_on_grid(src / site / "raw" / f"s2_{year}.nc", g, S2_BANDS + ["SCL"])
            s1_days, s1_arr = open_on_grid(src / site / "raw" / f"s1_{year}.nc", g, ["VV", "VH"])
            # min_clear = 0: these dates already passed the cloud check in the source archive
            rows, s2_ok, s1_ok = build_inputs(dates, s2_days, s2_arr, s1_days, s1_arr, 0.0, args.s1_days)
            if len(s2_ok) != len(dates):
                bad = [(str(d.date()), s) for d, s in rows if not s.startswith("ok")]
                raise RuntimeError(f"{site} {year}: dates no longer rebuild from raw: {bad}")
            arrays = {"S2L2A": np.stack(s2_ok), "S1GRD": np.stack(s1_ok)}
            emb = embedder({m: arrays[m] for m in args.modalities})
            np.savez_compressed(out / site / f"{year}.npz", dates=old["dates"], emb=emb,
                                clear=old["clear"], s1_n=old["s1_n"])
            summary.append({"site": site, "year": year, "n": len(dates)})
            log(f"{site} {year}: {len(dates)} dates")
        meta = json.loads((src / site / "meta.json").read_text())
        meta.update(modalities=args.modalities, source_archive=str(src))
        (out / site / "meta.json").write_text(json.dumps(meta, indent=2))

    s = pd.DataFrame(summary)
    print("\n=== Embeddings per site ===")
    print(s.groupby("site").n.sum().to_string())
    log(f"{s.n.sum()} embeddings -> {out}")


if __name__ == "__main__":
    main()
