#!/usr/bin/env python
"""Re-embed an existing pair archive with a different TerraMind modality set (e.g. S2 only).

Uses the cached openEO downloads in <src>/<site>/raw/ and exactly the dates already in
<src>/<site>/<year>.npz, so the new archive differs from the source only in the modalities.

Output : OUT/<site>/<year>.npz  dates, emb (T,192,14,14) float16, clear, s1_n  (same keys as embed_pairs.py)
         OUT/<site>/meta.json

Usage:
  python scripts/embed_modality.py --modalities S2L2A --out data/embeddings/emb_archive_s2only
  python scripts/embed_modality.py --modalities S1GRD --out data/embeddings/emb_archive_s1only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root -> gpp package
from gpp import config as C  # noqa: E402
from gpp.chips import build_inputs, chip_grid, open_on_grid  # noqa: E402
from gpp.config import S1_BANDS, S2_BANDS, SITES, TM_STATS  # noqa: E402
from gpp.terramind import Embedder  # noqa: E402
from gpp.utils import log  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=C.path("embeddings") / "emb_archive_pairs", help="archive with raw/ downloads and dates")
    ap.add_argument("--out", required=True)
    ap.add_argument("--modalities", nargs="+", default=["S2L2A"], choices=list(TM_STATS))
    ap.add_argument("--model", default=C.get("model.terramind"))
    ap.add_argument("--s1-days", type=int, default=C.get("imagery.s1_days"), help="same S1 window as the source archive")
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
            s1_days, s1_arr = open_on_grid(src / site / "raw" / f"s1_{year}.nc", g, S1_BANDS)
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
