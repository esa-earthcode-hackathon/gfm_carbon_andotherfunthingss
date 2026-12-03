"""Settings: user settings from config.yaml, plus fixed constants of the method.

User settings live in config.yaml at the repository root (or the file named in $GPP_CONFIG).
Use get("section.key") for any value and path("key") for a path under "paths".

Command line:  python -m gpp.config get paths.flux      prints one value (used by run_pipeline.sh)
               python -m gpp.config check               validates the file and prints a summary
"""
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = Path(os.environ.get("GPP_CONFIG", ROOT / "config.yaml")).expanduser().resolve()


class ConfigError(ValueError):
    pass


def _load(file):
    if not file.exists():
        raise ConfigError(f"config file not found: {file}")
    with open(file) as f:
        cfg = yaml.safe_load(f) or {}
    _validate(cfg, file)
    return cfg


def _validate(cfg, file):
    def fail(msg):
        raise ConfigError(f"{file}: {msg}")

    for key in ["sites", "study", "paths", "imagery", "model", "finetune", "experiments", "report"]:
        if key not in cfg:
            fail(f"missing section '{key}'")
    if not cfg["sites"]:
        fail("'sites' is empty")
    for name, ll in cfg["sites"].items():
        if not (isinstance(ll, (list, tuple)) and len(ll) == 2 and all(isinstance(v, (int, float)) for v in ll)):
            fail(f"site {name}: expected [latitude, longitude], got {ll}")
        if not (-90 <= ll[0] <= 90 and -180 <= ll[1] <= 180):
            fail(f"site {name}: latitude/longitude out of range: {ll}")
    st = cfg["study"]
    if str(st["start"]) >= str(st["end"]):
        fail("study.start must be before study.end")
    if not st["months"] or any(m not in range(1, 13) for m in st["months"]):
        fail("study.months must be numbers 1-12")
    ex = cfg["experiments"]
    if any(s not in ("daily", "hourly") for s in ex["scales"]):
        fail("experiments.scales: use daily and/or hourly")
    if any(c not in ("loso", "loyo") for c in ex["cv"]):
        fail("experiments.cv: use loso and/or loyo")
    if cfg["report"]["window"] not in ex["windows"]:
        fail("report.window must be one of experiments.windows")


try:
    CFG = _load(CONFIG_FILE)
except (ConfigError, yaml.YAMLError) as e:
    sys.exit(f"config error: {e}")


def get(key, default=None):
    """Value at a dotted key, e.g. get("imagery.min_clear")."""
    node = CFG
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            if default is not None:
                return default
            raise ConfigError(f"{CONFIG_FILE}: no setting '{key}'")
        node = node[part]
    return node


def path(key):
    """Absolute path of paths.<key>; relative paths are taken from the repository root."""
    p = Path(os.path.expanduser(str(get(f"paths.{key}"))))
    return p if p.is_absolute() else ROOT / p


def report_setting():
    """Name of the experiment setting shown in the report, e.g. loso_daily_gap5."""
    return f"{get('experiments.cv')[0]}_{get('experiments.scales')[0]}_gap{get('experiments.gaps')[0]}"


# ----------------------------------------------------------------------------- from config.yaml
SITES = {name: (float(ll[0]), float(ll[1])) for name, ll in CFG["sites"].items()}
SITE_NAMES = list(SITES)

# ----------------------------------------------------------------------------- fixed by the method
# Sentinel-2 L2A bands in TerraMind order, and the SCL classes counted as clear
S2_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
S1_BANDS = ["VV", "VH"]
SCL_CLEAR = [4, 5, 6, 7]       # vegetation, bare soil, water, unclassified

# Chip geometry: 224 x 224 px at 10 m, TerraMind patches of 16 px -> 14 x 14 tokens of 160 m
CHIP = 224
RES = 10
TOKEN_PX = 16
NCELL = CHIP // TOKEN_PX
PAD = 50                       # m margin around the chip for downloads

# TerraMind modalities -> key of the pre-training statistics used for standardisation
TM_STATS = {"S2L2A": "untok_sen2l2a@224", "S1GRD": "untok_sen1grd@224"}

# Predictors for the GPP models (columns of the flux table)
MET_HOURLY = ["SW_IN", "SW_IN_POT", "TA", "VPD", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
MET_DAILY = ["SW_IN", "SW_IN_POT", "TA", "VPD", "doy_sin", "doy_cos"]
# Satellite indices at the tower supplied with the FLUXtrapolation data (VIIRS)
VIIRS = ["EVI", "NIRv", "NDWI_SWIR2", "LST_Day"]


def _cli(argv):
    if len(argv) >= 2 and argv[0] == "get":
        key = argv[1]
        v = path(key.split(".", 1)[1]) if key.startswith("paths.") else get(key)
        print(" ".join(map(str, v)) if isinstance(v, list) else v)
    elif argv[:1] == ["check"]:
        print(f"config: {CONFIG_FILE}")
        print(f"sites:  {', '.join(f'{n} ({a:.3f}, {b:.3f})' for n, (a, b) in SITES.items())}")
        st = get("study")
        print(f"study:  {st['start']} to {st['end']}, months {st['months']}")
        for k in CFG["paths"]:
            p = path(k)
            print(f"{k:11s} {p}  {'(exists)' if p.exists() else '(missing)'}")
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(_cli(sys.argv[1:]))
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        sys.exit(2)
