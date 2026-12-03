"""How many Sentinel-2 / Sentinel-1 pairs exist at each flux tower?

S2: L2A scenes with scene cloud cover < S2_MAX_CLOUD (Earth Search and CDSE STAC)
S1: GRD IW acquisitions with VV+VH (CDSE STAC)
Pair: an S2 date with at least one S1 acquisition within +-GAP days.
Only catalogue searches, no image download.
"""
import numpy as np
import pandas as pd
from pystac_client import Client

# ============================== SETTINGS ==============================
START, END = "2017-01-01", "2019-06-27"   # study period
MONTHS = [5, 6, 7]                        # May, June, July
S2_MAX_CLOUD = 30                         # % scene cloud cover (whole tile, not the chip)
GAPS = [1, 3, 6, 12]                      # max days between S2 and S1 acquisition
SITES = {"SE-Htm": (56.09763, 13.41897), "SE-Nor": (60.08650, 17.47950),
         "SE-Ros": (64.17250, 19.73800), "SE-Svb": (64.25611, 19.77450)}
OUT_CSV = "s2_s1_pairs.csv"
# =======================================================================

import time
from pystac_client.stac_api_io import StacApiIO
from urllib3 import Retry

# retry with growing waits on rate limits (429) and server errors; CDSE limits request bursts
RETRY = Retry(total=8, backoff_factor=3, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=None)
EARTH_SEARCH = Client.open("https://earth-search.aws.element84.com/v1", stac_io=StacApiIO(max_retries=RETRY))
CDSE = Client.open("https://stac.dataspace.copernicus.eu/v1", stac_io=StacApiIO(max_retries=RETRY))


def windows():
    """Only search the chosen months of each year (fewer requests than the full period)."""
    out = []
    for y in range(int(START[:4]), int(END[:4]) + 1):
        a = max(pd.Timestamp(f"{y}-{min(MONTHS):02d}-01"), pd.Timestamp(START))
        b = min(pd.Timestamp(f"{y}-{max(MONTHS):02d}-01") + pd.offsets.MonthEnd(0), pd.Timestamp(END))
        if a <= b:
            out.append(f"{a:%Y-%m-%d}/{b:%Y-%m-%d}")
    return out


def search(cat, collection, lat, lon, limit=100, **kw):
    """Search per seasonal window, short pause between requests.
    CDSE allows max 100 items per page for sentinel-2-l2a (heavy responses), 500 works for S1."""
    items = []
    for w in windows():
        items += list(cat.search(collections=[collection],
                                 intersects={"type": "Point", "coordinates": [lon, lat]},
                                 datetime=w, limit=limit, **kw).items())
        time.sleep(1)
    return items


def day(dt):
    t = pd.Timestamp(dt)
    return (t.tz_convert(None) if t.tzinfo is not None else t).normalize()


def s2_days(cat, lat, lon):
    """Unique S2 L2A days (one day can have 2 tiles) with the lowest cloud % of that day."""
    items = search(cat, "sentinel-2-l2a", lat, lon, query={"eo:cloud_cover": {"lt": S2_MAX_CLOUD}})
    df = pd.DataFrame([{"date": day(i.datetime), "cloud": i.properties.get("eo:cloud_cover")}
                       for i in items])
    if df.empty:
        return df
    df = df[df.date.dt.month.isin(MONTHS)]
    return df.groupby("date", as_index=False).cloud.min()


def s1_acq(lat, lon):
    """S1 GRD acquisitions over the tower: IW mode, VV+VH (what TerraMind's S1GRD expects)."""
    items = search(CDSE, "sentinel-1-grd", lat, lon, limit=500)
    rows = []
    for i in items:
        p = i.properties
        pols = p.get("sar:polarizations") or []
        if p.get("sar:instrument_mode", "IW") != "IW":
            continue
        if pols and not {"VV", "VH"} <= set(pols):     # keep if the catalogue lists no polarisations
            continue
        rows.append({"date": day(i.datetime), "platform": p.get("platform"),
                     "orbit": p.get("sat:orbit_state"), "rel_orbit": p.get("sat:relative_orbit")})
    df = pd.DataFrame(rows)
    return df.drop_duplicates("date") if not df.empty else df


def pair(s2, s1):
    """For each S2 day: nearest S1 day and the gap in days."""
    if s2.empty or s1.empty:
        return s2.assign(s1_date=pd.NaT, gap_days=np.nan)
    s1d = np.sort(s1.date.values)
    pos = np.searchsorted(s1d, s2.date.values)
    before = s1d[np.clip(pos - 1, 0, len(s1d) - 1)]
    after = s1d[np.clip(pos, 0, len(s1d) - 1)]
    gb = np.abs((s2.date.values - before) / np.timedelta64(1, "D"))
    ga = np.abs((after - s2.date.values) / np.timedelta64(1, "D"))
    return s2.assign(s1_date=np.where(ga < gb, after, before), gap_days=np.minimum(ga, gb))


rows = []
for site, (lat, lon) in SITES.items():
    s1 = s1_acq(lat, lon)
    s1m = s1[s1.date.dt.month.isin(MONTHS)] if not s1.empty else s1
    print(f"{site}: S1 acquisitions (IW, VV+VH) in {MONTHS}: {len(s1m)}")
    for name, cat in [("earth_search", EARTH_SEARCH), ("cdse", CDSE)]:
        s2 = s2_days(cat, lat, lon)
        p = pair(s2, s1)
        print(f"   S2 {name:12s}: {len(s2):3d} days with cloud < {S2_MAX_CLOUD}%")
        rows.append(p.assign(site=site, s2_source=name))

pairs = pd.concat(rows, ignore_index=True)
pairs["year"], pairs["month"] = pairs.date.dt.year, pairs.date.dt.month
pairs.to_csv(OUT_CSV, index=False)

pd.set_option("display.width", 160)
print(f"\n=== S2 days with an S1 acquisition within +-N days ({START} to {END}, months {MONTHS}) ===")
summary = pairs.groupby(["site", "s2_source"]).agg(
    s2_days=("date", "size"),
    **{f"pairs_le_{g}d": ("gap_days", lambda x, g=g: int((x <= g).sum())) for g in GAPS},
    median_gap_days=("gap_days", "median"))
print(summary.to_string())

g_main = 6
print(f"\n=== Pairs within +-{g_main} days, per site / year / month ===")
ok = pairs[pairs.gap_days <= g_main]
print(ok.pivot_table(index=["site", "s2_source"], columns=["year", "month"],
                     values="date", aggfunc="size", fill_value=0).to_string())
print(f"\nAll pairs saved to {OUT_CSV} (site, S2 date, cloud %, nearest S1 date, gap days)")
S2: L2A scenes with scene cloud cover < S2_MAX_CLOUD (Earth Search and CDSE STAC)
S1: GRD IW acquisitions with VV+VH (CDSE STAC)
Pair: an S2 date with at least one S1 acquisition within +-GAP days.
Only catalogue searches, no image download.
"""
import numpy as np
import pandas as pd
from pystac_client import Client

# ============================== SETTINGS ==============================
START, END = "2017-01-01", "2019-06-27"   # study period
MONTHS = [5, 6, 7]                        # May, June, July
S2_MAX_CLOUD = 30                         # % scene cloud cover (whole tile, not the chip)
GAPS = [1, 3, 6, 12]                      # max days between S2 and S1 acquisition
SITES = {"SE-Htm": (56.09763, 13.41897), "SE-Nor": (60.08650, 17.47950),
         "SE-Ros": (64.17250, 19.73800), "SE-Svb": (64.25611, 19.77450)}
OUT_CSV = "s2_s1_pairs.csv"
# =======================================================================

import time
from pystac_client.stac_api_io import StacApiIO
from urllib3 import Retry

# retry with growing waits on rate limits (429) and server errors; CDSE limits request bursts
RETRY = Retry(total=8, backoff_factor=3, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=None)
EARTH_SEARCH = Client.open("https://earth-search.aws.element84.com/v1", stac_io=StacApiIO(max_retries=RETRY))
CDSE = Client.open("https://stac.dataspace.copernicus.eu/v1", stac_io=StacApiIO(max_retries=RETRY))


def windows():
    """Only search the chosen months of each year (fewer requests than the full period)."""
    out = []
    for y in range(int(START[:4]), int(END[:4]) + 1):
        a = max(pd.Timestamp(f"{y}-{min(MONTHS):02d}-01"), pd.Timestamp(START))
        b = min(pd.Timestamp(f"{y}-{max(MONTHS):02d}-01") + pd.offsets.MonthEnd(0), pd.Timestamp(END))
        if a <= b:
            out.append(f"{a:%Y-%m-%d}/{b:%Y-%m-%d}")
    return out


def search(cat, collection, lat, lon, limit=100, **kw):
    """Search per seasonal window, short pause between requests.
    CDSE allows max 100 items per page for sentinel-2-l2a (heavy responses), 500 works for S1."""
    items = []
    for w in windows():
        items += list(cat.search(collections=[collection],
                                 intersects={"type": "Point", "coordinates": [lon, lat]},
                                 datetime=w, limit=limit, **kw).items())
        time.sleep(1)
    return items


def day(dt):
    t = pd.Timestamp(dt)
    return (t.tz_convert(None) if t.tzinfo is not None else t).normalize()


def s2_days(cat, lat, lon):
    """Unique S2 L2A days (one day can have 2 tiles) with the lowest cloud % of that day."""
    items = search(cat, "sentinel-2-l2a", lat, lon, query={"eo:cloud_cover": {"lt": S2_MAX_CLOUD}})
    df = pd.DataFrame([{"date": day(i.datetime), "cloud": i.properties.get("eo:cloud_cover")}
                       for i in items])
    if df.empty:
        return df
    df = df[df.date.dt.month.isin(MONTHS)]
    return df.groupby("date", as_index=False).cloud.min()


def s1_acq(lat, lon):
    """S1 GRD acquisitions over the tower: IW mode, VV+VH (what TerraMind's S1GRD expects)."""
    items = search(CDSE, "sentinel-1-grd", lat, lon, limit=500)
    rows = []
    for i in items:
        p = i.properties
        pols = p.get("sar:polarizations") or []
        if p.get("sar:instrument_mode", "IW") != "IW":
            continue
        if pols and not {"VV", "VH"} <= set(pols):     # keep if the catalogue lists no polarisations
            continue
        rows.append({"date": day(i.datetime), "platform": p.get("platform"),
                     "orbit": p.get("sat:orbit_state"), "rel_orbit": p.get("sat:relative_orbit")})
    df = pd.DataFrame(rows)
    return df.drop_duplicates("date") if not df.empty else df


def pair(s2, s1):
    """For each S2 day: nearest S1 day and the gap in days."""
    if s2.empty or s1.empty:
        return s2.assign(s1_date=pd.NaT, gap_days=np.nan)
    s1d = np.sort(s1.date.values)
    pos = np.searchsorted(s1d, s2.date.values)
    before = s1d[np.clip(pos - 1, 0, len(s1d) - 1)]
    after = s1d[np.clip(pos, 0, len(s1d) - 1)]
    gb = np.abs((s2.date.values - before) / np.timedelta64(1, "D"))
    ga = np.abs((after - s2.date.values) / np.timedelta64(1, "D"))
    return s2.assign(s1_date=np.where(ga < gb, after, before), gap_days=np.minimum(ga, gb))


rows = []
for site, (lat, lon) in SITES.items():
    s1 = s1_acq(lat, lon)
    s1m = s1[s1.date.dt.month.isin(MONTHS)] if not s1.empty else s1
    print(f"{site}: S1 acquisitions (IW, VV+VH) in {MONTHS}: {len(s1m)}")
    for name, cat in [("earth_search", EARTH_SEARCH), ("cdse", CDSE)]:
        s2 = s2_days(cat, lat, lon)
        p = pair(s2, s1)
        print(f"   S2 {name:12s}: {len(s2):3d} days with cloud < {S2_MAX_CLOUD}%")
        rows.append(p.assign(site=site, s2_source=name))

pairs = pd.concat(rows, ignore_index=True)
pairs["year"], pairs["month"] = pairs.date.dt.year, pairs.date.dt.month
pairs.to_csv(OUT_CSV, index=False)

pd.set_option("display.width", 160)
print(f"\n=== S2 days with an S1 acquisition within +-N days ({START} to {END}, months {MONTHS}) ===")
summary = pairs.groupby(["site", "s2_source"]).agg(
    s2_days=("date", "size"),
    **{f"pairs_le_{g}d": ("gap_days", lambda x, g=g: int((x <= g).sum())) for g in GAPS},
    median_gap_days=("gap_days", "median"))
print(summary.to_string())

g_main = 6
print(f"\n=== Pairs within +-{g_main} days, per site / year / month ===")
ok = pairs[pairs.gap_days <= g_main]
print(ok.pivot_table(index=["site", "s2_source"], columns=["year", "month"],
                     values="date", aggfunc="size", fill_value=0).to_string())
print(f"\nAll pairs saved to {OUT_CSV} (site, S2 date, cloud %, nearest S1 date, gap days)"