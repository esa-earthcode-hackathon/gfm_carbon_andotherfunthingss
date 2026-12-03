"""Constants shared by all pipeline steps."""

# ICOS forest sites: tower latitude, longitude (WGS84)
SITES = {"SE-Htm": (56.09763, 13.41897), "SE-Nor": (60.08650, 17.47950),
         "SE-Ros": (64.17250, 19.73800), "SE-Svb": (64.25611, 19.77450)}
SITE_NAMES = list(SITES)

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

# Predictors for the GPP models
MET_HOURLY = ["SW_IN", "SW_IN_POT", "TA", "VPD", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
MET_DAILY = ["SW_IN", "SW_IN_POT", "TA", "VPD", "doy_sin", "doy_cos"]
# Satellite indices at the tower supplied with the FLUXtrapolation data (VIIRS)
VIIRS = ["EVI", "NIRv", "NDWI_SWIR2", "LST_Day"]
