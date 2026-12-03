# Real TESS data and machine-learning vetting
SECTOR_SCRIPT_URL = ("https://archive.stsci.edu/missions/tess/download_scripts/sector/"
                     "tesscurl_sector_{sector}_lc.sh")
LIGHT_CURVE_URL = ("https://archive.stsci.edu/missions/tess/tid/s{sector:04d}/{a}/{b}/{c}/{d}/"
                   "tess{stamp}-s{sector:04d}-{tic}-{scid}-s_lc.fits")
BJD_OFFSET = 2457000.0
MAX_SECTORS = 4
GAP_DAYS = 0.5
TREND_STEP_DAYS = 0.02
MIN_TREND_WINDOW_DAYS = 0.75
TREND_WINDOW_DURATIONS = 3.0
MASK_DURATIONS = 1.5
GLOBAL_BINS = 201
LOCAL_BINS = 61
LOCAL_DURATIONS = 3.0
PLANET_LABELS = ("CP", "KP")
FALSE_LABELS = ("FP", "FA")
CV_FOLDS = 5
CV_SEED = 42

# Blind search of real light curves
SEARCH_SECTORS = range(100, 109)  # sectors whose stars without a TOI are searched
SEARCH_MIN_PERIOD = 0.5
SEARCH_MAX_PERIOD = 15.0
SEARCH_FREQUENCY_STEP = 1e-4  # at the longest period; grows as frequency^(2/3)
SEARCH_DURATIONS = (0.04, 0.06, 0.09, 0.13, 0.19, 0.28)
SEARCH_BIN_DAYS = 10 / 1440
SEARCH_WINDOW_DAYS = 1.0
SEARCH_STRETCH_GAP = 5.0  # days; sectors closer than this are searched as one stretch
SEARCH_MAX_SIGNALS = 3
SEARCH_MIN_SNR = 7.0
SEARCH_MIN_REPEAT_SNR = 5.0  # with the deepest single transit left out
SEARCH_MAX_SHARE = 0.5  # largest share of the dip one transit may carry
SEARCH_MAX_GLITCHES = 5
SEARCH_MIN_TRANSITS = 3
# Stars whose flux scatters by more than this share of their brightness are not searched.
SEARCH_MAX_SCATTER = 0.2
MATCH_TOLERANCE = 0.01
TCE_URL = "https://archive.stsci.edu/missions/tess/catalogs/tce/"
CTOI_URL = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
PLANETS_URL = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
               "query=select+tic_id,pl_name,pl_orbper+from+pscomppars&format=csv")
BINARIES_URL = ("https://archive.stsci.edu/hlsps/tess-ebs/"
                "hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv")
REAL_SIGNAL_NULL_RATE = 0.001  # share of inverted-curve detections let through as real
INJECTIONS_PER_HOST = 3  # fake planets tried on each TOI host star, one at a time
CHECK_PERIOD_WINDOW = 0.003  # fractional period range re-fitted in unseen sectors
CHECK_TRIALS = 200
