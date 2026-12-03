# HIP 8152 (TOI-266): the 5.84-day transit candidate

This is an **unconfirmed transit candidate** on HIP 8152 (TIC 164767175).
The search used TESS sectors 3, 30 and 97 and tested the predicted dip in sectors
107 and 108. See the [final numbers and figures](../../results/) and
[rerun commands](../../README.md#reproduce-the-toi-266-measurements-and-figures).

| Analysis | Reference output |
| --- | --- |
| Five-sector fit (22 transits); ephemeris, depth, duration and conditional radius | [`fit.json`](output/fit.json), density-prior fit |
| Per-sector, odd/even and secondary-eclipse tests | [`transit_tests.txt`](output/transit_tests.txt) |
| Source offset from TESS difference images | [`diffimg.json`](output/diffimg.json) |
| RadVel amplitude and minimum-mass upper limit | [`rv_candidate.json`](output/rv_candidate.json) |
| RV injection–recovery at the upper limit | [`rv_completeness.json`](output/rv_completeness.json) |
| The separate peak near 26 days in the velocity residuals | [`rv_residual_peak.json`](output/rv_residual_peak.json) |
| Period ratios and REBOUND resonance checks | [`candidate_resonance.json`](output/candidate_resonance.json) |

The reference transit time is 2458387.2577 BJD (TDB), or 1387.2577 BTJD.
The fitted period is 5.839278 days. The source offset is consistent with HIP 8152 but
cannot rule out a sufficiently close neighboring star. The velocities do not detect
the candidate and are not sensitive enough to rule it out.

## Data sources

- NASA TESS SPOC two-minute PDCSAP light curves and target pixel files from
  [MAST](https://mast.stsci.edu/), sectors 3, 30, 97, 107 and 108 (83,539 good
  light-curve cadences). The download scripts use the committed TESS sector map.
- [Keck/HIRES velocities](rv/hires_polanski2024.csv): 94 measurements selected
  from Polanski et al. (2024), *ApJS* 272, 32
  ([DOI 10.3847/1538-4365/ad4484](https://doi.org/10.3847/1538-4365/ad4484)),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [VLT/ESPRESSO velocities](rv/espresso_dace.csv): 26 measurements from
  [DACE](https://dace.unige.ch/) (Hobson et al. 2026, *A&A* 711, A198).
- Activity series used in the 26-day check: [HIRES](rv/hires_activity_akana_murphy2023.csv)
  from Akana Murphy et al. (2023), *AJ* 166, 153, and
  [ESPRESSO](rv/espresso_activity_dace.csv) from DACE.
