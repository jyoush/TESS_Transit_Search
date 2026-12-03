# TESS Transit Search

The study searched NASA TESS light curves from **49,276 stars** for repeating dips using
Box Least Squares (BLS), then ranked the detections with a model trained on known signals,
injected transits, and inverted light curves. **43 uncatalogued signals** passed the ranking
threshold; **45 detections** passed on inverted data, so a high score alone was not evidence
of a transit.

Six detections persisted in observations the search had not used. Of these, only the
**5.84-day dip around HIP 8152 (TOI-266)** remained after follow-up. Its fitted depth is
**196 ± 25 ppm**. If the dip is a transit on HIP 8152, it implies a radius of
**1.34 ± 0.11 Earth radii**. The radial velocities do not detect it and place a 95% upper
limit of **3.31 Earth masses** on its minimum mass. It remains an **unconfirmed transit
candidate**.

See the [final numbers](results/README.md) and the [TOI-266 analysis](analysis/toi266/).

## Set up and test

From the repository root, use Python 3.12 on Linux (on Windows, use WSL). RadVel's
dependencies may need a C/C++ compiler and Python development headers
(`build-essential` and `python3-dev` on Ubuntu).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m pytest -q
```

[`requirements.txt`](requirements.txt) pins the direct dependencies for a rerun. RadVel and
REBOUND match the versions recorded in the numerical outputs. The original runs did not
record every package version; the other pins specify a rerun environment, not a complete
record of the original environments.

## Reproduce the survey and ranking

The committed TESS Objects of Interest (TOI) catalogue and sector map are snapshots used
by the study.

### Replay the paper's 43 candidates

From the repository root, use the committed `results/search_detections.csv` before
running `vet.py rank`, which overwrites that file. This command keeps uncatalogued
detections at or above the published real-signal cutoff and prints them in descending
ranking score. It uses only the Python standard library and does not train a model.

```sh
python - <<'PY'
import csv
import sys

with open("results/search_detections.csv", newline="") as f:
    candidates = [row for row in csv.DictReader(f)
                  if not row["catalogue"] and float(row["real_probability"]) >= 0.979787]
candidates.sort(key=lambda row: float(row["score"]), reverse=True)

columns = ("tic", "sample", "period", "epoch", "score")
writer = csv.DictWriter(sys.stdout, fieldnames=columns, extrasaction="ignore")
writer.writeheader()
writer.writerows(candidates)
PY
```

### Rerun the ranking

The committed feature, detection and neural-score tables let you rerun the ranking
without retrieving light curves or retraining the neural network:

```sh
python vet.py rank
```

`vet.py rank` retrains the ranking model. Differences between XGBoost builds can
shift a few borderline candidates. A rerun on the frozen inputs gave 44 candidates,
with TOI-266, an unconfirmed transit candidate, still ranked seventh.

This regenerates `results/search_metrics.csv`, `results/search_recovery.csv`,
`results/search_injections.csv`, `results/search_candidates.csv` and
`results/search_detections.csv`. The neural-score table is tied to the exact detection
table; after regenerating detections, regenerate the neural scores before ranking.

For an end-to-end run, start in a fresh checkout and allow substantial disk space and time
for the MAST downloads and the search. Use the committed TOI features to preserve the
original host list. The separate download command is available to rebuild those features
from the same catalogue without replacing the catalogue or changing the sector map.

```sh
# Optional: download the host light curves and rebuild the TOI features.
# python vet.py download
python vet.py search --sectors 100 101 102 103 104 105 106 107 108
python vet.py network
python vet.py rank
python vet.py check
python analysis/persisting/examine.py
```

`search` downloads the light curves, performs the real, inverted and injection passes,
and writes `data/search_signals.csv.gz` and `results/search_stars.csv`. Use
`search --resume` with the same sectors to reuse completed passes. `check` writes
`results/search_checks.csv` with the held-out measurements. You can also run
`python vet.py check` directly on the committed candidate and scored-detection tables,
without rerunning the ranking. `examine.py` repeats the
detailed checks on the five other signals that persisted. Some catalogue matches use live
services; archive updates can change a fresh search. The included detection and score
tables are the fixed inputs for the paper's ranking.

## Reproduce the TOI-266 measurements and figures

From the repository root:

```sh
(
  cd analysis/toi266
  python download_light_curves.py
  python download_pixels.py
  python prepare.py
  python transit_tests.py > output/transit_tests.txt
  python transit_fit.py
  python difference_image.py
)
python -m analysis.toi266.paper_photometry
python -m analysis.toi266.rv_candidate
python -m analysis.toi266.rv_completeness
python -m analysis.toi266.rv_residual_peak
python -m analysis.toi266.candidate_resonance
```

The photometry fit and checks write `fit.json`, `transit_tests.txt` and `diffimg.json`
under `analysis/toi266/output/`. The RV and resonance commands put their numerical
results in the same directory. See the [analysis README](analysis/toi266/) for data sources
and which output contains each measurement.

| Paper figure | Paper PNG | Regenerated file in `analysis/toi266/output/` |
| --- | --- | --- |
| 1. TESS light curves and predicted transit times | [Light curves](results/figures/figure-1-light-curves.png) | `figure-1-light-curves.png` |
| 2. Narrow BLS search | [Periodogram](results/figures/figure-2-bls-periodogram.png) | `figure-2-bls-periodogram.png` |
| 3. Folded transit and fitted profile | [Transit fold](results/figures/figure-3-folded-transit.png) | `figure-3-folded-transit.png` |
| 4. Folded velocities and upper limit | [Velocity fold](results/figures/figure-4-rv-phase.png) | `rv_candidate_phase.png` |
| 5. Velocity injection–recovery | [Recovery map](results/figures/figure-5-rv-recovery.png) | `rv_completeness.png` |

The linked PNGs are the exact paper files. The rerun commands rebuild the plots from the
inputs and numerical analyses; formatting and small numerical differences from sampling
or library versions are possible.

## Licence

Code and text are released under the [MIT Licence](LICENSE). See the
[TOI-266 data sources](analysis/toi266/#data-sources) for attribution of the included
radial velocities.
