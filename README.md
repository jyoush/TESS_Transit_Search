# TESS Transit Search

The study searched TESS light curves from 49,276 stars. The ranking flagged 43 uncatalogued signals; after follow-up, the 5.84-day signal around HIP 8152 (TOI-266) remains an **unconfirmed transit candidate**.

Run these commands from the repository root.

## 1. Install

Use Python 3.12 on Linux (WSL on Windows). On Ubuntu, install `python3.12-venv` if needed; RadVel may also need `build-essential` and `python3-dev`.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

The [pinned versions](requirements.txt) are for reruns; not every original version was recorded.

## 2. Run the tests

```sh
python -m pytest -q
```

## 3. Replay the paper's 43 candidates

Run this before `vet.py rank`, which overwrites the scored detections. It prints the paper's list in order without retraining.

```sh
python - <<'PY'
import csv
import sys

with open("results/search_detections.csv", newline="") as f:
    rows = [r for r in csv.DictReader(f)
            if not r["catalogue"] and float(r["real_probability"]) >= 0.979787]
rows.sort(key=lambda r: float(r["score"]), reverse=True)
writer = csv.DictWriter(sys.stdout, ("tic", "sample", "period", "epoch", "score"),
                        extrasaction="ignore")
writer.writeheader()
writer.writerows(rows)
PY
```

<a id="reproduce-the-toi-266-measurements-and-figures"></a>

## 4. Prepare the TOI-266 light curves

```sh
(
  cd analysis/toi266
  python download_light_curves.py
  python prepare.py
  python transit_tests.py
)
```

## 5. Check the TOI-266 numbers and rebuild the figures

Use the committed transit fit. The BLS peak is **5.839267 days** (power **66.20**); RV recovery at the upper limit is **about 27%**.

```sh
python -m analysis.toi266.paper_photometry
python -m analysis.toi266.rv_candidate
python -m analysis.toi266.rv_completeness
```

These write the light curves, periodogram, transit fold, RV phase plot, and RV recovery map to `analysis/toi266/output/`. The [five paper figures](results/README.md#figures) are included separately.

## 6. Optional: rerun the survey or retrain

In a separate copy, run `python vet.py search` to download from MAST and search the study sectors, then `python vet.py network` before ranking. The full search needs substantial time and disk space. To rebuild the TOI feature table separately, run `python vet.py download`.

`python vet.py rank` retrains on the available tables; changes in the XGBoost build can shift borderline results (one rerun gave 44 candidates, with TOI-266 still seventh).

## What's where

- [Results](results/README.md): paper numbers, tables, and figures.
- [TOI-266](analysis/toi266/): analysis, data sources, and numerical outputs.
- [Survey code](src/) and [tests](tests/).

[MIT licence](LICENSE).
