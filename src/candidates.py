"""Turn blind-search detections into a ranked list of signals no catalogue holds."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import REAL_SIGNAL_NULL_RATE, SEARCH_MAX_PERIOD, SEARCH_MIN_PERIOD
from src import methods, vetting
from src.search import same_period
from src.signal_tests import TEST_NAMES

SEARCH_STATISTICS = ("sde", "repeat_snr", "deepest_share")
WEAK_SNR = 10.0
# Score of the folded light curve from a network that never saw the star (`vet.py network`).
NETWORK = "network_score"


def read_signals(path):
    """The search signals table, with the text columns empty rather than NaN."""
    signals = pd.read_csv(path, keep_default_na=False, na_values=[""],
                          dtype={"catalogue_name": str}, low_memory=False)
    text = ["catalogue", "catalogue_name", "star_lists"]
    signals[text] = signals[text].fillna("")
    return signals


def recovery(tois, found):
    """Which catalogued signals the blind search found again, given no ephemeris.

    `tois` is the vetting feature table; `found` the detections on unmasked light curves.
    """
    periods = found.groupby("tic").period.apply(list).to_dict()
    table = tois[(tois.period >= SEARCH_MIN_PERIOD) & (tois.period <= SEARCH_MAX_PERIOD)]
    table = table[["toi", "tic", "disposition", "period", "snr", "n_transits"]].copy()
    table["recovered"] = [any(same_period(p, period) for p in periods.get(tic, ()))
                          for tic, period in zip(table.tic, table.period)]
    return table


def has_network(training):
    return NETWORK in training and bool(training[NETWORK].notna().any())


def input_names(training, labelled, tests=True, network=True):
    """Inputs of the real-signal model: light-curve features of the vetting model, the
    search statistics and, where the training signals carry them, the follow-up tests of
    `src.signal_tests` (with `tests`) and the network's score (with `network`)."""
    names = vetting.feature_names(labelled, stellar=False) + list(SEARCH_STATISTICS)
    if tests:
        names += [name for name in TEST_NAMES
                  if name in training and training[name].notna().any()]
    if network and has_network(training):
        names.append(NETWORK)
    return names


def real_inputs(table, names):
    x = table.reindex(columns=names).to_numpy(dtype=float)
    x[~np.isfinite(x)] = np.nan
    return x


def real_training(signals):
    """Signals whose nature is known: blind detections of catalogued TOIs and fake planets
    the search found (real), and detections on inverted light curves (null)."""
    known = signals[(signals["sample"] == "recovery") & (signals.catalogue == "TOI")
                    & ~signals.catalogue_name.str.endswith(" FA")]
    fake = signals[signals["sample"].str.startswith("injected") & signals.detected]
    null = signals[signals.inverted & signals["sample"].isin(["hosts", "field"])]
    return pd.concat([known.assign(label=1.0, kind="catalogued"),
                      fake.assign(label=1.0, kind="injected"),
                      null.assign(label=0.0, kind="null")], ignore_index=True)


def signal_weights(training, use=slice(None)):
    """Training weight of each signal, counting the kinds among the rows in `use`.

    Fake planets outnumber catalogued signals; both kinds get the same total weight.
    """
    kinds = training.kind[use].value_counts()
    return training.kind.map(kinds.reindex(["catalogued", "injected"]).max() / kinds
                             ).where(training.label == 1, 1.0).to_numpy(dtype=float)


def real_model(training, labelled, tests=True, leave_out=(), network=True, *, refit=True):
    """Fitted real-signal classifier and its held-out probabilities (grouped by star).

    The classifier averages the log-odds from XGBoost, LightGBM and CatBoost.
    Signals of the kinds in `leave_out` are scored but never trained on.
    With `refit=False`, return None in place of the full-data fit.
    """
    x = real_inputs(training, input_names(training, labelled, tests, network))
    y = training.label.to_numpy(dtype=int)
    use = ~training.kind.isin(leave_out).to_numpy()
    weight = signal_weights(training, use)
    held_out = np.zeros(len(y))
    for train, test in vetting.folds(training):
        train = train[use[train]]
        held_out[test] = methods.Blend().fit(x[train], y[train], sample_weight=weight[train]
                                             ).predict_proba(x[test])[:, 1]
    model = methods.Blend().fit(x[use], y[use], sample_weight=weight[use]) if refit else None
    return model, held_out


def null_threshold(training, held_out, rate=REAL_SIGNAL_NULL_RATE):
    """Real-signal probability that only `rate` of the null signals reach."""
    return float(np.quantile(held_out[training.label.to_numpy() == 0], 1 - rate))


def model_row(name, training, held_out, threshold=None):
    """How one real-signal model separates known real signals from null ones.

    Without a `threshold` each model is cut where it lets the same share of null signals
    through, so the shares of real signals kept are comparable between models.
    """
    if threshold is None:
        threshold = null_threshold(training, held_out)
    y, kind, weak = training.label == 1, training.kind, training.snr < WEAK_SNR
    row = dict(sample=name, detections=len(y), known_signals=int((kind == "catalogued").sum()),
               injected_signals=int((kind == "injected").sum()), null_signals=int((~y).sum()),
               roc_auc=roc_auc_score(y, held_out), threshold=threshold,
               known_kept=float(np.mean(held_out[kind == "catalogued"] >= threshold)),
               null_kept=float(np.mean(held_out[~y] >= threshold)))
    if (kind == "injected").any():
        row["injected_kept"] = float(np.mean(held_out[kind == "injected"] >= threshold))
        row["weak_injected_kept"] = float(
            np.mean(held_out[(kind == "injected") & weak] >= threshold))
        row["weak_roc_auc"] = roc_auc_score(y[weak], held_out[weak])
    return row


def completeness(signals, scores, threshold):
    """Share of fake planets the search found, and the share the model then kept, by the
    signal-to-noise ratio they were injected with."""
    fake = signals[signals["sample"].str.startswith("injected")]
    if fake.empty:
        return pd.DataFrame()
    kept = pd.Series(scores, index=fake.index[fake.detected]).reindex(fake.index) >= threshold
    edges = [5, 6, 7, 8, 10, 12, 15, 20]
    table = fake.assign(kept=kept, snr_injected=pd.cut(fake.injected_expected_snr, edges))
    groups = table.groupby(["sample", "snr_injected"], observed=True)
    return groups.agg(planets=("detected", "size"), found=("detected", "mean"),
                      found_and_kept=("kept", "mean")).reset_index()


def rank(signals, labelled, threshold=None):
    """Score every detection and summarise the search.

    Returns (scored detections, candidates, metrics, completeness).
    Candidates are detections on real light curves that pass the real-signal threshold and
    whose period no catalogue holds, ordered by real-signal probability times planet
    probability. The threshold defaults to the probability that REAL_SIGNAL_NULL_RATE of
    the detections on inverted light curves reach. `expected_false_alarms` of a candidate
    is the number of uncatalogued detections on the inverted light curves of the same
    sample that score as high.
    """
    training = real_training(signals)
    injected = (training.kind == "injected").any()
    model, held_out = real_model(training, labelled, tests=injected)
    y = training.label.to_numpy(dtype=int)
    explicit = threshold
    if threshold is None:
        threshold = null_threshold(training, held_out)
    search = signals[signals["sample"].isin(["hosts", "field"])].reset_index(drop=True)
    null, real = search[search.inverted], search[~search.inverted].copy()
    names = input_names(training, labelled, injected)
    real["real_probability"] = model.predict_proba(real_inputs(real, names))[:, 1]
    frame = real.reindex(columns=labelled.columns)
    real["planet_probability"] = vetting.score(vetting.fit(labelled), frame)
    real["light_curve_probability"] = vetting.score(vetting.fit(labelled, stellar=False),
                                                    frame, stellar=False)
    real["score"] = real.real_probability * real.planet_probability
    # Null detections that would have reached the candidate list had they been real data.
    null_new = training[(y == 0) & (training.catalogue == "")].assign(held_out=held_out[
        (y == 0) & (training.catalogue == "")])
    real["expected_false_alarms"] = [
        int(((null_new["sample"] == sample) & (null_new.held_out >= p)).sum())
        for sample, p in zip(real["sample"], real.real_probability)]
    passing = real[real.real_probability >= threshold]
    candidates = passing[passing.catalogue == ""].sort_values("score", ascending=False)
    null_pass = null_new[null_new.held_out >= threshold]
    rows = [model_row("real-signal model", training, held_out, threshold)]
    if has_network(training):
        rows.append(model_row("without the network score", training,
                              real_model(training, labelled, tests=injected, network=False,
                                         refit=False)[1],
                              explicit))
    # The three below leave the network's score out too: the network learnt from the
    # catalogued signals and the fake planets, so its score would carry what they leave out.
    if injected:
        for name, options in (
                ("without the follow-up tests", dict(tests=False)),
                ("without tests or fake planets", dict(tests=False, leave_out=["injected"])),
                ("trained on fake planets only", dict(leave_out=["catalogued"]))):
            rows.append(model_row(name, training, real_model(training, labelled, network=False,
                                                             refit=False, **options)[1], explicit))
    for sample in ("hosts", "field"):
        part = passing[passing["sample"] == sample]
        rows.append(dict(sample=sample, detections=int((real["sample"] == sample).sum()),
                         real_signals=len(part),
                         already_catalogued=int((part.catalogue != "").sum()),
                         candidates=int((part.catalogue == "").sum()),
                         expected_false_alarms=int((null_pass["sample"] == sample).sum()),
                         null_detections=int((null["sample"] == sample).sum())))
    fake = held_out[(training.kind == "injected").to_numpy()]
    return real, candidates, pd.DataFrame(rows), completeness(signals, fake, threshold)
