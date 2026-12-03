import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from config import SEARCH_MAX_SCATTER
from src import candidates, catalogues, methods, survey
from src.features import phase_time
from src.search import (prepare, refine, same_period, search, stretches,
                        trial_frequencies)
from tests.test_features import DEPTH, DURATION, EPOCH, PERIOD, star


def test_trial_frequencies_cover_the_period_range():
    frequency = trial_frequencies(13.0)
    assert np.isclose(1 / frequency[0], 13.0) and 0.5 < 1 / frequency[-1] < 0.501
    assert np.all(np.diff(frequency, 2) > 0)


def test_sectors_that_follow_one_another_are_searched_as_one_stretch():
    t = np.concatenate([np.arange(0, 27, 0.01), np.arange(28, 55, 0.01),
                        np.arange(700, 727, 0.01)])
    sector = np.repeat([1, 2, 27], 2700)
    assert np.unique(stretches(t, sector), return_counts=True)[1].tolist() == [5400, 2700]
    assert len(trial_frequencies(15, 2)) == pytest.approx(2 * len(trial_frequencies(15)), abs=2)


def test_search_finds_an_unannounced_transit_and_then_stops():
    found = search(star())
    assert [row["detected"] for row in found] == [True, False]
    first = found[0]
    assert same_period(first["period"], PERIOD) == 1
    assert abs(phase_time(first["epoch"], PERIOD, EPOCH)) < 0.02
    assert abs(first["depth_ppm"] / 1e6 - DEPTH) < 0.15 * DEPTH
    assert first["n_transits"] == 17 and first["deepest_share"] < 0.2


def test_search_ignores_masked_signals_and_isolated_glitches():
    target = star()
    assert not search(target, known=[(PERIOD, EPOCH, DURATION)])[0]["detected"]
    target["flux"][(target["time"] > 10.0) & (target["time"] < 10.1)] -= 0.05
    found = search(target)
    assert found[0]["detected"] and same_period(found[0]["period"], PERIOD) == 1
    assert not found[1]["detected"]


def test_periods_stay_in_range_and_long_ones_are_found_across_sectors():
    target = star(noise=0.0002)
    t = target["time"]
    flux = 1 + np.random.default_rng(1).normal(0, 0.0002, t.size)
    flux -= 0.003 * (np.abs(phase_time(t, 14.3, 1.1)) < 0.1)
    target["flux"] = flux.astype(np.float32)
    found = search(target)
    assert found[0]["detected"] and same_period(found[0]["period"], 14.3) == 1
    assert found[0]["n_transits"] == 4
    series = prepare(star(), [])
    assert refine(series[0], series[1], series[3], 0.5, 27.0)[0] >= 0.5
    assert refine(series[0], series[1], series[3], 15.0, 27.0)[0] <= 15.0


def test_survey_reads_cached_stars_and_masked_or_inverted_curves_are_empty(tmp_path):
    np.savez_compressed(tmp_path / "7.npz", **star(), star=np.array([10.0, 5700, 4.4, 1.0]))
    found = survey.run(tmp_path, [7, 8], jobs=1)
    assert found.tic.tolist() == [7] and same_period(found.period[0], PERIOD) == 1
    assert 3 < found.planet_radius_earth[0] < 9 and found.sectors_used[0] == 2
    known = {7: [(PERIOD, EPOCH, DURATION)]}
    assert survey.run(tmp_path, [7], known=known, jobs=1).empty
    assert survey.run(tmp_path, [7], known=known, inverted=True, jobs=1).empty


def test_scatter_tells_a_measurable_star_from_a_noise_only_one(tmp_path):
    quiet, faint, variable = star(), star(), star()
    last = faint["sector"] == faint["sector"].max()
    noise = np.random.default_rng(0).normal(0, 3, last.sum())
    faint["flux"][last] = 1 + noise
    variable["flux"] += (0.5 * np.sin(variable["time"])).astype(np.float32)
    for tic, target in ((7, quiet), (8, faint), (9, variable)):
        np.savez_compressed(tmp_path / f"{tic}.npz", **target)
    stars = survey.scatter(tmp_path, [7, 8, 9, 10], jobs=1)
    scatter = stars.scatter
    assert max(scatter[7], scatter[9]) < 0.01 < SEARCH_MAX_SCATTER < 2 < scatter[8]
    assert np.isnan(scatter[10]) and stars.points.tolist() == [quiet["time"].size] * 3 + [0]


def test_a_fake_planet_counts_as_found_only_at_its_own_transit_times():
    planet = dict(period=4.0, epoch=10.0, duration=0.1)
    found = lambda period, epoch: survey.same_transits(dict(period=period, epoch=epoch), planet)
    assert found(4.001, 30.05) and found(2.0, 12.0) and found(8.0, 18.02)
    assert not found(4.0, 12.0)  # a dip the star already had, half an orbit away
    assert not found(8.0, 16.0) and not found(5.0, 10.0)


def test_shares_of_a_search_combine_only_when_complete(tmp_path):
    counts = pd.DataFrame(dict(sample=["hosts", "field"], stars=[2, 5], with_light_curve=[2, 4],
                               searched=[2, 3]))
    for share in (1, 2):
        found = pd.DataFrame(dict(sample="field", tic=[share, share + 10], detected=True,
                                  period=[1.5, 2.5]))
        survey.save_share(tmp_path, share, 3, [100, 101], found, counts)
    with pytest.raises(SystemExit):
        survey.combine_shares(tmp_path, [100, 101])
    survey.save_share(tmp_path, 3, 3, [100, 101], found, counts)
    with pytest.raises(SystemExit):
        survey.combine_shares(tmp_path, [100])
    found, total = survey.combine_shares(tmp_path, [100, 101])
    assert sorted(found.tic) == [1, 2, 2, 11, 12, 12] and found.detected.all()
    assert total.set_index("sample").searched.to_dict() == dict(hosts=6, field=9)


def test_same_period_accepts_harmonics_only():
    assert [same_period(p, 4.0) for p in (4.02, 8.0, 2.0, 12.0, 4.0 / 3, 4.1, 6.0)] == [
        1, 2, 0.5, 3, 1 / 3, None, None]


def test_catalogue_match_prefers_the_most_specific_list():
    catalogue = pd.concat([
        catalogues.entries([7, 7, 9], [3.0, 6.0, 1.0], "pipeline detection", ["a", "b", "c"]),
        catalogues.entries(["7", "x"], [6.0, 2.0], "TOI", ["101.01 CP", "bad"])])
    signals = pd.DataFrame(dict(tic=[7, 7, 7, 8], period=[3.0, 12.0, 5.0, 3.0]))
    out = catalogues.match(signals, catalogue)
    assert out.catalogue.tolist() == ["TOI", "TOI", "", ""]
    assert out.catalogue_name.tolist() == ["101.01 CP", "101.01 CP", "", ""]
    assert out.star_lists.tolist() == ["TOI; pipeline detection"] * 3 + [""]


def signals(n=300, seed=0):
    """Known signals repeat cleanly (low deepest_share); null ones do not."""
    rng = np.random.default_rng(seed)
    known = np.arange(n) % 2 == 0
    table = pd.DataFrame(dict(
        tic=np.arange(n) // 2, period=rng.uniform(1, 10, n), snr=rng.normal(12, 2, n),
        sde=rng.normal(6, 1, n), repeat_snr=rng.normal(9, 1, n),
        deepest_share=np.where(known, 0.1, 0.45) + rng.normal(0, 0.05, n),
        secondary_snr=rng.normal(0, 1, n), rstar=1.0,
        inverted=~known, detected=True, catalogue=np.where(known, "TOI", ""),
        catalogue_name=np.where(known, "1.01 CP", "")))
    table["sample"] = np.where(known, "recovery", "field")
    new = table[known].head(40).assign(inverted=False, catalogue="", catalogue_name="")
    new["sample"] = "field"
    new.loc[new.index[:10], "catalogue"] = "pipeline detection"
    new.loc[new.index[20:], "deepest_share"] = 0.45
    return pd.concat([table, new], ignore_index=True)


def test_ranking_keeps_real_uncatalogued_signals():
    table = signals()
    labelled = pd.DataFrame(dict(
        toi=np.arange(200) + 0.01, tic=np.arange(200), disposition="CP",
        label=np.arange(200) % 2.0, sectors_used=1, snr=10.0,
        secondary_snr=np.where(np.arange(200) % 2, 0.0, 6.0), rstar=1.0))
    scored, found, metrics, _ = candidates.rank(table, labelled, threshold=0.5)
    assert len(scored) == 40 and set(found.tic) == set(range(10, 20))
    assert found.score.is_monotonic_decreasing and found.planet_probability.min() > 0.5
    model, field = metrics.iloc[0], metrics.set_index("sample").loc["field"]
    assert model.roc_auc > 0.95 and model.known_kept > 0.9 > 0.1 > model.null_kept
    assert (field.real_signals, field.already_catalogued, field.candidates) == (20, 10, 10)


def test_ranking_learns_from_fake_planets_and_counts_false_alarms():
    """Fake planets and null signals differ only in a follow-up test, which the model with
    the tests picks up and the model without them cannot."""
    table, rng = signals(), np.random.default_rng(1)
    fake = table[table["sample"] == "recovery"].assign(catalogue="", catalogue_name="")
    fake["sample"] = "injected field"
    fake["tic"] += 1000
    fake["injected_expected_snr"] = rng.uniform(5, 20, len(fake))
    fake["deepest_share"] = 0.45 + rng.normal(0, 0.05, len(fake))
    missed = fake.head(50).assign(detected=False, snr=np.nan, tic=lambda f: f.tic + 1000)
    table = pd.concat([table, fake, missed], ignore_index=True)
    table["dip_share"] = np.where(table.inverted, 0.6, 1.0) + rng.normal(0, 0.05, len(table))
    labelled = pd.DataFrame(dict(
        toi=np.arange(200) + 0.01, tic=np.arange(200), disposition="CP",
        label=np.arange(200) % 2.0, sectors_used=1, snr=10.0,
        secondary_snr=np.where(np.arange(200) % 2, 0.0, 6.0), rstar=1.0))
    scored, found, metrics, injections = candidates.rank(table, labelled, 0.5)
    metrics = metrics.set_index("sample")
    assert metrics.loc["real-signal model", "injected_kept"] > 0.9
    assert metrics.loc["without tests or fake planets", "injected_kept"] < 0.2
    assert metrics.loc["trained on fake planets only", "known_kept"] > 0.9
    by_rate = candidates.rank(table, labelled)[2].set_index("sample")
    assert by_rate.null_kept.iloc[0] <= 0.01 < 0.9 < by_rate.injected_kept.iloc[0]
    assert injections.planets.sum() == 200 and injections.found_and_kept.max() <= 1
    assert abs((injections.found * injections.planets).sum() - 150) < 1e-6
    assert (found.expected_false_alarms == 0).all() and len(found) == 30


def test_ranking_uses_the_network_score_when_the_signals_carry_it():
    """Nothing but the network's score tells real from null here."""
    table, rng = signals(), np.random.default_rng(2)
    table["deepest_share"] = 0.3 + rng.normal(0, 0.05, len(table))
    labelled = pd.DataFrame(dict(
        toi=np.arange(200) + 0.01, tic=np.arange(200), disposition="CP",
        label=np.arange(200) % 2.0, sectors_used=1, snr=10.0,
        secondary_snr=np.where(np.arange(200) % 2, 0.0, 6.0), rstar=1.0))
    training = candidates.real_training(table)
    assert candidates.NETWORK not in candidates.input_names(training, labelled)
    blind = candidates.rank(table, labelled)[2].set_index("sample")
    assert "without the network score" not in blind.index
    table[candidates.NETWORK] = (np.where(table.inverted, 0.1, 0.9)
                                 + rng.normal(0, 0.05, len(table)))
    training = candidates.real_training(table)
    assert candidates.input_names(training, labelled)[-1] == candidates.NETWORK
    assert candidates.NETWORK not in candidates.input_names(training, labelled, network=False)
    scored, found, metrics, _ = candidates.rank(table, labelled)
    metrics = metrics.set_index("sample")
    assert metrics.loc["real-signal model", "known_kept"] > 0.9
    assert metrics.loc["without the network score", "known_kept"] < 0.5
    assert metrics.loc["without the network score", "roc_auc"] == blind.roc_auc.iloc[0]
    assert len(found) == 30 and scored.real_probability.min() > 0.5


def test_real_signal_model_is_the_three_libraries_blended_and_repeats():
    table = signals()
    labelled = pd.DataFrame(dict(
        toi=np.arange(200) + 0.01, tic=np.arange(200), disposition="CP",
        label=np.arange(200) % 2.0, sectors_used=1, snr=10.0,
        secondary_snr=np.where(np.arange(200) % 2, 0.0, 6.0), rstar=1.0))
    training = candidates.real_training(table)
    model, held_out = candidates.real_model(training, labelled)
    assert isinstance(model, methods.Blend) and len(model.models) == 3
    assert np.array_equal(held_out, candidates.real_model(training, labelled)[1])
    no_refit, held_out_only = candidates.real_model(training, labelled, refit=False)
    assert no_refit is None
    np.testing.assert_array_equal(held_out_only, held_out)
    assert roc_auc_score(training.label, held_out) > 0.95


def test_recovery_marks_catalogued_signals_found_blind():
    tois = pd.DataFrame(dict(toi=[1.01, 2.01, 3.01], tic=[1, 2, 3], disposition="CP",
                             period=[3.0, 4.0, 40.0], snr=20.0, n_transits=9))
    found = pd.DataFrame(dict(tic=[1, 2], period=[1.5, 5.0]))
    assert candidates.recovery(tois, found).recovered.tolist() == [True, False]


def test_held_out_check_confirms_a_real_signal_and_rejects_a_wrong_one():
    from src.check import held_out
    target = star(seed=5)
    real = held_out(target, (PERIOD, EPOCH, DURATION), trials=20)
    assert real["new_sectors"] == 2 and real["predicted_snr"] > 30
    assert 0.6 * DEPTH < real["predicted_depth_ppm"] / 1e6 < 1.1 * DEPTH
    assert real["predicted_p_value"] == 1 / 201 and real["refit_p_value"] == 1 / 21
    assert same_period(real["refit_period"], PERIOD) == 1
    gap = np.abs(phase_time(target["time"], 4.7, 2.0)) > 0.1
    unseen = held_out({k: v[gap] for k, v in target.items() if k != "crowding"},
                      (4.7, 2.0, 0.12), known=[(PERIOD, EPOCH, DURATION)], trials=5)
    assert np.isnan(unseen["predicted_snr"]) and np.isnan(unseen["predicted_p_value"])
    wrong = held_out(target, (1.137 * PERIOD, EPOCH, DURATION),
                     known=[(PERIOD, EPOCH, DURATION)], trials=20)
    assert abs(wrong["predicted_snr"]) < 4 and wrong["predicted_p_value"] > 0.02
    assert wrong["refit_p_value"] > 1 / 21


def test_network_scores_are_refused_once_the_signals_change(tmp_path):
    """The same stars and periods with another epoch are other folded light curves."""
    import vet
    signals_path, scores_path = tmp_path / "signals.csv.gz", tmp_path / "scores.csv.gz"
    table = pd.DataFrame(dict(tic=[1, 2], period=[3.0, 4.0], epoch=[0.5, 0.7]))
    table.to_csv(signals_path, index=False)
    vet.write_scores(table[["tic", "period"]].assign(network_score=[0.25, np.nan]),
                     scores_path, signals_path)
    scores = vet.read_scores(scores_path, signals_path)
    assert scores.network_score[0] == 0.25 and scores.network_score.isna()[1]
    table.assign(epoch=[0.6, 0.7]).to_csv(signals_path, index=False)
    with pytest.raises(ValueError, match="vet.py network"):
        vet.read_scores(scores_path, signals_path)
