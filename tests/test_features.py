import io

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from src import tess
from src.features import binned, flatten, phase_time, signal_features, views

PERIOD, EPOCH, DURATION, DEPTH = 3.2, 1.1, 0.12, 0.004


def star(seed=0, secondary=0.0, odd_extra=0.0, shift=0.0, noise=0.0005):
    """Two 27-day sectors at two-minute cadence with slow stellar variability."""
    rng = np.random.default_rng(seed)
    t = np.concatenate([np.arange(0, 27, 2 / 1440), np.arange(700, 727, 2 / 1440)])
    x = phase_time(t, PERIOD, EPOCH)
    inside = np.abs(x) < DURATION / 2
    odd = np.round((t - EPOCH) / PERIOD).astype(int) % 2 == 1
    flux = 1 + 0.01 * np.sin(2 * np.pi * t / 6.5) + rng.normal(0, noise, t.size)
    flux -= inside * (DEPTH + odd_extra * odd)
    flux -= secondary * (np.abs(phase_time(t, PERIOD, EPOCH, 0.5)) < DURATION / 2)
    column = 100 + rng.normal(0, 0.002, t.size) + shift * inside
    return dict(time=t, flux=flux.astype(np.float32), column=column.astype(np.float32),
                row=(50 + rng.normal(0, 0.002, t.size)).astype(np.float32),
                sector=np.where(t < 100, 1, 27).astype(np.int16), crowding=np.array([0.98, 0.97]))


def features(**kwargs):
    lc = flatten(star(**kwargs), [(PERIOD, EPOCH, DURATION)])
    return lc, signal_features(lc, PERIOD, EPOCH, DURATION, dict(rstar=1.0, mstar=1.0))


def test_flatten_removes_variability_and_keeps_transit():
    lc, f = features()
    outside = np.abs(phase_time(lc["time"], PERIOD, EPOCH)) > DURATION
    assert np.std(lc["flux"][outside]) < 0.0007
    assert f["depth_ppm"] == pytest.approx(DEPTH * 1e6, rel=0.05)
    assert f["snr"] > 100 and f["n_transits"] == 17
    assert f["shape"] == pytest.approx(1, abs=0.1)
    assert f["odd_even_sigma"] < 5 and abs(f["secondary_snr"]) < 4 and f["centroid_sigma"] < 5
    assert f["planet_radius_earth"] == pytest.approx(np.sqrt(DEPTH) * 109.1, rel=0.03)
    assert 0.3 < f["duration_ratio"] < 1.5


def test_eclipsing_binary_signatures():
    assert features(secondary=0.002)[1]["secondary_snr"] > 20
    assert features(secondary=0.002)[1]["dip_snr"] > 20
    assert features(odd_extra=0.002)[1]["odd_even_sigma"] > 20
    blend = features(shift=0.004)[1]
    assert blend["centroid_sigma"] > 20
    assert blend["centroid_offset_pixels"] == pytest.approx(1, rel=0.1)


def test_other_signals_on_the_star_are_removed():
    target = star()
    lc = flatten(target, [(5.0, 0.3, 0.1), (PERIOD, EPOCH, DURATION)])
    assert not np.any(np.abs(phase_time(lc["time"], PERIOD, EPOCH)) < DURATION / 2)
    assert signal_features(lc, 5.0, 0.3, 0.1)["snr"] < 5


def test_views_are_scaled_to_unit_depth():
    lc, _ = features()
    v = views(lc["time"], lc["flux"], PERIOD, EPOCH, DURATION)
    assert v.shape == (201 + 61 + 61,) and np.all(np.isfinite(v))
    assert v[201:262].min() == pytest.approx(-1)
    assert abs(v[262:]).max() < 0.5


def test_binned_medians_with_uneven_counts_and_empty_bins():
    x = np.array([3.4, 0.2, 2.1, 0.1, 3.2, -1, 3.8, 4.4, 4.6, 5])
    y = np.array([8.0, 5, 5, 1, 2, 100, 4, 6, np.nan, 100], dtype=np.float32)
    np.testing.assert_array_equal(binned(x, y, 0, 5, 5, fill=False),
                                  [3, np.nan, 5, 4, np.nan])
    np.testing.assert_array_equal(binned(x, y, 0, 5, 5), [3, 4, 5, 4, 4])
    np.testing.assert_array_equal(binned(x[:0], y[:0], 0, 5, 5), np.zeros(5))


def test_catalogue_labels_and_urls():
    raw = pd.DataFrame({c: [1.0] * 4 for c in tess.COLUMNS})
    raw["TOI"] = [101.01, 102.01, 103.01, 104.01]
    raw["TFOPWG Disposition"] = ["CP", "FP", "PC", "KP"]
    raw["Epoch (BJD)"] = 2458326.0
    raw["Period (days)"] = [3.0, 3.0, 3.0, 0.05]
    tois = tess.tidy_tois(raw)
    assert tois.label.tolist()[:2] == [1.0, 0.0] and np.isnan(tois.label[2]) and len(tois) == 3
    assert tois.epoch[0] == 1326.0 and tois.duration[0] == pytest.approx(1 / 24)
    assert tess.parse_sectors("1,27,x,67") == [1, 27, 67]
    assert tess.light_curve_url(231663901, 1, "2018206045859", "0120").endswith(
        "/s0001/0000/0002/3166/3901/tess2018206045859-s0001-0000000231663901-0120-s_lc.fits")


def test_read_light_curve_filters_bad_samples():
    n = 500
    quality = np.zeros(n, dtype=np.int32)
    quality[:50] = 8
    flux = np.full(n, 2000.0, dtype=np.float32)
    flux[60] = np.nan
    columns = [fits.Column("TIME", "D", array=np.arange(n) / 720),
               fits.Column("PDCSAP_FLUX", "E", array=flux),
               fits.Column("QUALITY", "J", array=quality),
               fits.Column("MOM_CENTR1", "D", array=np.full(n, 10.0)),
               fits.Column("MOM_CENTR2", "D", array=np.full(n, 20.0))]
    table = fits.BinTableHDU.from_columns(columns)
    table.header["CROWDSAP"] = 0.9
    payload = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(payload)
    lc = tess.read_light_curve(payload.getvalue())
    assert lc["time"].size == n - 51 and np.all(lc["flux"] == 1) and lc["crowding"] == 0.9


def test_incomplete_cache_refreshes_when_new_sectors_appear(tmp_path, monkeypatch):
    part = dict(time=np.arange(200.0), flux=np.ones(200, np.float32),
                column=np.ones(200, np.float32), row=np.ones(200, np.float32), crowding=0.9)
    available, calls = {5}, []

    def fake_get(url, *args, **kwargs):
        sector = int(url.split("/tid/s")[1][:4])
        calls.append(sector)
        if sector not in available:
            raise tess.urllib.error.HTTPError(url, 404, "missing", None, None)
        return sector

    monkeypatch.setattr(tess, "get", fake_get)
    monkeypatch.setattr(tess, "read_light_curve", lambda payload: part)
    stamps = {s: ("2018206045859", "0120") for s in range(1, 9)}
    tess.fetch_target(7, [1, 2], stamps, tmp_path, max_sectors=2)
    assert calls == [1, 2] and tess.load_target(tmp_path, 7) is None
    tess.fetch_target(7, [1, 2], stamps, tmp_path, max_sectors=2)
    assert calls == [1, 2]
    tess.fetch_target(7, [1, 2, 5, 99], stamps, tmp_path, max_sectors=2)
    assert calls == [1, 2, 1, 2, 5]
    assert np.unique(tess.load_target(tmp_path, 7)["sector"]).tolist() == [5]
    available.add(6)
    tess.fetch_target(7, [1, 2, 5, 6, 7], stamps, tmp_path, max_sectors=2)
    assert calls[5:] == [1, 2, 5, 6]
    tess.fetch_target(7, [1, 2, 5, 6, 7, 8], stamps, tmp_path, max_sectors=2)
    assert len(calls) == 9
    tess.fetch_target(8, [6, 5], stamps, tmp_path, max_sectors=2)
    assert calls[9:] == [5, 6] and tess.load_target(tmp_path, 8)["sector"][0] == 5
