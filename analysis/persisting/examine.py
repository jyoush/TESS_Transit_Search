"""Examine the candidates that persist in unseen sectors, on every two-minute sector.

For each one: the blind search repeated on all sectors and on the flipped light curve,
then the tests run on the TOI-266 signal (analysis/toi266): each transit and each sector on
its own, odd against even transits, the secondary eclipse, simple aperture photometry, the
centroid, the same test at other phases, and the stars around it.

    python analysis/persisting/examine.py            # all of them
    python analysis/persisting/examine.py 446403723  # one star
"""

import io
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import tess  # noqa: E402
from src.features import flatten, phase_time  # noqa: E402
from src.search import prepare, refine, same_period, search  # noqa: E402

HERE = Path(__file__).parent
CACHE, OUTPUT = HERE / "cache", HERE / "output"
TOI_266 = 164767175  # examined in analysis/toi266
DOUBLE_SIGMA = 5  # odd and even transits this far apart: the period is twice as long
PIXEL = 21.0  # arcseconds
PHASES = np.linspace(0.1, 0.9, 41)
MAST = "https://mast.stsci.edu/api/v0/invoke"
GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"
TCES = "https://exo.mast.stsci.edu/api/v0.1/dvdata/tess/{tic}/"


def persisting():
    """Candidates whose dip is there at the predicted times in sectors the search never used."""
    found = pd.read_csv(ROOT / "results" / "search_candidates.csv")
    checks = pd.read_csv(ROOT / "results" / "search_checks.csv")
    kept = checks[(checks.new_sectors > 0) & (checks.predicted_p_value < 0.05)]
    return found.merge(
        kept[["tic", "period", "predicted_snr", "predicted_p_value"]], on=["tic", "period"]
    )


def sky_matrix(header, shape):
    """Arcseconds east and north per pixel of column and row, at the middle of the aperture."""
    wcs, (rows, columns) = WCS(header), shape
    (ra, dec), (ra1, dec1), (ra2, dec2) = wcs.all_pix2world(
        [[columns / 2, rows / 2], [columns / 2 + 1, rows / 2], [columns / 2, rows / 2 + 1]], 0
    )
    return (
        np.array(
            [
                [(ra1 - ra) * np.cos(np.deg2rad(dec)), (ra2 - ra) * np.cos(np.deg2rad(dec))],
                [dec1 - dec, dec2 - dec],
            ]
        )
        * 3600
    )


def sector_data(payload):
    """One SPOC light curve: both kinds of flux, the centroid, the background, and how the
    detector lies on the sky."""
    with fits.open(io.BytesIO(payload)) as hdul:
        data = hdul[1].data
        to_sky = sky_matrix(hdul[2].header, hdul[2].data.shape)
        time, flux = np.asarray(data["TIME"], float), np.asarray(data["PDCSAP_FLUX"], float)
        sap = np.asarray(data["SAP_FLUX"], float)
        good = (
            (data["QUALITY"] == 0)
            & np.isfinite(time)
            & np.isfinite(flux)
            & np.isfinite(sap)
            & np.isfinite(data["MOM_CENTR1"])
            & np.isfinite(data["MOM_CENTR2"])
        )
        if good.sum() < 100:
            return None
        background = np.asarray(data["SAP_BKG"], float)[good]
        return dict(
            to_sky=to_sky,
            time=time[good],
            flux=flux[good] / np.median(flux[good]),
            sap=sap[good] / np.median(sap[good]),
            sky=1 + background / np.median(sap[good]),
            column=np.asarray(data["MOM_CENTR1"], float)[good],
            row=np.asarray(data["MOM_CENTR2"], float)[good],
        )


def load(tic):
    """Every two-minute sector of a star, downloaded once."""
    path = CACHE / f"{tic}.npz"
    if not path.exists():
        stamps = tess.sector_map(ROOT / "data" / "tess_sectors.json")

        def fetch(sector):
            for _ in range(3):
                try:
                    return sector_data(
                        tess.get(tess.light_curve_url(tic, sector, *stamps[sector]))
                    )
                except urllib.error.HTTPError as error:
                    if error.code == 404:
                        return None
                except OSError:
                    continue
            raise OSError(f"TIC {tic}: sector {sector} could not be fetched")

        with ThreadPoolExecutor(16) as pool:
            parts = [
                (s, p)
                for s, p in zip(sorted(stamps), pool.map(fetch, sorted(stamps)))
                if p is not None
            ]
        arrays = {
            key: np.concatenate([p[key] for _, p in parts])
            for key in parts[0][1]
            if key != "to_sky"
        }
        arrays["to_sky"] = np.array([p["to_sky"] for _, p in parts])  # one per sector, in order
        arrays["sector"] = np.concatenate([np.full(len(p["time"]), s, np.int16) for s, p in parts])
        CACHE.mkdir(exist_ok=True)
        np.savez_compressed(path, **arrays)
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def depth(lc, period, epoch, duration, keep=None, name="flux"):
    """Mean out of transit minus mean in transit, and its error from the scatter."""
    x = np.abs(phase_time(lc["time"], period, epoch))
    keep = np.ones(len(x), bool) if keep is None else keep
    inside, outside = keep & (x < duration / 2), keep & (x > 0.75 * duration) & (x < 3 * duration)
    if inside.sum() < 10 or outside.sum() < 10:
        return np.nan, np.nan
    a, b = lc[name][inside], lc[name][outside]
    return b.mean() - a.mean(), np.sqrt(a.var() / len(a) + b.var() / len(b))


def at_phase(data, signal, others, shift, name="flux"):
    """The light curve detrended with a box masked `shift` periods after the signal."""
    period, epoch, duration = signal
    moved = (period, epoch + shift * period, duration)
    return flatten(dict(data, flux=data[name]), [moved] + others), moved


def harmonics(lc, period, epoch, duration):
    """Amplitudes (ppm) of the sine waves at the period and at half of it, fitted outside
    the dip, and the dip measured after taking them out."""
    t, flux = lc["time"], lc["flux"]
    angle = 2 * np.pi * (t - epoch) / period
    design = np.column_stack(
        [np.ones(len(t)), np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)]
    )
    outside = np.abs(phase_time(t, period, epoch)) > 0.75 * duration
    fit = np.linalg.lstsq(design[outside], flux[outside], rcond=None)[0]
    left = dict(lc, flux=flux - design @ fit + 1)
    return (
        np.hypot(*fit[1:3]) * 1e6,
        np.hypot(*fit[3:5]) * 1e6,
        depth(left, period, epoch, duration),
    )


def shape(lc, period, epoch, duration):
    """The trapezoid that fits the folded dip best: hours from first to last contact, and
    the share of that spent at full depth (near 1 a box, 0 a V)."""
    x = phase_time(lc["time"], period, epoch)
    near = np.abs(x) < 3 * duration
    x, flux = np.abs(x[near]), lc["flux"][near] - 1
    best = (np.inf, np.nan, np.nan)
    for total in duration * np.linspace(0.5, 3, 51):
        for flat in np.linspace(0, 0.95, 20):
            model = np.clip((total / 2 - x) / (total / 2 * (1 - flat)), 0, 1)
            residual = flux - model * (model @ flux) / (model @ model)
            best = min(best, (residual @ residual, total * 24, flat))
    return best[1:]


def source_offsets(lc, signal, to_sky):
    """Where the dimming source is from the centroid in each sector, arcseconds east and
    north, before dividing by the depth.

    A source that dims pushes the photocentre away from itself by its offset times the
    depth, so out of transit minus in transit points at the source.
    """
    shift = np.array(
        [
            [depth(lc, *signal, lc["sector"] == s, name)[0] for name in ("column", "row")]
            for s in np.unique(lc["sector"])
        ]
    )
    return np.einsum("sij,sj->si", to_sky, shift)


def tests(data, signal, others):
    period, epoch, duration = signal
    lc = flatten(data, [signal] + others)
    number = np.round((lc["time"] - epoch) / period).astype(int)
    out = dict(
        period=period,
        epoch=epoch,
        duration_hours=duration * 24,
        sectors=[int(s) for s in np.unique(data["sector"])],
    )
    value, error = depth(lc, *signal)
    out["depth_ppm"], out["depth_error_ppm"] = value * 1e6, error * 1e6

    events = []
    for n in np.unique(number[np.abs(phase_time(lc["time"], period, epoch)) < duration / 2]):
        d, e = depth(lc, *signal, number == n)
        if np.isfinite(d):
            events.append((d, e))
            out.setdefault("each_transit", []).append(
                [round(epoch + n * period, 2), round(d * 1e6), round(e * 1e6)]
            )
    events = np.array(events)
    weight = 1 / events[:, 1] ** 2
    mean = (weight * events[:, 0]).sum() / weight.sum()
    out.update(
        transits=len(events),
        dips=int((events[:, 0] > 0).sum()),
        dips_1_sigma=int((events[:, 0] > events[:, 1]).sum()),
        deepest_share=float((weight * events[:, 0]).max() / (weight * events[:, 0]).sum()),
        transit_chi2=float((weight * (events[:, 0] - mean) ** 2).sum()),
    )

    out["by_sector_ppm"] = {
        int(s): [round(x * 1e6) for x in depth(lc, *signal, lc["sector"] == s)]
        for s in np.unique(lc["sector"])
    }
    odd, even = depth(lc, *signal, number % 2 == 1), depth(lc, *signal, number % 2 == 0)
    out.update(
        odd_ppm=odd[0] * 1e6,
        even_ppm=even[0] * 1e6,
        odd_even_sigma=float(abs(odd[0] - even[0]) / np.hypot(odd[1], even[1])),
    )

    half, moved = at_phase(data, signal, others, 0.5)
    out["secondary_ppm"] = depth(half, *moved)[0] * 1e6
    value, error = depth(at_phase(data, signal, others, 0, "sap")[0], *signal)
    out["sap_ppm"], out["sap_error_ppm"] = value * 1e6, error * 1e6

    out["total_hours"], out["flat_share"] = shape(lc, *signal)

    first, second, (value, error) = harmonics(lc, *signal)
    out.update(wave_ppm=first, half_period_wave_ppm=second, depth_without_waves_ppm=value * 1e6)

    # The same measurements with the box at other phases of the same period.
    to_sky = data["to_sky"][np.isin(np.unique(data["sector"]), np.unique(lc["sector"]))]
    null, shifts, skies = [], [], []
    for shift in PHASES:
        other, moved = at_phase(data, signal, others, shift)
        null.append(depth(other, *moved)[0])
        shifts.append(
            source_offsets(other, moved, to_sky)
            if len(np.unique(other["sector"])) == len(to_sky)
            else to_sky[:, 0] * np.nan
        )
        skies.append(depth(at_phase(data, signal, others, shift, "sky")[0], *moved)[0])
    out["phase_scatter_ppm"] = float(np.nanstd(null) * 1e6)
    out["sigma_against_phases"] = float(out["depth_ppm"] / out["phase_scatter_ppm"])
    out["secondary_sigma"] = float(out["secondary_ppm"] / out["phase_scatter_ppm"])
    # More background in transit is positive.
    sky = -depth(at_phase(data, signal, others, 0, "sky")[0], *signal)[0]
    out["background_sigma"] = float(sky / np.nanstd(skies))

    # Each sector weighted by its scatter at the other phases, combined on the sky. The
    # centroid is of the light in the aperture, so the depth is the uncorrected one.
    fraction = out["sap_ppm"] * 1e-6
    offset = source_offsets(lc, signal, to_sky) / fraction
    spread = np.nanstd(shifts, axis=0) / fraction
    seen = np.isfinite(offset).all(axis=1) & (spread > 0).all(axis=1)
    # East, north and the scatter of each: sectors that disagree mean no single source.
    # All are over the depth in every sector together, as the combined offset is: one
    # sector's depth of a weak signal is within its noise of zero. Where the depth differs
    # between sectors the direction holds and the distance scales with that sector's depth.
    out["centroid_by_sector_arcsec"] = {
        int(s): [round(float(v), 1) if np.isfinite(v) else None for v in (*o, *e)]
        for s, o, e in zip(np.unique(lc["sector"]), offset, spread)
    }
    weight = 1 / spread[seen] ** 2
    mean = (weight * offset[seen]).sum(axis=0) / weight.sum(axis=0)
    error = 1 / np.sqrt(weight.sum(axis=0))
    out.update(
        centroid_offset_arcsec=float(np.hypot(*mean)),
        centroid_sigma=float(np.sqrt(((mean / error) ** 2).sum())),
        centroid_limit_arcsec=float(np.hypot(*mean) + 3 * error.max()),
    )
    return out


def blind(data, flipped=False):
    """What the search finds on every sector together, with nothing masked."""
    flux = 2 - data["flux"] if flipped else data["flux"]

    def number(value):  # JSON has no NaN
        return None if value is None or np.isnan(value) else float(value)

    return [
        dict(
            period=r["period"],
            snr=number(r.get("snr")),
            calibrated_snr=number(r.get("calibrated_snr")),
            detected=bool(r["detected"]),
        )
        for r in search(dict(data, flux=flux.astype(np.float32)))
    ]


def mast(service, params):
    request = dict(service=service, format="json", params=params)
    body = urllib.parse.urlencode(dict(request=json.dumps(request))).encode()
    with urllib.request.urlopen(urllib.request.Request(MAST, data=body), timeout=300) as reply:
        return pd.DataFrame(json.loads(reply.read())["data"])


def pipeline(tic):
    """Period (days) and depth (ppm) of each threshold-crossing event SPOC has on the star."""
    found = []
    for name in json.loads(tess.get(TCES.format(tic=tic) + "tces/", 300))["TCE"]:
        sectors, number = name.split(":")
        header = json.loads(
            tess.get(TCES.format(tic=tic) + f"info/?tce={number}&sector={sectors}", 300)
        )["DV Data Header"]
        found.append(
            dict(
                search=name,
                period=header.get("TPERIOD"),
                depth_ppm=header.get("TDEPTH"),
                epoch=header.get("TEPOCH"),
            )
        )
    return found


def gaia_table(query):
    url = (
        GAIA
        + "?"
        + urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=query))
    )
    return pd.read_csv(io.BytesIO(tess.get(url, 300)), dtype={"source_id": str})


def gaia(ra, dec):
    """What Gaia DR3 says of the brightest source within 5 arcseconds, with the orbit or
    acceleration it has fitted if it lists the star as not single."""
    query = (
        "SELECT TOP 1 g.source_id, g.ruwe, g.non_single_star, g.phot_variable_flag, "
        "g.radial_velocity_error, g.rv_nb_transits, c.best_class_name "
        "FROM gaiadr3.gaia_source AS g LEFT JOIN gaiadr3.vari_classifier_result AS c "
        "ON c.source_id = g.source_id WHERE 1 = CONTAINS(POINT(g.ra, g.dec), "
        f"CIRCLE({ra}, {dec}, {5 / 3600})) ORDER BY g.phot_g_mean_mag"
    )
    found = gaia_table(query)
    if not len(found):
        return {}
    out = {k: None if pd.isna(v) else v for k, v in found.iloc[0].items()}
    if out["non_single_star"]:
        orbit = gaia_table(
            "SELECT nss_solution_type, period, eccentricity FROM "
            f"gaiadr3.nss_two_body_orbit WHERE source_id = {out['source_id']}"
        )
        moving = gaia_table(
            "SELECT nss_solution_type FROM gaiadr3.nss_acceleration_astro "
            f"WHERE source_id = {out['source_id']}"
        )
        out["solutions"] = orbit.to_dict("records") + moving.to_dict("records")
    return out


def surroundings(tic, depth_ppm):
    """The star in the TESS Input Catalog and in Gaia, and the stars within three pixels
    bright enough to make the dip if they were eclipsed completely."""
    star = mast(
        "Mast.Catalogs.Filtered.Tic",
        dict(columns="*", filters=[dict(paramName="ID", values=[str(tic)])]),
    ).iloc[0]
    near = mast("Mast.Catalogs.Tic.Cone", dict(ra=star.ra, dec=star.dec, radius=3 * PIXEL / 3600))
    near = near[near.ID.astype(int) != tic]
    faintest = star.Tmag - 2.5 * np.log10(depth_ppm * 1e-6)
    able = near[near.Tmag < faintest].sort_values("dstArcSec")

    def listed(stars):
        return [
            dict(tic=int(r.ID), arcsec=round(float(r.dstArcSec), 1), tmag=round(float(r.Tmag), 2))
            for r in stars.itertuples()
        ]

    return dict(
        tmag=float(star.Tmag),
        teff=float(star.Teff),
        radius=float(star.rad),
        mass=float(star.mass),
        distance_pc=float(star.d),
        stars_within_63_arcsec=len(near),
        faintest_able_tmag=float(faintest),
        able_stars=len(able),
        nearest_able=listed(able.head(3)),
        brightest_able=listed(able.sort_values("Tmag").head(3)),
        pipeline=pipeline(tic),
        gaia=gaia(star.ra, star.dec),
    )


def examine(row, others):
    data = load(int(row.tic))
    series = prepare(data, others)
    longest = max(np.ptp(series[0][series[2] == s]) for s in np.unique(series[2]))
    signal = refine(series[0], series[1], series[3], row.period, longest)
    out = dict(
        tic=int(row.tic), search_period=row.period, masked=others, **tests(data, signal, others)
    )
    if out["odd_even_sigma"] > DOUBLE_SIGMA:
        # Only every other event is this deep: measure again at twice the period.
        period, epoch, duration = signal
        deeper = epoch + period * (out["odd_ppm"] > out["even_ppm"])
        out["twice_the_period"] = tests(data, (2 * period, deeper, duration), others)
    out["blind"], out["blind_flipped"] = blind(data), blind(data, flipped=True)
    out["recovered"] = any(same_period(s["period"], signal[0]) for s in out["blind"])
    out["star"] = surroundings(int(row.tic), out.get("twice_the_period", out)["depth_ppm"])
    return out


def main():
    rows = persisting()
    signals = pd.read_csv(ROOT / "data" / "search_signals.csv.gz", low_memory=False)
    wanted = [int(a) for a in sys.argv[1:]] or [t for t in rows.tic if t != TOI_266]
    OUTPUT.mkdir(exist_ok=True)
    for row in rows[rows.tic.isin(wanted)].itertuples():
        # Other detections on the same star are masked, as the search masked them.
        same = signals[
            (signals.tic == row.tic)
            & ~signals.inverted
            & (signals.detected == True)  # noqa: E712
            & signals["sample"].isin(["hosts", "field"])
            & (signals.period != row.period)
        ]
        others = [(r.period, r.epoch, r.duration_hours / 24) for r in same.itertuples()]
        result = examine(row, others)
        text = json.dumps(result, indent=1, default=float, allow_nan=False)
        (OUTPUT / f"{row.tic}.json").write_text(text)
        print(text, flush=True)


if __name__ == "__main__":
    main()
