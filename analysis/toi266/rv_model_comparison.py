"""Shared RadVel fits for the HIP 8152 velocity analyses."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import radvel
from radvel.mcmc import mcmc
from radvel.utils import Msini

HERE = Path(__file__).parent
BTJD = 2457000.0
TIME_BASE = 2300.0  # BTJD, near the middle of the velocities
STAR_MASS = (0.91, 0.06)  # solar masses, Akana Murphy et al. 2023
EARTHLIKE_MASS = 3.0  # Earth masses, a 1.34 Earth-radius planet of Earth's composition
# Period (d) and transit time (BTJD) of b and c, the adopted ephemerides
KNOWN = {"b": (10.751014, 1393.0855), "c": (19.60562, 1398.2869)}
INSTRUMENTS = ("hires", "espresso")


def candidate():
    """Period and first transit time (BTJD) of the candidate from the TESS fit."""
    fit = json.loads((HERE / "output" / "fit.json").read_text())["density prior"]
    return fit["P"][0], fit["T0_first"][0]


def velocities():
    """Times (BTJD), velocities and errors (m/s) and the instrument of each point."""
    frames = []
    for name, file in zip(INSTRUMENTS, ("hires_polanski2024.csv", "espresso_dace.csv")):
        frame = pd.read_csv(HERE / "rv" / file)
        frames.append(
            pd.DataFrame(
                {
                    "t": frame.bjd - BTJD,
                    "rv": frame.rv_ms - frame.rv_ms.median(),
                    "err": frame.rv_err_ms,
                    "tel": name,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def posterior(
    data, planets, trend=False, eccentric=(), free_time=(), positive=(), period_bounds=None
):
    """A RadVel posterior for planets given as (period, transit time) in order.

    Periods and transit times are held fixed and orbits circular, except the planets
    (numbered from 1) in `free_time`, `period_bounds` and `eccentric`;
    `positive` keeps their K above zero.
    """
    period_bounds = period_bounds or {}
    params = radvel.Parameters(len(planets), basis="per tc secosw sesinw k")
    for i, (period, epoch) in enumerate(planets, 1):
        epoch += round((TIME_BASE - epoch) / period) * period
        params[f"per{i}"] = radvel.Parameter(value=period, vary=i in period_bounds)
        params[f"tc{i}"] = radvel.Parameter(value=epoch, vary=i in free_time)
        params[f"secosw{i}"] = radvel.Parameter(value=0.0, vary=i in eccentric)
        params[f"sesinw{i}"] = radvel.Parameter(value=0.0, vary=i in eccentric)
        params[f"k{i}"] = radvel.Parameter(value=1.0)
    params["dvdt"] = radvel.Parameter(value=0.0, vary=trend)
    params["curv"] = radvel.Parameter(value=0.0, vary=False)
    model = radvel.RVModel(params, time_base=TIME_BASE)
    likes = []
    for tel in data.tel.unique():
        d = data[data.tel == tel]
        like = radvel.likelihood.RVLikelihood(
            model, d.t.to_numpy(), d.rv.to_numpy(), d.err.to_numpy(), suffix="_" + tel
        )
        like.params["gamma_" + tel] = radvel.Parameter(value=0.0)
        like.params["jit_" + tel] = radvel.Parameter(value=2.0)
        likes.append(like)
    post = radvel.posterior.Posterior(radvel.likelihood.CompositeLikelihood(likes))
    for tel in data.tel.unique():
        post.priors.append(radvel.prior.HardBounds("jit_" + tel, 0.0, 20.0))
    for i in eccentric:
        post.priors.append(radvel.prior.EccentricityPrior([i], upperlims=0.6))
    for i, bounds in period_bounds.items():
        post.priors.append(radvel.prior.HardBounds(f"per{i}", *bounds))
    for i in free_time:
        period, epoch = planets[i - 1][0], params[f"tc{i}"].value
        post.priors.append(
            radvel.prior.HardBounds(f"tc{i}", epoch - period / 2, epoch + period / 2)
        )
    for i in positive:
        post.priors.append(radvel.prior.HardBounds(f"k{i}", 0.0, 20.0))
    return post


def best(post):
    """The maximum-likelihood fit and its information criteria."""
    post = radvel.fitting.maxlike_fitting(post, verbose=False)
    like = post.likelihood
    n, k, lnl = len(like.y), len(like.get_vary_params()), like.logprob()
    values = {name: float(post.params[name].value) for name in post.name_vary_params()}
    for name in values:
        if name.startswith("jit"):
            values[name] = abs(values[name])
    return dict(
        n=n,
        free=k,
        lnL=float(lnl),
        bic=float(like.bic()),
        aic=float(2 * k - 2 * lnl),
        aicc=float(like.aic()),
        rms=float(np.std(like.residuals())),
        values=values,
    )


def chains(post, steps, seed):
    """Posterior samples from RadVel's MCMC."""
    np.random.seed(seed)
    post = radvel.fitting.maxlike_fitting(post, verbose=False)
    return mcmc(post, nwalkers=50, nrun=steps, ensembles=4, serial=True, headless=True)


def interval(x):
    low, mid, high = np.percentile(x, [15.87, 50, 84.13])
    return [float(mid), float(mid - low), float(high - mid)]


def mass(k, period, rng):
    """Mass in Earth masses for K draws, with the stellar mass uncertainty; sin i is 1 to 0.1%."""
    return Msini(k, period, rng.normal(*STAR_MASS, len(k)), 0.0)


def radvel_k(mass_earth, period):
    """K in m/s of a circular, edge-on planet of this mass on this star."""
    return float(mass_earth / Msini(1.0, period, STAR_MASS[0], 0.0))
