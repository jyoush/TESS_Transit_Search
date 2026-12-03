import sys
import numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
from src.features import phase_time, trend

D = dict(np.load(Path(__file__).parent / "toi266.npz"))
T = D["time"]
SEC = D["sector"]
CAND = (5.83924, 1387.27, 2.208 / 24)


def window(P, E, dur, width):
    return np.abs(phase_time(T, P, E)) < width * dur


def detrend(y, hide, win=1.0):
    return trend(T, y, hide, win)
