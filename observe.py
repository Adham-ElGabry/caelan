"""Observation channels — how a hidden Phenofield becomes clinical data.

Every real measurement of a tumour is a *functional of the field*, and almost
all of them are lossy in a specific, structured way:

    imaging      sees total mass          (a scalar: the whole measure -> R)
    ctDNA        sees a marginal          (mass above a molecular threshold)
    Ki-67        sees a moment            (mass-weighted mean of one axis)
    IHC / RNA    sees another moment

None of them sees the field.  This is the reason the digital patient must be
an *ensemble* of fields rather than one field: the inverse problem is
underdetermined, and the honest representation of "what this patient could be"
is a distribution over fields consistent with all channels so far.

The channels also sit at different biological scales — molecular, cellular,
tissue, clinical.  Requiring a single field to explain all of them at once is
a gluing condition in the sense of a sheaf: local data on overlapping scales
must agree on a global section.  When no field can explain every channel, the
residual mismatch is an *obstruction*, and it is informative rather than
embarrassing: it says the representation is missing something real (an
unmodelled metastatic compartment, a wrong mechanism).  `coherence_obstruction`
below turns that into a number you can plot over time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from . import space
from .field import FieldEnsemble


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


@dataclass
class Channel:
    name: str
    scale: str                                    # molecular / cellular / tissue
    predict: Callable[[FieldEnsemble], np.ndarray]  # (E,) in transformed space
    sd: float
    transform: Callable[[float], float] = lambda v: v

    def loglik(self, y: float, f: FieldEnsemble) -> np.ndarray:
        r = (self.transform(y) - self.predict(f)) / self.sd
        return -0.5 * r ** 2

    def residual(self, y: float, f: FieldEnsemble) -> np.ndarray:
        return (self.transform(y) - self.predict(f)) / self.sd


CHANNELS: Dict[str, Channel] = {
    "imaging_burden": Channel(
        name="imaging_burden",
        scale="tissue",
        predict=lambda f: np.log(np.maximum(f.mass(), 1e-4)),
        sd=0.15,
        transform=lambda v: float(np.log(max(v, 1e-4))),
    ),
    "ctdna_resistant": Channel(
        name="ctdna_resistant",
        scale="molecular",
        predict=lambda f: _logit(f.fraction_above(space.CHEMO_R, 0.5)),
        sd=0.60,
        transform=lambda v: float(_logit(np.array(v))),
    ),
    "ki67": Channel(
        name="ki67",
        scale="cellular",
        predict=lambda f: f.moment(space.PROLIF),
        sd=0.060,
    ),
    "hr_score": Channel(
        name="hr_score",
        scale="molecular",
        predict=lambda f: f.moment(space.ENDO_D),
        sd=0.080,
    ),
}


def observe(f: FieldEnsemble, rng: np.random.Generator, member: int = 0,
            channels: Optional[List[str]] = None) -> Dict[str, float]:
    """Draw a noisy clinical observation from one (ground-truth) field."""
    names = channels or list(CHANNELS)
    one = f.subset(np.array([member]))
    out = {}
    for n in names:
        ch = CHANNELS[n]
        mu = float(ch.predict(one)[0])
        y = mu + rng.normal(0.0, ch.sd)
        if n == "imaging_burden":
            out[n] = float(np.exp(y))
        elif n == "ctdna_resistant":
            out[n] = float(1.0 / (1.0 + np.exp(-y)))
        else:
            out[n] = float(np.clip(y, 0.0, 1.0))
    return out


def total_loglik(f: FieldEnsemble, obs: Dict[str, float]) -> np.ndarray:
    """(E,) log-likelihood of an observation set under every ensemble member."""
    ll = np.zeros(f.E)
    for n, y in obs.items():
        if n in CHANNELS:
            ll += CHANNELS[n].loglik(y, f)
    return ll


def coherence_obstruction(f: FieldEnsemble, obs: Dict[str, float]) -> float:
    """Minimal cross-scale mismatch: can ANY field in the ensemble explain
    every scale at once?  ~1 means the channels glue; >>1 means they do not."""
    if not obs:
        return float("nan")
    res = np.zeros(f.E)
    for n, y in obs.items():
        if n in CHANNELS:
            res += CHANNELS[n].residual(y, f) ** 2
    return float(np.sqrt(np.min(res) / len(obs)))
