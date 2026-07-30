"""Geometry and clinical read-outs on the space of Phenofields.

The state space of PHENOFLUX is the cone of unbalanced measures on phenotype
space.  To compare two patient states you need a metric on that cone, and the
right one is *Wasserstein-Fisher-Rao* (WFR): it splits the difference between
two tumours into

    a transport part   — the cells are in different places in phenotype space
    a growth part      — there is more or less tumour

Plain Wasserstein cannot compare measures of different mass, and plain
Euclidean distance between feature vectors cannot see subclonal structure at
all.  Getting this metric right is what lets us *measure* things that are
otherwise rhetorical, such as how much treatment order matters (below).

Implemented here is a cheap, exact-in-1D surrogate: sliced Wasserstein on the
normalised measures plus the Hellinger (Fisher-Rao) distance on total mass,

    d((mu,M),(nu,N))^2  =  SW2(mu_hat, nu_hat)^2  +  lam * (sqrt(M) - sqrt(N))^2

which has the same qualitative structure as WFR and needs no solver.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from . import space
from .field import FieldEnsemble


# ---------------------------------------------------------------- geometry
def _weighted_quantiles(vals: np.ndarray, w: np.ndarray, u: np.ndarray) -> np.ndarray:
    order = np.argsort(vals)
    v, ww = vals[order], w[order]
    c = np.cumsum(ww)
    c = c / max(c[-1], 1e-300)
    idx = np.searchsorted(c, u, side="left")
    return v[np.clip(idx, 0, len(v) - 1)]


def sliced_w2(x1: np.ndarray, w1: np.ndarray, x2: np.ndarray, w2: np.ndarray,
              n_proj: int = 64, n_grid: int = 128, seed: int = 0) -> float:
    """Sliced 2-Wasserstein between two *normalised* weighted point clouds."""
    if w1.sum() <= 1e-12 or w2.sum() <= 1e-12:
        return float("nan")
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=(n_proj, x1.shape[1]))
    theta /= np.linalg.norm(theta, axis=1, keepdims=True)
    theta_t = np.ascontiguousarray(theta.T)     # (D, n_proj)
    u = (np.arange(n_grid) + 0.5) / n_grid
    # np.errstate: BLAS SIMD kernels emit spurious FP warnings on padding lanes
    with np.errstate(all="ignore"):
        p1 = np.ascontiguousarray(x1) @ theta_t     # (P1, n_proj)
        p2 = np.ascontiguousarray(x2) @ theta_t
    tot = 0.0
    for k in range(n_proj):
        q1 = _weighted_quantiles(p1[:, k], w1, u)
        q2 = _weighted_quantiles(p2[:, k], w2, u)
        tot += float(np.mean((q1 - q2) ** 2))
    return float(np.sqrt(tot / n_proj))


def wfr(f1: FieldEnsemble, f2: FieldEnsemble, member: int = 0,
        lam: float = 1.0, seed: int = 0) -> float:
    """WFR-style distance between two digital-patient states."""
    w1, w2 = f1.w[member], f2.w[member]
    M, N = float(w1.sum()), float(w2.sum())
    transport = sliced_w2(f1.x[member], w1, f2.x[member], w2, seed=seed)
    growth = (np.sqrt(max(M, 0.0)) - np.sqrt(max(N, 0.0))) ** 2
    return float(np.sqrt(transport ** 2 + lam * growth))


def wfr_ensemble(f1: FieldEnsemble, f2: FieldEnsemble, lam: float = 1.0) -> np.ndarray:
    return np.array([wfr(f1, f2, e, lam, seed=e) for e in range(f1.E)])


# ------------------------------------------------------- clinical read-outs
PROGRESSION_RATIO = 1.20     # 20% above the burden at diagnosis

# Why measure progression against the burden at DIAGNOSIS rather than against
# the nadir?  A nadir-relative rule (RECIST's usual form) structurally
# penalises any strategy that deliberately allows regrowth, which would rig
# every comparison in this repository against intermittent dosing before a
# single simulation ran.  Measuring against baseline is the convention used in
# the adaptive-therapy modelling literature, it is unambiguous, and it is
# neutral between continuous and intermittent arms.


def progression_time(times: Sequence[float], burden: Sequence[float],
                     censor_at: Optional[float] = None,
                     baseline: float = 1.0) -> float:
    """First time burden exceeds 1.2x the burden at diagnosis.

    Returns `censor_at` (or the final time) if progression never occurs, so
    the value can be used directly in a restricted-mean survival comparison.
    """
    t = np.asarray(times, dtype=float)
    b = np.asarray(burden, dtype=float)
    hit = np.nonzero(b >= PROGRESSION_RATIO * baseline)[0]
    if len(hit):
        return float(t[hit[0]])
    return float(censor_at if censor_at is not None else t[-1])


def progressed_by(times, burden, horizon: float) -> bool:
    return progression_time(times, burden, censor_at=np.inf) <= horizon


def restricted_mean(values: Sequence[float], cap: float) -> float:
    """Restricted mean time-to-progression — the standard way to summarise
    a set of trajectories when some never progress within the horizon."""
    return float(np.mean(np.minimum(np.asarray(values, dtype=float), cap)))


# ------------------------------------------------------------- commutator
def commutator_norm(f: FieldEnsemble, word_a, word_b, dt: float,
                    rng_seed: int = 0) -> float:
    """|| (A after B) - (B after A) || in WFR — how much does ORDER matter?

    This is a genuinely new per-patient statistic.  It is zero for patients
    whose biology makes sequencing irrelevant and large for patients where the
    same two drugs given in the other order lead somewhere else entirely.  It
    is computable *before* treatment starts, from the digital patient alone.
    """
    from . import operators as ops

    fa = f.copy()
    fb = f.copy()
    ops.apply_word(fa, list(word_a) + list(word_b), dt, np.random.default_rng(rng_seed))
    ops.apply_word(fb, list(word_b) + list(word_a), dt, np.random.default_rng(rng_seed))
    return float(np.median(wfr_ensemble(fa, fb)))
