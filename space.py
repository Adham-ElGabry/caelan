"""Phenotype space X — the coordinate system every Phenofield lives on.

A Phenofield is a *measure over cell states*, not a vector of patient features.
This module defines what a cell state is.

Each axis is a continuous, biologically interpretable trait in [0, 1].  The
axes are deliberately few and mechanistic: the point of PHENOFLUX is not to
memorise thousands of molecular variables but to carry the small number of
degrees of freedom along which therapy actually applies selective pressure.

Axes
----
0  PROLIF   proliferative drive           (Ki-67-like)
1  CHEMO_R  cytotoxic resistance          (efflux / repair / quiescence)
2  ENDO_D   endocrine-pathway dependence  (ER/PR signalling reliance)
3  ANTIGEN  immune visibility             (neoantigen / MHC presentation)

Extending the space (adding a HER2 axis, a metabolic axis, a spatial
coordinate) requires no change to the rest of the framework: the generator,
the therapy operators and the assimilation step are all written for a generic
D-dimensional phenotype space.
"""

from __future__ import annotations

import numpy as np

PROLIF, CHEMO_R, ENDO_D, ANTIGEN = 0, 1, 2, 3
AXES = ("proliferation", "chemo_resistance", "endocrine_dependence", "antigenicity")
D = len(AXES)

# Phenotypes are confined to the unit cube; traits saturate.
LO, HI = 0.0, 1.0


def clip(x: np.ndarray) -> np.ndarray:
    """Keep particles inside the phenotype cube (reflecting-ish boundary)."""
    return np.clip(x, LO, HI)


def sample_initial_cloud(
    rng: np.random.Generator,
    shape: tuple,
    subtype: str = "hr_positive",
) -> np.ndarray:
    """Draw an initial cloud of cell phenotypes for a newly diagnosed tumour.

    `shape` is (..., P) — any leading batch dimensions are preserved, so this
    can fill a whole ensemble at once.  Returns array of shape (..., P, D).

    The initial cloud is *heterogeneous by construction*: a real tumour at
    diagnosis already contains rare resistant clones, and whether those clones
    exist is the single most important determinant of what therapy should do.
    """
    out = np.empty(shape + (D,), dtype=np.float64)

    if subtype == "hr_positive":
        # Mostly endocrine-dependent, mostly chemo-naive/sensitive,
        # low-to-moderate antigenicity, moderate proliferation.
        out[..., PROLIF] = rng.beta(4.0, 4.0, size=shape)
        out[..., CHEMO_R] = rng.beta(1.2, 9.0, size=shape)   # rare resistant tail
        out[..., ENDO_D] = rng.beta(7.0, 2.0, size=shape)
        out[..., ANTIGEN] = rng.beta(2.0, 5.0, size=shape)
    elif subtype == "triple_negative":
        out[..., PROLIF] = rng.beta(7.0, 2.5, size=shape)
        out[..., CHEMO_R] = rng.beta(1.6, 6.0, size=shape)
        out[..., ENDO_D] = rng.beta(1.2, 8.0, size=shape)
        out[..., ANTIGEN] = rng.beta(3.5, 3.5, size=shape)
    else:
        raise ValueError("unknown subtype %r" % subtype)

    return clip(out)


def describe(x: np.ndarray, w: np.ndarray) -> dict:
    """Mass-weighted summary of a phenotype cloud (for logging / reporting)."""
    tot = float(w.sum())
    if tot <= 0:
        return {a: float("nan") for a in AXES}
    mean = (w[..., None] * x).sum(axis=-2) / tot
    return {AXES[i]: float(mean[i]) for i in range(D)}
