"""The Phenofield — PHENOFLUX's replacement for the patient feature vector.

A Phenofield is an *unbalanced measure* over phenotype space:

    mu = sum_i  w_i * delta_{x_i},        M = sum_i w_i = tumour burden

Two things make this different from an embedding vector:

1.  It is a measure, not a point.  Heterogeneity, resistant subclones and
    bimodal responses are represented natively rather than averaged away.
2.  Its total mass is a real quantity (tumour burden) rather than a
    normalisation constant.  Cancer creates and destroys mass, so the state
    space is the space of *unbalanced* measures.  This is why the natural
    geometry is Wasserstein-Fisher-Rao rather than plain Wasserstein
    (see metrics.py).

Around the measure sit two small structured objects that the measure is
coupled to but cannot be reduced to:

    host      the patient's body: immune capacity, accumulated toxicity
    exposure  a memory of what has already been given

Together, (mu, host, exposure) is the *digital patient state*.  The whole
object is what a therapy operator acts on.

Everything is stored in ensemble form with leading axis E, because a single
Phenofield is never enough: the field is only partially observed, so the
representation carries an ensemble of E fields that are all consistent with
the data so far.  E = 1 is a legal special case.

    x         (E, P, D)   particle phenotypes
    w         (E, P)      particle masses; w[e].sum() is member e's burden
    immune    (E,)        immune effector capacity in [0, 1]
    tox       (E,)        accumulated toxicity in [0, 1]
    exposure  (E, T)      cumulative dose-months of each therapy
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Dict, Optional

import numpy as np

from . import space


@dataclass
class FieldEnsemble:
    x: np.ndarray            # (E, P, D)
    w: np.ndarray            # (E, P)
    immune: np.ndarray       # (E,)
    tox: np.ndarray          # (E,)
    exposure: np.ndarray     # (E, n_therapies)
    params: Dict[str, np.ndarray]   # each (E,) — per-member biology
    t: float = 0.0
    nadir: Optional[np.ndarray] = None   # (E,) lowest burden seen
    log: list = dc_field(default_factory=list)

    # ---------------------------------------------------------------- basics
    @property
    def E(self) -> int:
        return self.x.shape[0]

    @property
    def P(self) -> int:
        return self.x.shape[1]

    def mass(self) -> np.ndarray:
        """(E,) tumour burden, in units of the burden at diagnosis."""
        return self.w.sum(axis=1)

    def moment(self, axis: int) -> np.ndarray:
        """(E,) mass-weighted mean of one phenotype axis."""
        m = self.mass()
        num = (self.w * self.x[:, :, axis]).sum(axis=1)
        return np.where(m > 1e-12, num / np.maximum(m, 1e-12), 0.0)

    def fraction_above(self, axis: int, thr: float) -> np.ndarray:
        """(E,) fraction of tumour mass with trait > thr — e.g. resistant fraction."""
        m = self.mass()
        sel = (self.x[:, :, axis] > thr).astype(np.float64)
        num = (self.w * sel).sum(axis=1)
        return np.where(m > 1e-12, num / np.maximum(m, 1e-12), 0.0)

    def mass_above(self, axis: int, thr: float) -> np.ndarray:
        """(E,) absolute mass carrying a trait — the quantity that actually
        matters clinically, because a small *fraction* of resistant cells in a
        large tumour is still a large resistant population."""
        sel = (self.x[:, :, axis] > thr).astype(np.float64)
        return (self.w * sel).sum(axis=1)

    def copy(self) -> "FieldEnsemble":
        return FieldEnsemble(
            x=self.x.copy(),
            w=self.w.copy(),
            immune=self.immune.copy(),
            tox=self.tox.copy(),
            exposure=self.exposure.copy(),
            params={k: v.copy() for k, v in self.params.items()},
            t=self.t,
            nadir=None if self.nadir is None else self.nadir.copy(),
            log=list(self.log),
        )

    def subset(self, idx: np.ndarray) -> "FieldEnsemble":
        """Select (with replacement) a set of ensemble members."""
        return FieldEnsemble(
            x=self.x[idx].copy(),
            w=self.w[idx].copy(),
            immune=self.immune[idx].copy(),
            tox=self.tox[idx].copy(),
            exposure=self.exposure[idx].copy(),
            params={k: v[idx].copy() for k, v in self.params.items()},
            t=self.t,
            nadir=None if self.nadir is None else self.nadir[idx].copy(),
            log=list(self.log),
        )

    # ------------------------------------------------------- particle hygiene
    def ess(self) -> np.ndarray:
        """(E,) effective particle count of each member's cloud."""
        s1 = self.w.sum(axis=1)
        s2 = (self.w ** 2).sum(axis=1)
        return np.where(s2 > 0, s1 ** 2 / np.maximum(s2, 1e-300), 0.0)

    def rejuvenate(self, rng: np.random.Generator, jitter: float = 0.004) -> None:
        """Systematic resampling of degenerate clouds, preserving total mass.

        Multiplicative growth/killing concentrates mass on a few particles.
        Resampling restores resolution where the mass actually is — which is
        exactly where a resistant subclone is emerging — and adds a small
        kernel jitter so resampled copies do not collapse onto identical
        points (regularised particle filter).
        """
        need = self.ess() < 0.5 * self.P
        if not np.any(need):
            return
        for e in np.nonzero(need)[0]:
            w = self.w[e]
            tot = w.sum()
            if tot <= 1e-12:
                continue
            c = np.cumsum(w) / tot
            u = (rng.random() + np.arange(self.P)) / self.P
            idx = np.searchsorted(c, u, side="left")
            idx = np.clip(idx, 0, self.P - 1)
            self.x[e] = space.clip(
                self.x[e][idx] + rng.normal(0.0, jitter, size=(self.P, space.D))
            )
            self.w[e] = np.full(self.P, tot / self.P)

    # ------------------------------------------------------------- reporting
    def summary(self) -> dict:
        return {
            "t": self.t,
            "burden": float(np.median(self.mass())),
            "burden_p10": float(np.percentile(self.mass(), 10)),
            "burden_p90": float(np.percentile(self.mass(), 90)),
            "resistant_frac": float(np.median(self.fraction_above(space.CHEMO_R, 0.5))),
            "resistant_mass": float(np.median(self.mass_above(space.CHEMO_R, 0.5))),
            "prolif": float(np.median(self.moment(space.PROLIF))),
            "endo_dep": float(np.median(self.moment(space.ENDO_D))),
            "antigen": float(np.median(self.moment(space.ANTIGEN))),
            "immune": float(np.median(self.immune)),
            "tox": float(np.median(self.tox)),
        }
