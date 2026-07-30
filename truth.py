"""An independent ground-truth simulator, used only for validation.

If the digital twin were tested against data produced by its own equations,
every result would be circular.  So this module is deliberately a *different*
model of the same biology:

    PHENOFLUX model                 ground truth here
    ------------------------------  ----------------------------------------
    continuous measure, particles   discrete clones with integer-ish cell counts
    Gaussian phenotype diffusion    rare Poisson mutation events spawning clones
    linear dose-response            Hill (saturating) dose-response
    linear immune predation         saturating immune predation
    parameters from the prior       parameters from a 1.6x wider prior

The twin therefore has to track a patient whose mechanism it does not exactly
know — which is the situation any real deployment is in.  Every claim in the
experiments is a claim about performance under model misspecification.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Dict, List, Optional

import numpy as np

from . import observe, operators as ops, space

CELLS_PER_UNIT = 1e9        # cells at burden 1.0
DETECTABLE = 1e4            # clones below this are effectively extinct


@dataclass
class TrueTumor:
    """Ground truth: a set of discrete clones evolving stochastically."""

    x: np.ndarray                    # (C, D) clone phenotypes
    n: np.ndarray                    # (C,)   cell counts
    p: Dict[str, float]              # scalar biology
    immune: float
    tox: float = 0.0
    t: float = 0.0
    mu_rate: float = 4e-9            # mutations per cell per month spawning a clone
    history: List[dict] = dc_field(default_factory=list)

    # ------------------------------------------------------------- factory
    @classmethod
    def sample(cls, rng: np.random.Generator, subtype: str = "hr_positive",
               burden: float = 1.0, n_clones: int = 24,
               spread: float = 1.6,
               traits: Optional[Dict[str, float]] = None) -> "TrueTumor":
        x = space.sample_initial_cloud(rng, (n_clones,), subtype=subtype)
        share = rng.dirichlet(np.full(n_clones, 0.8))
        if traits:
            x[:, space.ANTIGEN] += traits.get("antigen_shift", 0.0)
            x[:, space.ENDO_D] += traits.get("endo_shift", 0.0)
            q = traits.get("resistant_frac0", 0.0)
            if q > 0:
                # one explicit cytotoxic-resistant clone carrying fraction q
                res = x[int(np.argmax(share))].copy()
                res[space.CHEMO_R] = float(rng.beta(6.0, 2.0))
                x = np.vstack([x, res[None, :]])
                share = np.append(share * (1.0 - q), q)
            q2 = traits.get("escape_frac0", 0.0)
            if q2 > 0:
                # ...and one endocrine-escape clone
                esc = x[int(np.argmax(share))].copy()
                esc[space.ENDO_D] = float(rng.beta(2.0, 6.0))
                x = np.vstack([x, esc[None, :]])
                share = np.append(share * (1.0 - q2), q2)
            x = space.clip(x)
        n = share * burden * CELLS_PER_UNIT
        pars = ops.sample_params(rng, 1, spread=spread)
        p = {k: float(v[0]) for k, v in pars.items()}
        if traits:
            p["immune_base"] = max(p["immune_base"] + traits.get("immune_shift", 0.0), 0.05)
            p["r0"] = max(p["r0"] + traits.get("r0_shift", 0.0), 0.05)
        return cls(x=x, n=n, p=p, immune=float(np.clip(p["immune_base"], 0.05, 1.2)))

    # -------------------------------------------------------------- physics
    def burden(self) -> float:
        return float(self.n.sum() / CELLS_PER_UNIT)

    def _fitness(self) -> np.ndarray:
        cost = (1.0 - self.p["cost_R"] * self.x[:, space.CHEMO_R]) * (
            1.0 - self.p["cost_E"] * (1.0 - self.x[:, space.ENDO_D])
        )
        return self.p["r0"] * self.x[:, space.PROLIF] * np.clip(cost, 0.05, None)

    def step(self, action: Dict[str, float], dt: float,
             rng: np.random.Generator) -> None:
        M = self.burden()
        crowd = np.clip(1.0 - M / self.p["K"], -1.0, 1.0)

        # --- toxicity constrains dose exactly as it does for the twin
        headroom = float(np.clip((ops.TOX_CEILING - self.tox) / 0.25, 0.0, 1.0))
        act = {k: v * headroom for k, v in (action or {}).items()}
        d_chemo = act.get("chemo", 0.0)
        d_endo = act.get("endocrine", 0.0)
        d_io = act.get("immuno", 0.0)

        prolif_mult = 1.0 - 0.65 * d_endo * self.x[:, space.ENDO_D]
        birth = self._fitness() * prolif_mult * crowd

        # saturating (Hill) immune predation instead of the twin's linear term
        ag = self.x[:, space.ANTIGEN]
        # NOTE the saturating forms below are normalised to agree with the
        # twin's linear forms at a typical operating point (antigenicity ~0.35,
        # chemo sensitivity ~0.4).  The mismatch is then one of SHAPE, which is
        # the honest kind of misspecification, rather than a global scale error
        # that would make the two models describe different diseases.
        immune_kill = self.p["kappa"] * self.immune * ag / (0.45 + ag) * 0.80

        # Hill dose-response instead of the twin's linear kill
        sens_c = self.x[:, space.PROLIF] * (1.0 - self.x[:, space.CHEMO_R])
        kill_c = self.p["a_chemo"] * d_chemo * sens_c ** 1.4 / 0.4 ** 0.4
        kill_e = self.p["a_endo"] * d_endo * 0.45 * self.x[:, space.ENDO_D]
        kill_i = self.p["a_io"] * d_io * self.immune * ag / (0.35 + ag) * 0.70

        rate = birth - self.p["d0"] - immune_kill - kill_c - kill_e - kill_i
        self.n = self.n * np.exp(np.clip(rate * dt, -40, 40))

        # --- rare mutation events spawn genuinely new clones (the stochastic
        #     part that matters: whether a resistant clone exists at all)
        expected = self.mu_rate * self.n.sum() * dt
        n_new = rng.poisson(max(expected, 0.0))
        if n_new > 0 and self.n.sum() > 0:
            parent_p = self.n / self.n.sum()
            parents = rng.choice(len(self.n), size=int(min(n_new, 8)), p=parent_p)
            for j in parents:
                child = self.x[j] + rng.normal(0, 0.11, space.D)
                # therapy-driven plasticity, as in the twin but with a
                # different functional form
                child[space.CHEMO_R] += 0.18 * d_chemo
                child[space.ANTIGEN] += 0.05 * d_chemo - 0.03 * d_io
                child[space.ENDO_D] -= 0.06 * d_endo
                self.x = np.vstack([self.x, space.clip(child)[None, :]])
                self.n = np.append(self.n, 6.0e4)

        # --- therapy-driven plasticity of existing clones (same qualitative
        #     mechanism as the twin's `push`, different coefficients)
        if d_chemo or d_endo or d_io:
            self.x[:, space.ANTIGEN] += (0.030 * d_chemo - 0.020 * d_io) * dt
            self.x[:, space.CHEMO_R] += 0.025 * d_chemo * dt
            self.x[:, space.ENDO_D] -= 0.010 * d_endo * dt
            self.x = space.clip(self.x)

        # --- prune extinct clones
        keep = self.n > DETECTABLE
        if keep.sum() >= 1:
            self.x, self.n = self.x[keep], self.n[keep]

        # --- host
        self.immune = float(np.clip(
            self.immune * np.exp(-0.30 * d_chemo * dt)
            + (self.p["immune_base"] - self.immune) * self.p["immune_rec"] * dt
            + 0.12 * d_io * dt, 0.0, 1.5))
        # immunological memory, saturating (the twin models it as linear)
        self.p["immune_base"] = float(np.clip(
            self.p["immune_base"] + 0.050 * d_io * dt * (1.0 - self.p["immune_base"] / 1.30),
            0.05, 1.30))
        self.tox = float(np.clip(
            self.tox + (0.10 * d_chemo + 0.02 * d_endo + 0.05 * d_io) * dt - 0.045 * dt,
            0.0, 1.5))
        self.t += dt
        self.history.append(self.summary())

    # --------------------------------------------------------- observation
    def observe(self, rng: np.random.Generator,
                channels: Optional[List[str]] = None) -> Dict[str, float]:
        """Noisy clinical measurements, computed with the same functionals the
        twin uses — the twin sees only these, never the clone list."""
        names = channels or list(observe.CHANNELS)
        M = max(self.burden(), 1e-6)
        wn = self.n / self.n.sum() if self.n.sum() > 0 else self.n
        out = {}
        for nm in names:
            if nm == "imaging_burden":
                out[nm] = float(M * np.exp(rng.normal(0, 0.15)))
            elif nm == "ctdna_resistant":
                frac = float(wn[self.x[:, space.CHEMO_R] > 0.5].sum())
                lg = observe._logit(np.array(frac)) + rng.normal(0, 0.60)
                out[nm] = float(1 / (1 + np.exp(-lg)))
            elif nm == "ki67":
                out[nm] = float(np.clip(
                    (wn * self.x[:, space.PROLIF]).sum() + rng.normal(0, 0.06), 0, 1))
            elif nm == "hr_score":
                out[nm] = float(np.clip(
                    (wn * self.x[:, space.ENDO_D]).sum() + rng.normal(0, 0.08), 0, 1))
        return out

    def summary(self) -> dict:
        M = self.burden()
        wn = self.n / self.n.sum() if self.n.sum() > 0 else self.n
        return {
            "t": self.t,
            "burden": M,
            "n_clones": int(len(self.n)),
            "resistant_frac": float(wn[self.x[:, space.CHEMO_R] > 0.5].sum()),
            "resistant_mass": float(M * wn[self.x[:, space.CHEMO_R] > 0.5].sum()),
            "prolif": float((wn * self.x[:, space.PROLIF]).sum()),
            "immune": self.immune,
            "tox": self.tox,
        }
