"""The Digital Patient — an ensemble of Phenofields under continual revision.

This is the object a clinician would actually hold.  It is not a prediction
and not a score.  It is a *live population of hypotheses* about what the
patient's tumour is, each one a full field with its own biology, all of them
consistent with everything measured so far.

Three verbs define it:

    advance      run the biology forward under an action (operators act)
    assimilate   fold in a new measurement (the representation is revised)
    branch       ask "what if" — generate several futures at once

`assimilate` is the step that makes the twin *adaptive* rather than static.
It reweights and resamples the ensemble by likelihood, so members that failed
to anticipate the new scan die out and members that captured the emerging
resistant clone multiply.  Nothing is retrained; the representation itself
carries the learning.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from . import metrics, observe, operators as ops, space
from .field import FieldEnsemble

Policy = Callable[[FieldEnsemble, float], ops.Action]


def sample_traits(rng: np.random.Generator) -> Dict[str, float]:
    """Draw the few patient-level facts that make one tumour differ from
    another in ways that change what treatment should do.

    These are deliberately the axes clinicians already argue about: is the
    tumour immunologically hot or cold, how big is the resistant reservoir at
    diagnosis, how strong is the host's immune system, how fast is the disease.
    """
    return {
        "antigen_shift": float(rng.uniform(-0.22, 0.35)),
        "resistant_frac0": float(10 ** rng.uniform(-2.5, -0.70)),  # 0.3%-20%
        "escape_frac0": float(10 ** rng.uniform(-3.0, -0.85)),     # endocrine-escape
                                                                   # subclone (ESR1-like)
        "immune_shift": float(rng.normal(0.0, 0.16)),
        "r0_shift": float(rng.normal(0.05, 0.10)),
        "endo_shift": float(rng.uniform(-0.20, 0.20)),
    }


def blur_traits(traits: Dict[str, float], rng: np.random.Generator) -> Dict[str, float]:
    """What the clinic actually knows at diagnosis: the traits, measured badly.

    The twin is built from these blurred values, never from the true ones —
    otherwise every experiment would be testing a model that had been handed
    the answer.
    """
    return {
        "antigen_shift": traits["antigen_shift"] + float(rng.normal(0, 0.10)),
        "resistant_frac0": float(np.clip(
            traits["resistant_frac0"] * np.exp(rng.normal(0, 0.9)), 1e-4, 0.4)),
        "escape_frac0": float(np.clip(
            traits["escape_frac0"] * np.exp(rng.normal(0, 0.9)), 1e-5, 0.4)),
        "immune_shift": traits["immune_shift"] + float(rng.normal(0, 0.08)),
        "r0_shift": traits["r0_shift"] + float(rng.normal(0, 0.06)),
        "endo_shift": traits["endo_shift"] + float(rng.normal(0, 0.08)),
    }


def _apply_traits(x: np.ndarray, traits: Optional[Dict[str, float]],
                  rng: np.random.Generator) -> np.ndarray:
    if not traits:
        return x
    x = x.copy()
    x[..., space.ANTIGEN] += traits.get("antigen_shift", 0.0)
    x[..., space.ENDO_D] += traits.get("endo_shift", 0.0)
    n = x.shape[-2]
    q = traits.get("resistant_frac0", None)
    if q:
        # seed an explicit cytotoxic-resistant subclone holding fraction q
        k = max(1, int(round(q * n)))
        idx = rng.choice(n, size=k, replace=False)
        x[..., idx, space.CHEMO_R] = rng.beta(6.0, 2.0, size=x.shape[:-2] + (k,))
    q2 = traits.get("escape_frac0", None)
    if q2:
        # ...and an endocrine-escape subclone (hormone-independent, ESR1-like)
        k2 = max(1, int(round(q2 * n)))
        idx2 = rng.choice(n, size=k2, replace=False)
        x[..., idx2, space.ENDO_D] = rng.beta(2.0, 6.0, size=x.shape[:-2] + (k2,))
    return space.clip(x)


def make_ensemble(rng: np.random.Generator, E: int = 48, P: int = 500,
                  subtype: str = "hr_positive", burden: float = 1.0,
                  spread: float = 1.0,
                  traits: Optional[Dict[str, float]] = None) -> FieldEnsemble:
    x = space.sample_initial_cloud(rng, (E, P), subtype=subtype)
    x = _apply_traits(x, traits, rng)
    w = np.full((E, P), burden / P)
    params = ops.sample_params(rng, E, spread=spread)
    if traits:
        params["immune_base"] = np.maximum(
            params["immune_base"] + traits.get("immune_shift", 0.0), 0.05)
        params["r0"] = np.maximum(params["r0"] + traits.get("r0_shift", 0.0), 0.05)
    return FieldEnsemble(
        x=x,
        w=w,
        immune=np.clip(params["immune_base"] + rng.normal(0, 0.05, E), 0.05, 1.2),
        tox=np.zeros(E),
        exposure=np.zeros((E, len(ops.THERAPIES))),
        params=params,
        nadir=w.sum(axis=1),
    )


# ---------------------------------------------------------------------------


@dataclass
class Trajectory:
    times: np.ndarray            # (T,)
    burden: np.ndarray           # (E, T)
    resistant_mass: np.ndarray   # (E, T)
    tox: np.ndarray              # (E, T)
    actions: List[str]           # one label per epoch
    final: Optional[FieldEnsemble] = None

    def median_burden(self) -> np.ndarray:
        return np.median(self.burden, axis=0)

    def ttp(self, cap: float) -> np.ndarray:
        """(E,) time to progression for each ensemble member."""
        return np.array([
            metrics.progression_time(self.times, self.burden[e], censor_at=cap)
            for e in range(self.burden.shape[0])
        ])


def rollout(f: FieldEnsemble, policy: Policy, horizon: float,
            rng: np.random.Generator, dt: float = 0.25, epoch: float = 2.0,
            keep_final: bool = False) -> Trajectory:
    """Simulate the ensemble forward under a (possibly closed-loop) policy."""
    f = f.copy()
    gen = ops.FreeGenerator()
    times, burden, rmass, tox, actions = [], [], [], [], []
    t0 = f.t
    n_epochs = int(round(horizon / epoch))
    steps = max(1, int(round(epoch / dt)))
    for _ in range(n_epochs):
        action = policy(f, f.t - t0)
        actions.append(_label(action))
        for _ in range(steps):
            ops.step(f, action, dt, rng, gen)
            times.append(f.t - t0)
            burden.append(f.mass().copy())
            rmass.append(f.mass_above(space.CHEMO_R, 0.5).copy())
            tox.append(f.tox.copy())
    return Trajectory(
        times=np.array(times),
        burden=np.array(burden).T,
        resistant_mass=np.array(rmass).T,
        tox=np.array(tox).T,
        actions=actions,
        final=f if keep_final else None,
    )


def _label(a: ops.Action) -> str:
    if not a:
        return "hold"
    return "+".join("%s%.1f" % (k, v) for k, v in sorted(a.items()))


# ---------------------------------------------------------------------------


@dataclass
class DigitalPatient:
    field: FieldEnsemble
    rng: np.random.Generator
    dt: float = 0.25
    history: List[dict] = dc_field(default_factory=list)
    obs_log: List[Tuple[float, dict]] = dc_field(default_factory=list)
    obstruction: List[Tuple[float, float]] = dc_field(default_factory=list)

    @classmethod
    def at_diagnosis(cls, rng: np.random.Generator, E: int = 48, P: int = 500,
                     subtype: str = "hr_positive", burden: float = 1.0,
                     traits: Optional[Dict[str, float]] = None) -> "DigitalPatient":
        return cls(field=make_ensemble(rng, E, P, subtype, burden, traits=traits), rng=rng)

    # ------------------------------------------------------------- evolution
    def advance(self, action: ops.Action, duration: float) -> None:
        n = max(1, int(round(duration / self.dt)))
        gen = ops.FreeGenerator()
        for _ in range(n):
            ops.step(self.field, action, self.dt, self.rng, gen)
            self.history.append(self.field.summary())

    # ---------------------------------------------------------- assimilation
    def assimilate(self, obs: Dict[str, float], param_jitter: float = 0.15,
                   field_jitter: float = 0.006) -> dict:
        """Fold a new measurement into the representation.

        Two-part analysis, and the split is dictated by the geometry of the
        state space (see metrics.py).  A Phenofield can be wrong in two
        independent ways, and each needs its own kind of correction:

            wrong AMOUNT of tumour   -> a Fisher-Rao move: rescale mass,
                                        leave composition untouched
            wrong KIND of tumour     -> a transport move: shift particles
                                        through phenotype space, leave mass
                                        untouched

        Doing only the first is a Kalman filter on a scalar and forgets the
        subclones; doing only the second cannot fix a tumour that is simply
        bigger than expected.  WFR geometry says do both, and says exactly how
        they decouple.  Everything before the analysis is the usual
        importance-resampling step over ensemble members, which is what
        selects the *mechanisms* (parameters) that survive.

        Returns diagnostics: ensemble health (ESS) and whether the scales
        could be glued into one consistent field (obstruction).
        """
        f = self.field
        ll = observe.total_loglik(f, obs)
        w = np.exp(ll - ll.max())
        w /= w.sum()
        ess = float(1.0 / np.sum(w ** 2))

        obstruction = observe.coherence_obstruction(f, obs)
        self.obs_log.append((f.t, dict(obs)))
        self.obstruction.append((f.t, obstruction))

        # --- (1) select mechanisms: systematic resampling of members
        c = np.cumsum(w)
        u = (self.rng.random() + np.arange(f.E)) / f.E
        idx = np.clip(np.searchsorted(c, u, side="left"), 0, f.E - 1)
        g = f.subset(idx)

        # --- (2) Fisher-Rao analysis on total mass
        if "imaging_burden" in obs:
            ch = observe.CHANNELS["imaging_burden"]
            pred = ch.predict(g)                      # log-mass, (E,)
            y = ch.transform(obs["imaging_burden"])
            k = self._gain(pred, ch.sd)
            delta = k * (y - pred)
            g.w *= np.exp(delta)[:, None]             # mass only, shape kept

        # --- (3) transport analysis on composition
        for name, axis in (("ki67", space.PROLIF), ("hr_score", space.ENDO_D)):
            if name in obs:
                ch = observe.CHANNELS[name]
                pred = ch.predict(g)
                k = self._gain(pred, ch.sd)
                shift = np.clip(k * (obs[name] - pred), -0.15, 0.15)
                g.x[:, :, axis] += shift[:, None]

        if "ctdna_resistant" in obs:
            ch = observe.CHANNELS["ctdna_resistant"]
            pred = ch.predict(g)                      # logit space
            y = ch.transform(obs["ctdna_resistant"])
            k = self._gain(pred, ch.sd)
            # first-order transport correction: a logit-scale innovation maps
            # to a small rigid translation along the resistance axis
            shift = np.clip(0.10 * k * (y - pred), -0.10, 0.10)
            g.x[:, :, space.CHEMO_R] += shift[:, None]

        g.x = space.clip(g.x + self.rng.normal(0, field_jitter, g.x.shape))

        # --- (4) inflation: resampled duplicates must not freeze the ensemble.
        # Without this the twin becomes overconfident after a few visits and
        # stops being able to revise itself — the exact failure mode that makes
        # static models static.
        for k_name in g.params:
            _, sd = ops.PRIOR[k_name]
            g.params[k_name] = np.maximum(
                g.params[k_name] + self.rng.normal(0, sd * param_jitter, g.E), 1e-3
            )
        self.field = g
        return {"ess": ess, "ess_frac": ess / f.E, "obstruction": obstruction,
                "t": f.t, "obs": dict(obs)}

    @staticmethod
    def _gain(pred: np.ndarray, sd_obs: float, min_spread: float = 2.0) -> np.ndarray:
        """Ensemble-Kalman gain with variance inflation.

        The ensemble spread is floored at `min_spread` x the observation noise
        before computing the gain.  A collapsed ensemble would otherwise report
        near-zero forecast variance, take a near-zero gain, and ignore data
        that contradicts it — divergence, the classic filter failure.
        """
        var_p = float(np.var(pred))
        var_p = max(var_p, (min_spread * sd_obs) ** 2)
        return np.full(pred.shape, var_p / (var_p + sd_obs ** 2))

    # -------------------------------------------------------------- futures
    def forecast(self, policy: Policy, horizon: float, epoch: float = 2.0,
                 seed: Optional[int] = None, keep_final: bool = False) -> Trajectory:
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        return rollout(self.field, policy, horizon, rng, self.dt, epoch, keep_final)

    def branch(self, policies: Dict[str, Policy], horizon: float,
               epoch: float = 2.0, seed: int = 0) -> Dict[str, Trajectory]:
        """Generate several competing futures from the SAME present state.

        This is the operation a prediction model structurally cannot perform:
        every branch shares one digital patient and differs only in the
        operator word applied to it.
        """
        return {
            name: self.forecast(pol, horizon, epoch, seed=seed + i, keep_final=True)
            for i, (name, pol) in enumerate(policies.items())
        }

    def summary(self) -> dict:
        return self.field.summary()
