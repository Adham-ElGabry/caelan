"""Policies and planning — where decisions emerge from the framework.

Nothing in this module contains clinical rules of thumb.  There is no
hand-coded "give a drug holiday when the tumour shrinks".  The planner does
one thing: it searches over words in the therapy monoid, simulates each word
against the current ensemble of Phenofields, and keeps the one whose futures
are best.  Any strategy that appears (intermittent dosing, sequencing,
holding a drug in reserve) is a *consequence* of the representation, not an
input to it.

The planner is model-predictive: it commits only to the first letter of the
chosen word, then the patient is measured again, the ensemble is assimilated,
and the search is redone.  Planning and adaptation are therefore the same
loop, which is what "the future should immediately change accordingly" means
operationally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from . import metrics, operators as ops, space
from .field import FieldEnsemble

Policy = Callable[[FieldEnsemble, float], ops.Action]


# ------------------------------------------------------------------ policies
def fixed(action: ops.Action) -> Policy:
    """Give the same thing forever — maximum-tolerated-dose style."""
    return lambda f, t: dict(action)


def open_loop(word: Sequence[Tuple[ops.Action, float]]) -> Policy:
    """A pre-specified protocol: (action, duration) letters, then nothing."""
    bounds, acc = [], 0.0
    for a, d in word:
        acc += d
        bounds.append((acc, a))

    def pol(f: FieldEnsemble, t: float) -> ops.Action:
        for end, a in bounds:
            if t < end - 1e-9:
                return dict(a)
        return {}

    return pol


def standard_of_care() -> Policy:
    """A realistic HR+ protocol: 12 months of chemotherapy, then indefinite
    endocrine maintenance.  Fixed in advance, identical for every patient —
    which is precisely the thing PHENOFLUX is being compared against."""
    def pol(f: FieldEnsemble, t: float) -> ops.Action:
        return {"chemo": 1.0} if t < 12.0 else {"endocrine": 1.0}
    return pol


def adaptive(action: ops.Action, stop_at: float = 0.50,
             resume_at: float = 1.00) -> Policy:
    """Containment-style dosing with hysteresis, used only as a BASELINE to
    check that the planner can rediscover this behaviour on its own."""
    state = {"on": True}

    def pol(f: FieldEnsemble, t: float) -> ops.Action:
        m = float(np.median(f.mass()))
        if state["on"] and m <= stop_at:
            state["on"] = False
        elif (not state["on"]) and m >= resume_at:
            state["on"] = True
        return dict(action) if state["on"] else {}

    return pol


def maintenance() -> Policy:
    """Low-toxicity standing therapy — the planner's continuation policy."""
    return lambda f, t: {"endocrine": 1.0}


# ------------------------------------------------------------------ thinning
def thin(f: FieldEnsemble, E_plan: int, P_plan: int,
         rng: np.random.Generator) -> FieldEnsemble:
    """Cheap, mass-preserving reduction of the ensemble for fast rollouts."""
    E_plan = min(E_plan, f.E)
    idx = np.linspace(0, f.E - 1, E_plan).astype(int)
    g = f.subset(idx)
    if P_plan >= f.P:
        return g
    x = np.empty((E_plan, P_plan, space.D))
    w = np.empty((E_plan, P_plan))
    for e in range(E_plan):
        wi = g.w[e]
        tot = wi.sum()
        if tot <= 1e-12:
            x[e] = g.x[e][:P_plan]
            w[e] = 0.0
            continue
        c = np.cumsum(wi) / tot
        u = (rng.random() + np.arange(P_plan)) / P_plan
        sel = np.clip(np.searchsorted(c, u, side="left"), 0, f.P - 1)
        x[e] = g.x[e][sel]
        w[e] = tot / P_plan
    g.x, g.w = x, w
    return g


# ------------------------------------------------------------------- planner
@dataclass
class Planner:
    """Model-predictive search over the therapy monoid."""

    candidates: Sequence[str] = ("hold", "chemo", "endo", "io", "chemo_endo")
    depth: int = 2                 # epochs of committed search
    beam: int = 3
    epoch: float = 2.0             # months per letter
    tail: float = 30.0             # continuation horizon
    dt: float = 0.5                # coarse step for planning rollouts
    E_plan: int = 12
    P_plan: int = 220
    lam_tox: float = 6.0           # months of TTP traded per unit of toxicity
    seed: int = 0

    def _score(self, f: FieldEnsemble, seq: Sequence[str],
               rng: np.random.Generator) -> Tuple[float, dict]:
        g = f.copy()
        gen = ops.FreeGenerator()
        times, burden, tox = [], [], []

        def run(action: ops.Action, dur: float) -> None:
            n = max(1, int(round(dur / self.dt)))
            for _ in range(n):
                ops.step(g, action, self.dt, rng, gen)
                times.append(g.t)
                burden.append(g.mass().copy())
                tox.append(g.tox.copy())

        for name in seq:
            run(ops.ACTIONS[name], self.epoch)
        cont = maintenance()
        t_tail = 0.0
        while t_tail < self.tail - 1e-9:
            run(cont(g, t_tail), self.epoch)
            t_tail += self.epoch

        T = np.array(times) - times[0]
        B = np.array(burden).T          # (E, T)
        X = np.array(tox).T
        cap = float(T[-1])
        ttp = np.array([
            metrics.progression_time(T, B[e], censor_at=cap) for e in range(B.shape[0])
        ])
        rmttp = float(np.mean(ttp))
        tox_pen = float(np.mean(np.max(X, axis=1)))
        score = -rmttp + self.lam_tox * tox_pen
        return score, {"rmttp": rmttp, "tox": tox_pen}

    def plan(self, f: FieldEnsemble) -> Tuple[List[str], dict]:
        """Beam search over treatment words; returns the best word."""
        rng = np.random.default_rng(self.seed)
        g = thin(f, self.E_plan, self.P_plan, rng)
        beam: List[Tuple[float, List[str], dict]] = [(0.0, [], {})]
        for _ in range(self.depth):
            scored = []
            for _, prefix, _info in beam:
                for c in self.candidates:
                    seq = prefix + [c]
                    # common random numbers: same seed for every candidate, so
                    # differences between words are causal, not Monte-Carlo noise
                    s, info = self._score(g, seq, np.random.default_rng(self.seed + 17))
                    scored.append((s, seq, info))
            scored.sort(key=lambda z: z[0])
            beam = scored[: self.beam]
        best = beam[0]
        return best[1], {"score": best[0], **best[2],
                         "considered": [(b[1], round(b[0], 3)) for b in beam]}


def mpc(planner: Optional[Planner] = None) -> Policy:
    """Closed-loop PHENOFLUX policy: replan from the live ensemble each epoch."""
    planner = planner or Planner()
    trace: List[Tuple[float, str, dict]] = []

    def pol(f: FieldEnsemble, t: float) -> ops.Action:
        word, info = planner.plan(f)
        trace.append((t, word[0], info))
        return dict(ops.ACTIONS[word[0]])

    pol.trace = trace  # type: ignore[attr-defined]
    return pol
