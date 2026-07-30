"""Generators and therapy operators.

This module is where PHENOFLUX's central claim lives: **a therapy is not an
input feature, it is an operator on the patient state.**

There are two kinds of object here.

`FreeGenerator`
    The uncontrolled evolution of the field.  It is a Feynman-Kac generator:
    particles are *transported* through phenotype space (mutation, plasticity)
    while their masses are *reweighted* by a growth/killing potential
    (proliferation, apoptosis, immune predation, competition for space).
    Transport + reweighting is exactly the structure of tumour evolution:
    what a clone *is* changes, and how much of it there *is* changes, and the
    two are coupled through fitness.

`Therapy`
    An operator that modifies the generator itself.  Crucially, the three
    therapy classes implemented here act on three structurally different parts
    of the system, which is the clearest demonstration that "treatment as a
    feature" is the wrong abstraction:

        CHEMO  acts on the MEASURE     — a killing potential, removes mass
                                         preferentially where sensitivity is high
        ENDO   acts on the GENERATOR   — cytostatic, it changes the growth
                                         operator rather than removing mass
        IO     acts on the HOST        — it raises immune capacity, and the
                                         immune term is itself part of the
                                         generator

A feature vector cannot express that distinction.  An operator algebra can.

Because CHEMO depletes `immune` while raising `antigenicity`, and IO's
efficacy is proportional to `immune * antigenicity`, these operators **do not
commute**.  Non-commutativity is not a modelling artefact bolted on to
represent "sequencing matters" — it falls out of the mechanism, and its size
is computable per patient (see metrics.commutator_norm).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from . import space
from .field import FieldEnsemble

# ---------------------------------------------------------------------------
# Parameters of the biology.  Each is sampled per ensemble member, so the
# digital patient carries uncertainty about its own mechanism, not just about
# its state.
# ---------------------------------------------------------------------------

PRIOR = {
    # name          mean     sd
    "r0":          (0.55,   0.100),   # max proliferation rate  (1/month)
    "K":           (2.20,   0.350),   # carrying capacity (relative burden)
    "d0":          (0.050,  0.012),   # baseline death rate
    "cost_R":      (0.350,  0.080),   # fitness cost of cytotoxic resistance
    "cost_E":      (0.220,  0.060),   # fitness cost of endocrine independence
    "sigma":       (0.020,  0.006),   # phenotype diffusion (mutation/plasticity)
    "kappa":       (0.250,  0.060),   # immune killing coefficient
    "a_chemo":     (0.900,  0.150),   # max cytotoxic kill rate
    "a_endo":      (0.350,  0.080),   # max endocrine kill rate
    "a_io":        (1.300,  0.250),   # max immunotherapy kill rate
    "induce_R":    (0.030,  0.010),   # therapy-induced resistance drift
    "immune_base": (0.600,  0.100),   # host immune set-point
    "immune_rec":  (0.045,  0.012),   # immune recovery rate toward set-point
}

PARAM_NAMES = tuple(PRIOR.keys())


def sample_params(rng: np.random.Generator, E: int, spread: float = 1.0) -> Dict[str, np.ndarray]:
    """Draw per-member biology.  `spread` widens the prior; the ground-truth
    simulator is drawn with spread > 1 so that the model is *misspecified*
    relative to the patient it is asked to track."""
    out = {}
    for k, (mu, sd) in PRIOR.items():
        v = rng.normal(mu, sd * spread, size=E)
        out[k] = np.maximum(v, 1e-3)
    return out


# ---------------------------------------------------------------------------
# Free evolution
# ---------------------------------------------------------------------------


@dataclass
class FreeGenerator:
    """Uncontrolled tumour evolution: transport + reweighting."""

    def fitness(self, f: FieldEnsemble) -> np.ndarray:
        """(E, P) intrinsic replication rate of each phenotype.

        Resistance is not free.  A cell that has bought cytotoxic resistance
        proliferates more slowly, and a cell that has escaped endocrine
        dependence has given up a growth pathway.  These two costs are what
        make competition between subclones a *usable* therapeutic lever: they
        are the reason a sensitive population can suppress a resistant one.
        """
        p = f.params
        prolif = f.x[:, :, space.PROLIF]
        res = f.x[:, :, space.CHEMO_R]
        endo = f.x[:, :, space.ENDO_D]
        cost = (1.0 - p["cost_R"][:, None] * res) * (
            1.0 - p["cost_E"][:, None] * (1.0 - endo)
        )
        return p["r0"][:, None] * prolif * np.clip(cost, 0.05, None)

    def rates(
        self, f: FieldEnsemble, mods: "Modification"
    ) -> np.ndarray:
        """(E, P) net exponential growth rate of particle mass."""
        p = f.params
        M = f.mass()[:, None]
        crowding = np.clip(1.0 - M / p["K"][:, None], -1.0, 1.0)
        birth = self.fitness(f) * mods.prolif_mult * crowding
        immune_pred = (
            p["kappa"][:, None] * f.immune[:, None] * f.x[:, :, space.ANTIGEN]
        )
        return birth - p["d0"][:, None] - immune_pred - mods.kill

    def step(
        self,
        f: FieldEnsemble,
        dt: float,
        rng: np.random.Generator,
        mods: Optional["Modification"] = None,
    ) -> None:
        """Advance the whole digital patient by dt months, in place."""
        if mods is None:
            mods = Modification.none(f)

        # --- reweighting (Feynman-Kac potential): mass is created and killed
        rate = self.rates(f, mods)
        f.w *= np.exp(np.clip(rate * dt, -40.0, 40.0))

        # --- transport: phenotypes drift and diffuse
        p = f.params
        noise = rng.normal(size=f.x.shape) * (p["sigma"][:, None, None] * np.sqrt(dt))
        f.x = space.clip(f.x + mods.push * dt + noise)

        # --- host state
        f.immune = np.clip(
            f.immune * mods.immune_mult
            + (p["immune_base"] - f.immune) * p["immune_rec"] * dt
            + mods.immune_add * dt,
            0.0,
            1.5,
        )
        # immunological memory: IO does not just act while it is given, it
        # moves the host's set-point, so its effect outlives the exposure
        p["immune_base"] = np.clip(p["immune_base"] + mods.base_add * dt, 0.05, 1.30)
        f.tox = np.clip(f.tox + mods.tox_rate * dt - 0.045 * dt, 0.0, 1.5)

        f.t += dt
        m = f.mass()
        f.nadir = m.copy() if f.nadir is None else np.minimum(f.nadir, m)
        f.rejuvenate(rng)


# ---------------------------------------------------------------------------
# Therapy operators
# ---------------------------------------------------------------------------


@dataclass
class Modification:
    """What an operator does to the generator over one interval.

    Every therapy returns one of these, and combinations are *summed* — so
    concurrent therapy is addition in the modification algebra, while
    sequential therapy is composition of the resulting flow maps.
    """

    kill: np.ndarray          # (E, P) extra death rate
    prolif_mult: np.ndarray   # (E, P) multiplier on the growth operator
    push: np.ndarray          # (E, P, D) induced phenotypic drift
    tox_rate: np.ndarray      # (E,)
    immune_mult: np.ndarray   # (E,) multiplicative (per step) immune effect
    immune_add: np.ndarray    # (E,) additive immune effect rate
    base_add: np.ndarray      # (E,) drift of the immune SET-POINT (memory)

    @staticmethod
    def none(f: FieldEnsemble) -> "Modification":
        E, P = f.E, f.P
        return Modification(
            kill=np.zeros((E, P)),
            prolif_mult=np.ones((E, P)),
            push=np.zeros((E, P, space.D)),
            tox_rate=np.zeros(E),
            immune_mult=np.ones(E),
            immune_add=np.zeros(E),
            base_add=np.zeros(E),
        )

    def __add__(self, other: "Modification") -> "Modification":
        return Modification(
            kill=self.kill + other.kill,
            prolif_mult=self.prolif_mult * other.prolif_mult,
            push=self.push + other.push,
            tox_rate=self.tox_rate + other.tox_rate,
            immune_mult=self.immune_mult * other.immune_mult,
            immune_add=self.immune_add + other.immune_add,
            base_add=self.base_add + other.base_add,
        )


@dataclass
class Therapy:
    name: str
    tox_rate: float
    apply_fn: Callable[[FieldEnsemble, float, float], Modification]

    def __call__(self, f: FieldEnsemble, dose: float, dt: float) -> Modification:
        return self.apply_fn(f, dose, dt)


def _chemo(f: FieldEnsemble, dose: float, dt: float) -> Modification:
    """Cytotoxic chemotherapy — acts on the MEASURE.

    Kills in proportion to proliferation and sensitivity, so it removes mass
    from exactly the region of phenotype space that is fittest in the absence
    of treatment.  Side effects: it depletes the host immune compartment
    (lymphodepletion) and raises antigenicity of survivors (immunogenic cell
    death).  Both of these change what a *later* immunotherapy operator does.
    """
    m = Modification.none(f)
    sens = f.x[:, :, space.PROLIF] * (1.0 - f.x[:, :, space.CHEMO_R])
    m.kill = f.params["a_chemo"][:, None] * dose * sens
    m.push[:, :, space.CHEMO_R] = f.params["induce_R"][:, None] * dose   # plasticity
    m.push[:, :, space.ANTIGEN] = 0.035 * dose                          # ICD
    m.tox_rate = np.full(f.E, 0.100 * dose)
    m.immune_mult = np.full(f.E, float(np.exp(-0.30 * dose * dt)))
    return m


def _endocrine(f: FieldEnsemble, dose: float, dt: float) -> Modification:
    """Endocrine therapy — acts on the GENERATOR.

    Largely cytostatic: it does not mostly kill cells, it removes the growth
    signal that hormone-dependent cells depend on.  In an operator formalism
    this is a different *kind* of object from chemotherapy, and the difference
    is clinically real (endocrine therapy buys durable control without
    debulking).  A feature-vector model cannot represent this distinction.
    """
    m = Modification.none(f)
    endo = f.x[:, :, space.ENDO_D]
    m.kill = f.params["a_endo"][:, None] * dose * endo * 0.45
    m.prolif_mult = 1.0 - 0.65 * dose * endo
    m.push[:, :, space.ENDO_D] = -0.012 * dose                          # escape drift
    m.tox_rate = np.full(f.E, 0.020 * dose)
    return m


def _immuno(f: FieldEnsemble, dose: float, dt: float) -> Modification:
    """Checkpoint immunotherapy — acts on the HOST.

    It does not kill tumour cells directly; it raises the host's effector
    capacity, and the immune predation term in the generator then does the
    killing, at a rate proportional to antigenicity.  Its efficacy is
    therefore a function of the *history* of the host state — which is what
    makes it non-commutative with chemotherapy.
    """
    m = Modification.none(f)
    ag = f.x[:, :, space.ANTIGEN]
    m.kill = f.params["a_io"][:, None] * dose * f.immune[:, None] * ag
    m.push[:, :, space.ANTIGEN] = -0.022 * dose                         # immune editing
    m.tox_rate = np.full(f.E, 0.050 * dose)
    m.immune_add = np.full(f.E, 0.120 * dose)
    m.base_add = np.full(f.E, 0.045 * dose)                             # memory
    return m


CHEMO = Therapy("chemo", 0.100, _chemo)
ENDO = Therapy("endocrine", 0.020, _endocrine)
IO = Therapy("immuno", 0.050, _immuno)

THERAPIES: Dict[str, Therapy] = {t.name: t for t in (CHEMO, ENDO, IO)}

# An action is a dose vector over the therapy set; {} is a treatment holiday.
Action = Dict[str, float]

HOLD: Action = {}
ACTIONS: Dict[str, Action] = {
    "hold": {},
    "chemo": {"chemo": 1.0},
    "endo": {"endocrine": 1.0},
    "io": {"immuno": 1.0},
    "chemo_endo": {"chemo": 0.7, "endocrine": 1.0},
    "chemo_lo": {"chemo": 0.5},
}

TOX_CEILING = 0.90


def modification_for(f: FieldEnsemble, action: Action, dt: float) -> Tuple[Modification, Action]:
    """Build the generator modification for an action, applying the hard
    toxicity constraint.  Dose is reduced (not silently ignored) when the host
    cannot tolerate it — the constraint lives in the operator, so every
    downstream simulation and plan respects it automatically."""
    if not action:
        return Modification.none(f), {}

    headroom = np.clip((TOX_CEILING - float(np.median(f.tox))) / 0.25, 0.0, 1.0)
    eff = {k: v * headroom for k, v in action.items()}

    mod = Modification.none(f)
    for name, dose in eff.items():
        if dose <= 1e-6:
            continue
        mod = mod + THERAPIES[name](f, dose, dt)
    return mod, eff


def step(f: FieldEnsemble, action: Action, dt: float, rng: np.random.Generator,
         gen: Optional[FreeGenerator] = None) -> None:
    """One controlled step of the digital patient."""
    gen = gen or FreeGenerator()
    mod, eff = modification_for(f, action, dt)
    gen.step(f, dt, rng, mod)
    for i, name in enumerate(THERAPIES):
        f.exposure[:, i] += eff.get(name, 0.0) * dt


def apply_word(f: FieldEnsemble, word: List[Tuple[Action, float]], dt: float,
               rng: np.random.Generator, gen: Optional[FreeGenerator] = None,
               record: Optional[list] = None) -> None:
    """Apply a treatment *word*: a sequence of (action, duration) letters.

    Words are elements of the free monoid over the action set.  Composition is
    concatenation; the induced flow maps do not commute.
    """
    gen = gen or FreeGenerator()
    for action, dur in word:
        n = max(1, int(round(dur / dt)))
        for _ in range(n):
            step(f, action, dt, rng, gen)
            if record is not None:
                record.append(f.summary())
