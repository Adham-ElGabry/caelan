"""PHENOFLUX — a computational abstraction for evolving cancer patients.

    A patient is not a vector.  A patient is an unbalanced measure flowing
    through phenotype space, and a therapy is an operator acting on that flow.

Public surface:

    space        phenotype coordinates
    field        FieldEnsemble — the Phenofield itself
    operators    free generator + therapy operator algebra
    observe      observation channels (functionals of the field)
    patient      DigitalPatient — ensemble + assimilation + branching
    plan         policies and the model-predictive planner
    metrics      WFR geometry, time-to-progression, commutator norm
    truth        independent ground-truth simulator for validation
"""

from . import field, metrics, observe, operators, patient, plan, space, truth  # noqa: F401
from .field import FieldEnsemble  # noqa: F401
from .patient import DigitalPatient, rollout  # noqa: F401

__version__ = "0.1.0"
__all__ = [
    "space", "field", "operators", "observe", "patient", "plan", "metrics",
    "truth", "FieldEnsemble", "DigitalPatient", "rollout",
]
