"""End-to-end pipeline: real data -> cohort -> normative model -> bundle (+validate).

One function that fetches/loads the real ABIDE cohort, builds the subject table,
fits the full normative model, optionally runs the validation battery, and returns a
portable ``NormativeBundle``. Used by the CLI ``fit`` command and the training script.
"""
from __future__ import annotations

from dataclasses import dataclass

from .data.abide import build_cohort
from .data.cohort import Cohort
from .model.bundle import NormativeBundle, build_bundle
from .model.normative import fit_normative_model


@dataclass
class TrainConfig:
    dataset: str = "abide_i"
    age_min: float | None = None
    age_max: float | None = 22.0
    controls_only: bool = True
    max_subjects: int | None = None
    harmonize: bool = False
    fit_quantile: bool = True
    advanced: bool = True            # SHASH per cell + multivariate + PF-age
    validate: bool = False


def train_from_cohort(cohort: Cohort, cfg: TrainConfig | None = None,
                      progress=None) -> NormativeBundle:
    cfg = cfg or TrainConfig()
    model = fit_normative_model(cohort, harmonize=cfg.harmonize,
                                fit_quantile=cfg.fit_quantile, advanced=cfg.advanced,
                                progress=progress)
    model.meta["n_subjects"] = len(cohort)
    validation = None
    if cfg.validate:
        from .validate.battery import run_battery
        validation = run_battery(cohort)
        model.meta["validated"] = True
        model.meta["validation_summary"] = validation.get("summary")
    bundle = build_bundle(model, cohort, params={
        "dataset": cfg.dataset, "age_min": cfg.age_min, "age_max": cfg.age_max,
        "controls_only": cfg.controls_only, "harmonize": cfg.harmonize,
    })
    if validation is not None:
        bundle.info["validation"] = validation
    return bundle


def train(cfg: TrainConfig | None = None, progress=None) -> NormativeBundle:
    """Build the cohort from on-disk data and train. Raises if no data present."""
    cfg = cfg or TrainConfig()
    cohort = build_cohort(cfg.dataset, age_min=cfg.age_min, age_max=cfg.age_max,
                          controls_only=cfg.controls_only, max_subjects=cfg.max_subjects)
    if len(cohort) == 0:
        raise RuntimeError(
            f"no subjects available for {cfg.dataset!r}; fetch the data first "
            "(chi-morph-growth fetch) - this tool abstains rather than fabricate.")
    return train_from_cohort(cohort, cfg, progress=progress)
