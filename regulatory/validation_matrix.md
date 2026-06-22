# Validation Matrix — CHI-MORPH 2.7

Each claim maps to a check that exercises it. "Real" = run on the genuine ABIDE cohort;
"Oracle" = closed-form synthetic recovery (tests the estimator, not emitted as real).

| # | Claim | Check | Kind | Where |
|---|---|---|---|---|
| V1 | Mean trajectory is recovered, not overfit | logistic `mu(age)` recovered, nRMSE < 0.06 | Oracle | `validate/oracles.py::oracle_mean_recovery` |
| V2 | Conditional SD is heteroscedastic & correct | known `sigma(age)` recovered, ratio ~1 | Oracle | `oracle_heteroscedastic_sd` |
| V3 | z-scores are calibrated | held-out z ~ N(0,1), 95% coverage | Oracle | `oracle_z_calibration` |
| V4 | Centiles are skew-aware | known Box-Cox skew recovered; median nRMSE small | Oracle | `oracle_lms_skew` |
| V5 | Centiles are calibrated on real data | held-out P3…P97 coverage ≈ nominal (MAD < 0.06) | Real | `validate/calibration.py` |
| V6 | Centiles are not a parametric artefact | LMS vs quantile-regression agree & monotone | Real | `validate/battery.py::method_agreement` |
| V7 | Model generalises across scanners | leave-site-out R² + cross-site z-calibration | Real | `validate/crossval.py::leave_site_out` |
| V8 | Scanner effect is quantified | mixed-effects ICC per measure | Real | `trajectory/mixedlm.py` |
| V9 | Harmonisation removes site offset | ComBat shrinks between-site residual spread | Synthetic test | `tests/test_mixedlm_harmonize.py` |
| V10 | Variance components are correct | ANOVA recovers known tau²/sigma² | Synthetic test | `test_anova_components_recover_known_variance` |
| V11 | Serialisation is faithful | bundle round-trip z within 1e-3 | Unit | `tests/test_model.py` |
| V12 | Out-of-support is withheld | far-age score blocked by gate G4 | Unit | `tests/test_governance.py` |
| V13 | Small reference cell is withheld | cell < 40 blocked by gate G5 | Unit | `tests/test_governance.py` |
| V14 | No clinical language emitted | prohibited scanner catches diagnosis/surgery/reassurance | Unit | `tests/test_governance.py` |
| V15 | Tool's own disclaimers don't self-trip | RUO disclaimer & statements scan clean | Unit | `tests/test_governance.py` |
| V16 | Audit is tamper-evident | hash chain verifies, detects edits | Unit | `tests/test_governance.py` |
| V17 | Skull-base arm abstains for aseg | `skullbase_available_for_aseg() == False` | Unit | `tests/test_aseg_measures.py` |
| V18 | Measures abstain on missing inputs | dropping brain-stem omits crowding | Unit | `tests/test_aseg_measures.py` |
| V19 | Real cohort is plausible | cerebellum median 80–180 cc; crowding in (0.9,1] | Real | `tests/test_realdata.py` |
| V20 | End-to-end real fit + score works | fit on ABIDE, score a real subject | Real | `tests/test_realdata.py` |

Run: `pytest` (all), `pytest -m "not slow and not realdata"` (fast), `pytest -m realdata`
(needs the on-disk cohort), `chi-morph-growth validate` (battery on real data).
