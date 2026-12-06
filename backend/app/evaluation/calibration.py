"""Development-only threshold calibration protocol (zero test-set leakage)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from app.evaluation.metrics import compute_all_metrics
from app.evaluation.models import EvaluationQuestion, EvaluationSplit, QuestionRunResult


class ThresholdSweepPoint(BaseModel):
    """Measured development-set operating point for one candidate threshold."""

    threshold: float = Field(ge=0.0, le=1.0)
    core_claim_coverage: float | None = None
    false_covered_rate: float | None = None
    abstention_precision: float | None = None
    abstention_f1: float | None = None
    harmonic_score: float = 0.0
    eligible_for_selection: bool = False


class CalibrationReport(BaseModel):
    """Frozen calibration decision derived strictly from DEV results."""

    selected_threshold: float
    selection_criterion: str
    max_false_covered_limit: float
    sweep_points: list[ThresholdSweepPoint] = Field(default_factory=list)
    dev_question_count: int = Field(ge=1)
    note: str = (
        "Confidence thresholds operate on uncalibrated model scores and were selected "
        "strictly on the development split prior to held-out test evaluation."
    )


def _assert_dev_only(questions: Sequence[EvaluationQuestion]) -> None:
    if not questions:
        raise ValueError("Cannot calibrate threshold on an empty question set.")
    non_dev = [q.question_id for q in questions if q.split != EvaluationSplit.DEV]
    if non_dev:
        raise ValueError(
            "Test-set leakage blocked: threshold calibration MUST receive DEV split questions only; "
            f"found {len(non_dev)} non-dev items (e.g. {non_dev[:3]})."
        )


def calibrate_threshold_on_dev(
    dev_questions: Sequence[EvaluationQuestion],
    results_by_threshold: dict[float, Sequence[QuestionRunResult]],
    *,
    max_false_covered_rate: float = 0.10,
) -> CalibrationReport:
    """Select optimal confidence threshold solely from DEV split run results.

    Maximizes harmonic mean of ``core_claim_coverage`` and ``abstention_precision``
    among points keeping ``false_covered_rate <= max_false_covered_rate``.
    """
    _assert_dev_only(dev_questions)
    if not results_by_threshold:
        raise ValueError("results_by_threshold must not be empty.")

    points: list[ThresholdSweepPoint] = []
    for tau in sorted(results_by_threshold.keys()):
        metrics = compute_all_metrics(dev_questions, results_by_threshold[tau])
        r_metrics = metrics["reasoning"]
        a_metrics = metrics["abstention"]

        cov = r_metrics.get("core_claim_coverage")
        fcov = r_metrics.get("false_covered_rate")
        aprec = a_metrics.get("abstention_precision")
        af1 = a_metrics.get("abstention_f1")

        cov_val = float(cov) if cov is not None else 0.0
        aprec_val = float(aprec) if aprec is not None else 0.0
        harmonic = (
            round((2 * cov_val * aprec_val) / (cov_val + aprec_val), 4)
            if (cov_val + aprec_val) > 0
            else 0.0
        )
        fcov_ok = fcov is None or float(fcov) <= max_false_covered_rate
        points.append(
            ThresholdSweepPoint(
                threshold=tau,
                core_claim_coverage=cov,
                false_covered_rate=fcov,
                abstention_precision=aprec,
                abstention_f1=af1,
                harmonic_score=harmonic,
                eligible_for_selection=fcov_ok,
            )
        )

    feasible = [p for p in points if p.eligible_for_selection]
    pool = feasible if feasible else points
    # Tie-break cleanly: higher harmonic score -> lower false_covered_rate -> middle conservatism
    winner = max(
        pool,
        key=lambda p: (
            p.harmonic_score,
            -(float(p.false_covered_rate) if p.false_covered_rate is not None else 0.0),
            p.threshold,
        ),
    )

    return CalibrationReport(
        selected_threshold=winner.threshold,
        selection_criterion="max harmonic_mean(core_claim_coverage, abstention_precision) s.t. false_covered_rate <= limit",
        max_false_covered_limit=max_false_covered_rate,
        sweep_points=points,
        dev_question_count=len(dev_questions),
    )
