"""Deterministic eligibility rule evaluation engine.

Evaluates structured ``ApplicantProfile`` attributes against verified official
scheme rules (loaded from ``configs/eligibility_rules.json``) and integrates
documentary sufficiency/conflict signals from ``ReasoningResult``.

Never relies on LLMs to determine or override eligibility verdicts, and never
emits ``ELIGIBLE`` when rule sets are incomplete, modified/unverified, or
documentary evidence is conflicted/insufficient.
"""

from __future__ import annotations

from typing import Any

from app.core.schemes import UNRESOLVED_PMAY_SCHEME, canonicalize_scheme_name
from app.eligibility.models import (
    EligibilityAssessment,
    EligibilityOutcome,
    EligibilityRule,
    EligibilityRuleCatalog,
    RuleEvaluationRecord,
    RuleEvaluationStatus,
    RuleOperator,
    RulePolarity,
    RuleVerificationStatus,
)
from app.eligibility.rules import get_scheme_ruleset, load_eligibility_catalog
from app.reasoning.models import OverallSufficiency, ReasoningResult
from app.understanding.models import ApplicantProfile, ResidenceType


def _read_profile_value(profile: ApplicantProfile, field_name: str) -> Any:
    val = getattr(profile, field_name)
    if field_name == "residence_type":
        return None if val == ResidenceType.UNKNOWN else val.value
    if field_name == "age" and val is None and profile.is_senior_citizen_70_plus is True:
        # Explicit 70+ marker satisfies >=70 even if exact year age was not typed
        return 70
    return val


def _evaluate_operator(observed: Any, operator: RuleOperator, expected: Any) -> bool:
    if operator == RuleOperator.IS_TRUE:
        return observed is True
    if operator == RuleOperator.IS_FALSE:
        return observed is False
    if operator == RuleOperator.EQ:
        return bool(observed == expected)
    if operator == RuleOperator.NEQ:
        return bool(observed != expected)
    if operator == RuleOperator.LT:
        return bool(observed < expected)
    if operator == RuleOperator.LTE:
        return bool(observed <= expected)
    if operator == RuleOperator.GT:
        return bool(observed > expected)
    if operator == RuleOperator.GTE:
        return bool(observed >= expected)
    if operator == RuleOperator.IN:
        return bool(observed in expected)
    if operator == RuleOperator.NOT_IN:
        return bool(observed not in expected)
    raise ValueError(f"Unsupported operator: {operator}")


def _evaluate_single_rule(rule: EligibilityRule, profile: ApplicantProfile) -> RuleEvaluationRecord:
    """Evaluate one rule deterministically preserving PASS / FAIL / UNKNOWN / UNVERIFIED."""
    if rule.verification_status == RuleVerificationStatus.MODIFIED_PARTIALLY_UNVERIFIED:
        return RuleEvaluationRecord(
            rule_id=rule.rule_id,
            scheme_id=rule.scheme_id,
            category=rule.category,
            description=rule.description,
            polarity=rule.polarity,
            mandatory=rule.mandatory,
            status=RuleEvaluationStatus.UNVERIFIED,
            expected_value=rule.expected_value,
            unit=rule.unit,
            source_doc_id=rule.source_doc_id,
            source_citation=rule.citation,
            page_number=rule.page_number,
            exact_supporting_text=rule.exact_supporting_text,
            reason=f"Rule status is {rule.verification_status.value}: {rule.applicability_condition}",
        )

    # Check statutory exemption field first (e.g., MTS / Group D for PM-Kisan; twins/triplets for SSY)
    if rule.exempt_if_true:
        exempt_val = _read_profile_value(profile, rule.exempt_if_true)
        if exempt_val is True:
            return RuleEvaluationRecord(
                rule_id=rule.rule_id,
                scheme_id=rule.scheme_id,
                category=rule.category,
                description=rule.description,
                polarity=rule.polarity,
                mandatory=rule.mandatory,
                status=RuleEvaluationStatus.PASS,
                observed_value=f"{rule.exempt_if_true}=True",
                expected_value=rule.expected_value,
                unit=rule.unit,
                source_doc_id=rule.source_doc_id,
                source_citation=rule.citation,
                page_number=rule.page_number,
                exact_supporting_text=rule.exact_supporting_text,
                reason=f"Statutory exemption satisfied via {rule.exempt_if_true}=True.",
            )

    missing = [f for f in rule.required_fields if _read_profile_value(profile, f) is None]
    if missing:
        return RuleEvaluationRecord(
            rule_id=rule.rule_id,
            scheme_id=rule.scheme_id,
            category=rule.category,
            description=rule.description,
            polarity=rule.polarity,
            mandatory=rule.mandatory,
            status=RuleEvaluationStatus.UNKNOWN,
            observed_value=None,
            expected_value=rule.expected_value,
            unit=rule.unit,
            missing_fields=missing,
            source_doc_id=rule.source_doc_id,
            source_citation=rule.citation,
            page_number=rule.page_number,
            exact_supporting_text=rule.exact_supporting_text,
            reason=f"Missing required applicant field(s): {', '.join(missing)}.",
        )

    primary_field = rule.required_fields[0]
    observed = _read_profile_value(profile, primary_field)
    condition_holds = _evaluate_operator(observed, rule.operator, rule.expected_value)

    if rule.polarity == RulePolarity.INCLUSION:
        status = RuleEvaluationStatus.PASS if condition_holds else RuleEvaluationStatus.FAIL
        reason = (
            f"Inclusion satisfied: {primary_field}={observed!r} matches {rule.operator.value} {rule.expected_value!r}."
            if condition_holds
            else f"Inclusion not met: {primary_field}={observed!r} fails {rule.operator.value} {rule.expected_value!r}."
        )
    else:
        # For an exclusion rule, condition_holds == True means applicant IS excluded -> FAIL!
        status = RuleEvaluationStatus.FAIL if condition_holds else RuleEvaluationStatus.PASS
        reason = (
            f"Statutory exclusion triggered: {primary_field}={observed!r} ({rule.operator.value} {rule.expected_value!r})."
            if condition_holds
            else f"Exclusion cleared: {primary_field}={observed!r} does not trigger exclusion."
        )

    return RuleEvaluationRecord(
        rule_id=rule.rule_id,
        scheme_id=rule.scheme_id,
        category=rule.category,
        description=rule.description,
        polarity=rule.polarity,
        mandatory=rule.mandatory,
        status=status,
        observed_value=observed,
        expected_value=rule.expected_value,
        unit=rule.unit,
        source_doc_id=rule.source_doc_id,
        source_citation=rule.citation,
        page_number=rule.page_number,
        exact_supporting_text=rule.exact_supporting_text,
        reason=reason,
    )


class DeterministicEligibilityEngine:
    """Stateless, auditable rule evaluator for official welfare scheme rules."""

    def __init__(self, catalog: EligibilityRuleCatalog | None = None) -> None:
        self.catalog = catalog or load_eligibility_catalog()

    def _collect_reasoning_signals(
        self,
        reasoning_result: ReasoningResult | None,
    ) -> tuple[list[str], list[str], bool]:
        if reasoning_result is None:
            return [], [], False

        conflicts = [cf.description for cf in reasoning_result.conflicts if not cf.resolved]
        missing_docs = list(reasoning_result.gate_decision.missing_core_claims)
        has_conflict = (
            bool(conflicts) or reasoning_result.gate_decision.overall == OverallSufficiency.CONFLICT
        )
        return conflicts, missing_docs, has_conflict

    def _select_active_rules(
        self,
        scheme_id: str,
        raw_rules: list[EligibilityRule],
        profile: ApplicantProfile,
    ) -> tuple[list[EligibilityRule], str]:
        """Select applicant eligibility rules separating benefits and institutional rules."""
        applicable: list[EligibilityRule] = []
        mode_note = ""

        for rule in raw_rules:
            # Never evaluate bank PLI refinance rules or benefit specs against applicants.
            if rule.category in {"institutional_pli", "benefit"}:
                continue

            # Ayushman Bharat dual tracks (OR): Age >= 70 Vay Vandana OR under-70 SECC-2011 BIS.
            if scheme_id == "Ayushman Bharat":
                is_70_plus = (profile.age is not None and profile.age >= 70) or (
                    profile.is_senior_citizen_70_plus is True
                )
                is_under_70 = (profile.age is not None and profile.age < 70) or (
                    profile.is_senior_citizen_70_plus is False
                )
                if is_70_plus:
                    if rule.rule_id == "pmjay_inc_vay_vandana_70_plus":
                        applicable.append(rule)
                        mode_note = (
                            "Ayushman Vay Vandana universal 70+ track (effective 2024-10-29)."
                        )
                    continue
                if is_under_70:
                    if rule.rule_id == "pmjay_inc_secc_2011_baseline":
                        applicable.append(rule.model_copy(update={"mandatory": True}))
                        mode_note = (
                            "Under-70 applicant checked against baseline SECC-2011 BIS criteria."
                        )
                    continue
                # Age unknown: ask age first to route between Vay Vandana (70+) and SECC (<70).
                if rule.rule_id == "pmjay_inc_vay_vandana_70_plus":
                    applicable.append(rule)
                continue

            # PM Mudra Yojana: Tarun Plus prior-repayment rule only triggers for loan > 10 lakh.
            if (
                scheme_id == "PM Mudra Yojana"
                and rule.rule_id == "pmmy_inc_tarun_plus_prior_repaid"
            ):
                if profile.loan_amount_inr is not None and profile.loan_amount_inr > 1_000_000:
                    applicable.append(rule.model_copy(update={"mandatory": True}))
                    mode_note = "Tarun Plus tier (>Rs. 10 lakh to Rs. 20 lakh) active."
                continue

            # Optional account deposit rule evaluated only when user specifies a deposit amount.
            if rule.category == "account_rule" and not any(
                getattr(profile, f) is not None for f in rule.required_fields
            ):
                continue

            # Optional PM-Kisan pension ceiling checked when user provides pension amount.
            if (
                scheme_id == "PM-Kisan"
                and rule.rule_id == "pmk_exc_monthly_pension"
                and profile.monthly_pension_inr is None
            ):
                continue

            applicable.append(rule)

        return applicable, mode_note

    def evaluate(
        self,
        scheme_name: str | None,
        profile: ApplicantProfile,
        reasoning_result: ReasoningResult | None = None,
    ) -> EligibilityAssessment:
        """Evaluate applicant eligibility deterministically for one scheme."""
        canonical = canonicalize_scheme_name(scheme_name)
        doc_conflicts, missing_docs, has_doc_conflict = self._collect_reasoning_signals(
            reasoning_result
        )

        if canonical == UNRESOLVED_PMAY_SCHEME:
            return EligibilityAssessment(
                scheme_id=UNRESOLVED_PMAY_SCHEME,
                outcome=EligibilityOutcome.NEED_MORE_INFORMATION,
                missing_applicant_fields=["pmay_rural_vs_urban_scope"],
                document_conflicts=doc_conflicts,
                missing_documentary_claims=missing_docs,
                ruleset_completeness="ambiguous_scheme",
                coverage_gaps=[
                    "Generic PMAY reference does not distinguish PMAY-G (rural) from PMAY-U (urban)."
                ],
                disclaimer=self.catalog.informational_disclaimer,
                summary_reason=(
                    "Clarification required: specify rural PMAY-G or urban PMAY-U before eligibility evaluation."
                ),
            )

        ruleset = get_scheme_ruleset(canonical, catalog=self.catalog)
        if ruleset is None:
            return EligibilityAssessment(
                scheme_id=canonical or "UNKNOWN",
                outcome=EligibilityOutcome.INSUFFICIENT_EVIDENCE,
                document_conflicts=doc_conflicts,
                missing_documentary_claims=missing_docs,
                ruleset_completeness="unsupported_scheme",
                coverage_gaps=[
                    f"No verified official eligibility ruleset is available for scheme {canonical!r}."
                ],
                disclaimer=self.catalog.informational_disclaimer,
                summary_reason=(
                    f"Scheme {canonical!r} is outside the verified eligibility rules catalog."
                ),
            )

        active_rules, mode_note = self._select_active_rules(
            ruleset.scheme_id, ruleset.rules, profile
        )
        evaluations = [_evaluate_single_rule(rule, profile) for rule in active_rules]

        passed_ids = [ev.rule_id for ev in evaluations if ev.status == RuleEvaluationStatus.PASS]
        failed_ids = [ev.rule_id for ev in evaluations if ev.status == RuleEvaluationStatus.FAIL]
        unverified_ids = [
            ev.rule_id for ev in evaluations if ev.status == RuleEvaluationStatus.UNVERIFIED
        ]

        missing_fields: list[str] = []
        for ev in evaluations:
            if ev.status == RuleEvaluationStatus.UNKNOWN:
                for fname in ev.missing_fields:
                    if fname not in missing_fields:
                        missing_fields.append(fname)

        citations = sorted({ev.source_citation for ev in evaluations})

        # Determine aggregate outcome strictly adhering to non-fabrication rules.
        mandatory_evals = [ev for ev in evaluations if ev.mandatory]
        has_any_fail = any(ev.status == RuleEvaluationStatus.FAIL for ev in evaluations)
        has_mandatory_unknown = any(
            ev.status == RuleEvaluationStatus.UNKNOWN for ev in mandatory_evals
        )
        has_mandatory_unverified = any(
            ev.status == RuleEvaluationStatus.UNVERIFIED for ev in mandatory_evals
        )

        # Special Ayushman Bharat dual-track resolution:
        # - Age >= 70 satisfies universal Vay Vandana -> ignore under-70 SECC partial-completeness limitation!
        # - Age < 70: baseline 2019 BIS without external NHA SECC database cannot certify broad ELIGIBLE
        #   if SECC match is True, whereas explicit SECC non-match (False) fails baseline criteria.
        vay_vandana_70_passed = any(
            ev.rule_id == "pmjay_inc_vay_vandana_70_plus" and ev.status == RuleEvaluationStatus.PASS
            for ev in evaluations
        )
        is_pmjay_under_70_secc_gap = (
            ruleset.scheme_id == "Ayushman Bharat"
            and not vay_vandana_70_passed
            and any(
                ev.rule_id == "pmjay_inc_secc_2011_baseline"
                and ev.status in {RuleEvaluationStatus.PASS, RuleEvaluationStatus.UNKNOWN}
                and (
                    (profile.age is not None and profile.age < 70)
                    or profile.is_senior_citizen_70_plus is False
                )
                for ev in evaluations
            )
        )

        incomplete_ruleset = ruleset.ruleset_completeness in {
            "incomplete_due_to_updates",
            "incomplete_lender_appraisal",
        }
        has_missing_docs_blocking = bool(missing_docs) and (
            reasoning_result is not None
            and reasoning_result.gate_decision.overall != OverallSufficiency.SUFFICIENT
        )

        if has_any_fail:
            # Explicit verified disqualifier (exclusion or failed mandatory inclusion/account limit).
            outcome = EligibilityOutcome.NOT_ELIGIBLE
            summary = (
                f"Applicant is NOT_ELIGIBLE for {ruleset.scheme_id} based on failed verified "
                f"rule(s): {', '.join(failed_ids)}."
            )
        elif has_doc_conflict:
            outcome = EligibilityOutcome.INSUFFICIENT_EVIDENCE
            summary = (
                f"Unresolved documentary conflict prevents deterministic eligibility verdict for "
                f"{ruleset.scheme_id}."
            )
        elif has_mandatory_unknown and not (has_mandatory_unverified and not missing_fields):
            outcome = EligibilityOutcome.NEED_MORE_INFORMATION
            summary = (
                f"Need additional applicant information for {ruleset.scheme_id}: "
                f"{', '.join(missing_fields)}."
            )
        elif (
            has_mandatory_unverified
            or incomplete_ruleset
            or is_pmjay_under_70_secc_gap
            or has_missing_docs_blocking
        ):
            outcome = EligibilityOutcome.INSUFFICIENT_EVIDENCE
            gap_reasons: list[str] = []
            if has_mandatory_unverified or incomplete_ruleset:
                gap_reasons.append(f"ruleset completeness={ruleset.ruleset_completeness}")
            if is_pmjay_under_70_secc_gap:
                gap_reasons.append(
                    "under-70 SECC/State list requires external NHA BIS verification"
                )
            if has_missing_docs_blocking:
                gap_reasons.append(f"unverified documentary core claims ({len(missing_docs)})")
            summary = f"Cannot certify ELIGIBLE for {ruleset.scheme_id}: {'; '.join(gap_reasons)}."
        else:
            # Special SSY guard: check twin/triplet exemption only needed if existing >= 2 (already FAILed above unless exempt)
            outcome = EligibilityOutcome.ELIGIBLE
            summary = (
                f"All checked statutory rules for {ruleset.scheme_id} passed"
                + (f" ({mode_note})" if mode_note else "")
                + ", subject to stated official procedural verification and disclaimer."
            )

        return EligibilityAssessment(
            scheme_id=ruleset.scheme_id,
            outcome=outcome,
            rule_evaluations=evaluations,
            passed_rules=passed_ids,
            failed_rules=failed_ids,
            missing_applicant_fields=missing_fields,
            unverified_rules=unverified_ids,
            document_conflicts=doc_conflicts,
            missing_documentary_claims=missing_docs,
            ruleset_completeness=(
                "verified_vay_vandana_track"
                if vay_vandana_70_passed
                else ruleset.ruleset_completeness
            ),
            coverage_gaps=list(ruleset.coverage_gaps),
            citations=citations,
            disclaimer=self.catalog.informational_disclaimer,
            summary_reason=summary,
        )
