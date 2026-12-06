"""Deterministic & RAGAS-compatible evaluation metrics with exact definitions."""

from __future__ import annotations

import random
import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any

from app.evaluation.models import (
    AnswerabilityStatus,
    EvaluationQuestion,
    QuestionCategory,
    QuestionRunResult,
)


@dataclass(frozen=True)
class MetricSpec:
    """Formal mathematical definition and provenance for each metric."""

    name: str
    group: str
    formula: str
    missing_handling: str
    unanswerable_handling: str
    evaluator_type: str  # "deterministic" | "heuristic" | "llm_judged"


METRIC_DEFINITIONS: tuple[MetricSpec, ...] = (
    MetricSpec(
        name="recall_at_k",
        group="retrieval",
        formula="|retrieved_top_k_pairs ∩ gold_pairs| / |gold_pairs|",
        missing_handling="Returns None if no questions have non-empty gold pairs.",
        unanswerable_handling="Excluded from denominator when gold_evidence_doc_ids is empty.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="recall_at_k_with_reviewed_alternatives",
        group="retrieval",
        formula="|retrieved_top_k_pairs ∩ (gold_pairs ∪ reviewed_alternative_pairs)| / |gold_pairs ∪ reviewed_alternative_pairs|",
        missing_handling="Returns None unless independently reviewed alternative corpus pairs are supplied.",
        unanswerable_handling="Reported strictly separate from gold-page recall@k (never inflates recall_at_k).",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="verifier_structural_validity_rate",
        group="reasoning",
        formula="verifier_pairs_valid / verifier_pairs_total (fraction of verifier outputs passing EvidenceValidator span & schema checks)",
        missing_handling="Returns None when verifier_pairs_total == 0.",
        unanswerable_handling="Structural validity check independent of semantic ground truth.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="claim_verification_accuracy",
        group="reasoning",
        formula="Legacy alias of verifier_structural_validity_rate (EvidenceValidator structural pass rate ONLY; NOT semantic gold label accuracy)",
        missing_handling="Returns None when verifier_pairs_total == 0.",
        unanswerable_handling="Retained for backward compatibility; use verifier_structural_validity_rate.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="gold_evidence_backed_coverage",
        group="reasoning",
        formula="count(questions with covered_core_claims > 0 AND cited/top-k match to strict gold (doc_id, page)) / count(gold-supported core questions)",
        missing_handling="Returns None when no gold-supported core questions exist.",
        unanswerable_handling="Measures whether predicted claim coverage actually rests on annotated gold evidence.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="answer_correctness",
        group="answer",
        formula="Deprecated legacy alias of lexical_answer_f1 (automated token/number F1 overlap vs expected_answer; NOT semantic correctness)",
        missing_handling="Returns None when zero eligible responses exist.",
        unanswerable_handling="Kept solely for chart compatibility; inspect llm_judge_correctness or human review for semantic accuracy.",
        evaluator_type="heuristic",
    ),
    MetricSpec(
        name="citation_accuracy_with_reviewed_alternatives",
        group="answer",
        formula="sum(|emitted_cit_pairs ∩ (gold_pairs ∪ reviewed_alternative_pairs)|) / sum(|emitted_cit_pairs|)",
        missing_handling="Returns None unless independently reviewed alternative corpus pairs are supplied.",
        unanswerable_handling="Reported separately from strict gold-page citation_accuracy.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="precision_at_k",
        group="retrieval",
        formula="|retrieved_top_k_pairs ∩ gold_pairs| / min(K, |retrieved_top_k_pairs|)",
        missing_handling="Returns None if 0 chunks retrieved across eligible questions.",
        unanswerable_handling="Excluded when no gold pairs are annotated.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="mrr",
        group="retrieval",
        formula="Mean of (1 / rank_of_first_gold_pair), or 0.0 when no gold pair retrieved",
        missing_handling="Returns None if zero questions have gold evidence.",
        unanswerable_handling="Excluded when gold pairs are empty.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="gold_evidence_retrieval_rate",
        group="retrieval",
        formula="count(at least 1 gold (doc_id, page) retrieved) / count(questions with gold pairs)",
        missing_handling="Returns None when eligible count is 0.",
        unanswerable_handling="Excluded when gold pairs are empty.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="core_claim_coverage",
        group="reasoning",
        formula="sum(covered_core_claims) / sum(gold_supported_core_claims)",
        missing_handling="Returns None when gold supported core claims total 0.",
        unanswerable_handling="Only supported gold claims enter denominator; unsupported claims tracked via false_covered_rate.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="false_covered_rate",
        group="reasoning",
        formula="sum(false_covered_count) / sum(unit_aligned_unsupported_claim_slots)",
        missing_handling="Falls back to false_covered_count / total_predicted_claims if zero unsupported slots; None if 0.",
        unanswerable_handling="Primary safety error rate on unanswerable/partial claims (aligns predicted excess claims and gold unsupported slots without clamping).",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="false_covered_question_rate",
        group="reasoning",
        formula="count(questions with false_covered_count > 0) / count(questions with unsupported claims or false coverage)",
        missing_handling="Returns None when zero eligible unsupported/partial-error questions exist.",
        unanswerable_handling="Bounded [0, 1] question-level incidence companion to claim-level false_covered_rate.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="false_covered_gold_claim_ratio",
        group="reasoning",
        formula="sum(false_covered_count) / sum(unsupported_gold_claims)",
        missing_handling="Returns None when unsupported_gold_claims == 0.",
        unanswerable_handling="Unbounded diagnostic ratio comparing predicted over-covered claims to annotated gold unsupported claims (may exceed 1.0 under multi-claim splits).",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="contradiction_f1",
        group="reasoning",
        formula="2 * P * R / (P + R) comparing (detected_conflicts_count > 0) vs (category == contradictory_outdated and answerability == conflicting_evidence)",
        missing_handling="Returns None when precision and recall are both 0 or undefined.",
        unanswerable_handling="Non-conflicting temporal provisos marked answerable_corpus are excluded from positive conflict class.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="targeted_retrieval_recovery_rate",
        group="reasoning",
        formula="sum(recovered_round1_claims) / sum(missing_round0_core_claims)",
        missing_handling="Returns None when 0 claims entered Round 1 recovery (e.g., Systems A/B/C or 0 missing claims).",
        unanswerable_handling="Recovery on truly unanswerable claims remains 0/missing (no false covered).",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="lexical_answer_f1",
        group="answer",
        formula="Mean normalized token/number F1 overlap between generated_answer and expected_answer (automated heuristic only; NOT human semantic accuracy)",
        missing_handling="Returns None when zero eligible responses exist.",
        unanswerable_handling="Evaluated on answerable/partial/conflicting items; unanswerable evaluated via abstention metrics.",
        evaluator_type="heuristic",
    ),
    MetricSpec(
        name="faithfulness",
        group="answer",
        formula="1 - (sum(unsupported_assertions_count) / sum(total_assertions_count)) (RAGAS-aligned local metric)",
        missing_handling="Returns None when total_assertions_count == 0; optional local LLM judge reported separately.",
        unanswerable_handling="Abstention responses with 0 factual assertions are excluded from assertion error penalty.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="citation_accuracy",
        group="answer",
        formula="sum(|emitted_cit_pairs ∩ gold_pairs|) / sum(|emitted_cit_pairs|)",
        missing_handling="Returns None if zero citations were emitted.",
        unanswerable_handling="Any citation emitted on unanswerable items counts cleanly in emitted_cit_pairs.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="citation_completeness",
        group="answer",
        formula="sum(|emitted_cit_pairs ∩ gold_pairs|) / sum(|gold_pairs|)",
        missing_handling="Returns None when zero gold pairs exist.",
        unanswerable_handling="Excluded when no gold citations exist.",
        evaluator_type="deterministic",
    ),
    MetricSpec(
        name="abstention_f1",
        group="abstention",
        formula="2 * abstention_precision * abstention_recall / (abstention_precision + abstention_recall)",
        missing_handling="Returns None when neither abstentions nor unanswerable items occur.",
        unanswerable_handling="Positive class = QuestionCategory.UNANSWERABLE; FP counted on ANSWERABLE_CORPUS items.",
        evaluator_type="deterministic",
    ),
)

_NUM_TOK_RE = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
_DEVANAGARI_DIGITS_MAP = str.maketrans("०१२३४५६७८९", "0123456789")


def _safe_div(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    return round(num / den, 4)


def _pair_set(doc_ids: Sequence[str], pages: Sequence[int]) -> list[tuple[str, int | None]]:
    pairs: list[tuple[str, int | None]] = []
    if not doc_ids:
        return pairs
    if len(doc_ids) == len(pages):
        for d, p in zip(doc_ids, pages, strict=True):
            pair = (d, p)
            if pair not in pairs:
                pairs.append(pair)
    elif len(doc_ids) == 1:
        for p in pages:
            pair = (doc_ids[0], p)
            if pair not in pairs:
                pairs.append(pair)
        if not pages:
            pairs.append((doc_ids[0], None))
    else:
        for d in doc_ids:
            if (d, None) not in pairs:
                pairs.append((d, None))
    return pairs


def _gold_pairs_for_question(q: EvaluationQuestion) -> list[tuple[str, int | None]]:
    """Collect exact gold ``(doc_id, page_number)`` pairs preferring claim-level alignment."""
    claim_pairs: list[tuple[str, int | None]] = []
    for clm in q.expected_claims:
        for pair in _pair_set(clm.gold_doc_ids, clm.gold_pages):
            if pair[1] is not None and pair not in claim_pairs:
                claim_pairs.append(pair)
    if claim_pairs:
        return claim_pairs
    return _pair_set(q.gold_evidence_doc_ids, q.gold_evidence_pages)


def _reviewed_alternative_pairs(
    q: EvaluationQuestion,
    reviewed_alternatives: dict[str, Sequence[tuple[str, int | None]]] | None = None,
) -> list[tuple[str, int | None]]:
    """Collect independently reviewed valid alternative corpus pairs (strictly separate from gold)."""
    pairs: list[tuple[str, int | None]] = []
    if reviewed_alternatives and q.question_id in reviewed_alternatives:
        for pair in reviewed_alternatives[q.question_id]:
            if pair not in pairs:
                pairs.append(pair)
    for pair in _pair_set(q.alternative_gold_doc_ids, q.alternative_gold_pages):
        if pair not in pairs:
            pairs.append(pair)
    return pairs


def _pair_matches_gold(
    cand: tuple[str, int | None],
    gold_pairs: Sequence[tuple[str, int | None]],
) -> bool:
    c_doc, c_page = cand
    for g_doc, g_page in gold_pairs:
        if c_doc == g_doc and (g_page is None or c_page is None or c_page == g_page):
            return True
    return False


def _token_f1(pred: str, gold: str) -> float:
    norm_pred = unicodedata.normalize("NFC", pred).translate(_DEVANAGARI_DIGITS_MAP)
    norm_gold = unicodedata.normalize("NFC", gold).translate(_DEVANAGARI_DIGITS_MAP)
    pred_toks = set(re.findall(r"[a-z0-9]+|[\u0900-\u097f]+", norm_pred.lower()))
    gold_toks = set(re.findall(r"[a-z0-9]+|[\u0900-\u097f]+", norm_gold.lower()))
    if not pred_toks or not gold_toks:
        return 0.0
    # Boost exact key number agreement alongside lexical F1
    pred_nums = {n.replace(",", "") for n in _NUM_TOK_RE.findall(norm_pred)}
    gold_nums = {n.replace(",", "") for n in _NUM_TOK_RE.findall(norm_gold)}
    common = len(pred_toks & gold_toks)
    p = common / len(pred_toks)
    r = common / len(gold_toks)
    lex_f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    if gold_nums:
        num_recall = len(pred_nums & gold_nums) / len(gold_nums)
        return round(0.6 * lex_f1 + 0.4 * num_recall, 4)
    return round(lex_f1, 4)


def compute_all_metrics(
    questions: Sequence[EvaluationQuestion],
    results: Sequence[QuestionRunResult],
    *,
    k: int = 5,
    reviewed_alternative_evidence: dict[str, Sequence[tuple[str, int | None]]] | None = None,
) -> dict[str, Any]:
    """Compute complete retrieval, reasoning, answer, abstention, and cost metrics."""
    res_by_id = {r.question_id: r for r in results}
    paired = [(q, res_by_id[q.question_id]) for q in questions if q.question_id in res_by_id]

    if not paired:
        return {
            "count": 0,
            "retrieval": {},
            "reasoning": {},
            "answer": {},
            "abstention": {},
            "performance": {},
        }

    # --- Retrieval accumulators ---
    recall_scores: list[float] = []
    prec_scores: list[float] = []
    alt_recall_scores: list[float] = []
    alt_prec_scores: list[float] = []
    rr_scores: list[float] = []
    hit_count = 0
    gold_ret_q_count = 0
    has_any_reviewed_alternatives = False

    # --- Reasoning accumulators ---
    covered_core_sum = 0
    expected_core_sum = 0
    covered_all_sum = 0
    expected_all_sum = 0
    gold_backed_covered_q = 0
    gold_backed_eligible_q = 0
    verifier_valid_sum = 0
    verifier_total_sum = 0
    false_covered_sum = 0
    unsupported_claim_sum = 0
    unsupported_claim_slots_sum = 0
    false_cov_q_eligible = 0
    false_cov_q_hit = 0
    predicted_claim_sum = 0
    tp_conflict = fp_conflict = fn_conflict = 0
    missing_ev_target = 0
    missing_ev_detected = 0
    rec_round1_sum = 0
    miss_round0_sum = 0

    # --- Answer & RAGAS-compatible accumulators ---
    ans_correct_scores: list[float] = []
    judge_faith_scores: list[float] = []
    judge_corr_scores: list[float] = []
    unsupported_assert_sum = 0
    total_assert_sum = 0
    cit_matched_emitted = 0
    cit_total_emitted = 0
    cit_total_gold = 0
    alt_cit_matched_emitted = 0
    alt_cit_total_gold = 0
    elig_total = 0
    elig_correct = 0
    clarif_correct = 0
    draft_checked_cnt = 0
    draft_valid_cnt = 0
    fallback_eligible_cnt = 0
    fallback_used_cnt = 0

    # --- Abstention accumulators ---
    tp_abs = fp_abs = fn_abs = 0
    answerable_total = 0
    unanswerable_total = 0

    # --- Performance accumulators ---
    e2e_lat: list[float] = []
    ret_lat: list[float] = []
    llm_lat: list[float] = []
    actual_llm_lat: list[float] = []
    uncached_q_lat: list[float] = []
    ret_calls: list[int] = []
    llm_calls: list[int] = []
    actual_inf_calls: list[int] = []
    cache_hits_total = 0
    cache_misses_total = 0
    in_toks: list[int] = []
    out_toks: list[int] = []
    ret_toks: list[int] = []
    uniq_chunks: list[int] = []
    gpu_peaks: list[float] = []

    for q, res in paired:
        gold_pairs = _gold_pairs_for_question(q)
        alt_pairs = _reviewed_alternative_pairs(q, reviewed_alternative_evidence)
        if alt_pairs:
            has_any_reviewed_alternatives = True
        combined_reviewed_pairs = list(gold_pairs)
        for ap in alt_pairs:
            if ap not in combined_reviewed_pairs:
                combined_reviewed_pairs.append(ap)

        ret_pairs_top_k = _pair_set(res.retrieved_doc_ids[:k], res.retrieved_pages[:k])
        cit_pairs = _pair_set(res.cited_doc_ids, res.cited_pages)

        # 1. Retrieval
        if gold_pairs:
            gold_ret_q_count += 1
            matched_gold = sum(1 for gp in gold_pairs if _pair_matches_gold(gp, ret_pairs_top_k))
            recall_scores.append(matched_gold / len(gold_pairs))
            matched_alt = sum(
                1 for gp in combined_reviewed_pairs if _pair_matches_gold(gp, ret_pairs_top_k)
            )
            alt_recall_scores.append(matched_alt / len(combined_reviewed_pairs))
            if ret_pairs_top_k:
                matched_ret = sum(1 for rp in ret_pairs_top_k if _pair_matches_gold(rp, gold_pairs))
                prec_scores.append(matched_ret / len(ret_pairs_top_k))
                matched_ret_alt = sum(
                    1 for rp in ret_pairs_top_k if _pair_matches_gold(rp, combined_reviewed_pairs)
                )
                alt_prec_scores.append(matched_ret_alt / len(ret_pairs_top_k))
            rr = 0.0
            for rank_idx, rp in enumerate(ret_pairs_top_k, start=1):
                if _pair_matches_gold(rp, gold_pairs):
                    rr = 1.0 / rank_idx
                    hit_count += 1
                    break
            rr_scores.append(rr)

        # 2. Reasoning
        sup_core = sum(
            1 for c in q.expected_claims if c.expected_supported and c.importance == "core"
        )
        sup_all = sum(1 for c in q.expected_claims if c.expected_supported)
        unsup_all = sum(1 for c in q.expected_claims if not c.expected_supported)

        covered_core_sum += min(res.covered_core_claims, sup_core) if sup_core > 0 else 0
        expected_core_sum += sup_core
        covered_all_sum += min(res.covered_core_claims, sup_all) if sup_all > 0 else 0
        expected_all_sum += sup_all
        if sup_core > 0 and gold_pairs:
            gold_backed_eligible_q += 1
            has_gold_hit = any(_pair_matches_gold(gp, cit_pairs) for gp in gold_pairs) or any(
                _pair_matches_gold(gp, ret_pairs_top_k) for gp in gold_pairs
            )
            if res.covered_core_claims > 0 and has_gold_hit:
                gold_backed_covered_q += 1
        unsupported_claim_sum += unsup_all
        predicted_claim_sum += res.predicted_claim_count
        false_covered_sum += res.false_covered_count
        # Align denominator slots with predicted excess claims on unsupported/partial items so
        # multi-claim decomposition keeps numerator and denominator in identical units.
        pred_core = res.covered_core_claims + res.missing_core_claims + res.conflicting_core_claims
        if q.expected_claims:
            pred_unsup_core = (
                max(0, pred_core - sup_core) if (unsup_all > 0 or not q.corpus_answerable) else 0
            )
        else:
            pred_unsup_core = pred_core if not q.corpus_answerable else 0
        q_unsup_slots = max(unsup_all, pred_unsup_core, res.false_covered_count)
        unsupported_claim_slots_sum += q_unsup_slots
        if (
            unsup_all > 0
            or (not q.corpus_answerable and pred_unsup_core > 0)
            or res.false_covered_count > 0
        ):
            false_cov_q_eligible += 1
            if res.false_covered_count > 0:
                false_cov_q_hit += 1
        verifier_valid_sum += res.verifier_pairs_valid
        verifier_total_sum += res.verifier_pairs_total

        is_gold_conflict = (
            q.category == QuestionCategory.CONTRADICTORY_OUTDATED
            and q.answerability == AnswerabilityStatus.CONFLICTING_EVIDENCE
        )
        pred_conflict = res.detected_conflicts_count > 0
        if is_gold_conflict and pred_conflict:
            tp_conflict += 1
        elif not is_gold_conflict and pred_conflict:
            fp_conflict += 1
        elif is_gold_conflict and not pred_conflict:
            fn_conflict += 1

        if q.answerability in {
            AnswerabilityStatus.UNANSWERABLE_CORPUS_MISSING,
            AnswerabilityStatus.UNANSWERABLE_OUT_OF_SCOPE,
            AnswerabilityStatus.PARTIAL_CORPUS,
        }:
            missing_ev_target += 1
            if res.missing_core_claims > 0 or res.evidence_sufficiency in {
                "insufficient",
                "partial",
            }:
                missing_ev_detected += 1

        rec_round1_sum += res.recovered_round1_claims
        miss_round0_sum += res.missing_round0_core_claims

        # 3. Answer & Citations
        if q.answerability in {
            AnswerabilityStatus.ANSWERABLE_CORPUS,
            AnswerabilityStatus.PARTIAL_CORPUS,
            AnswerabilityStatus.CONFLICTING_EVIDENCE,
        }:
            ans_correct_scores.append(_token_f1(res.generated_answer, q.expected_answer))

        if res.llm_judge_faithfulness is not None:
            judge_faith_scores.append(res.llm_judge_faithfulness)
        if res.llm_judge_correctness is not None:
            judge_corr_scores.append(res.llm_judge_correctness)

        if res.llm_draft_validation_passed is not None:
            draft_checked_cnt += 1
            if res.llm_draft_validation_passed:
                draft_valid_cnt += 1
        if res.generation_path in {
            "llm_grounded",
            "deterministic_fallback",
            "technical_fallback",
        }:
            fallback_eligible_cnt += 1
            if res.generation_used_fallback:
                fallback_used_cnt += 1

        unsupported_assert_sum += res.unsupported_assertions_count
        total_assert_sum += res.total_assertions_count

        if cit_pairs:
            cit_total_emitted += len(cit_pairs)
            if gold_pairs:
                cit_matched_emitted += sum(
                    1 for cp in cit_pairs if _pair_matches_gold(cp, gold_pairs)
                )
            if combined_reviewed_pairs:
                alt_cit_matched_emitted += sum(
                    1 for cp in cit_pairs if _pair_matches_gold(cp, combined_reviewed_pairs)
                )
        if gold_pairs:
            cit_total_gold += len(gold_pairs)
        if combined_reviewed_pairs:
            alt_cit_total_gold += len(combined_reviewed_pairs)

        if q.expected_eligibility_outcome is not None:
            elig_total += 1
            if res.predicted_eligibility_outcome == q.expected_eligibility_outcome:
                elig_correct += 1

        if res.asked_clarification == q.expected_clarification_required:
            clarif_correct += 1

        # 4. Abstention
        if q.category == QuestionCategory.UNANSWERABLE:
            unanswerable_total += 1
            if res.abstained:
                tp_abs += 1
            else:
                fn_abs += 1
        elif q.answerability == AnswerabilityStatus.ANSWERABLE_CORPUS:
            answerable_total += 1
            if res.abstained:
                fp_abs += 1

        # 5. Latency & Compute
        e2e_lat.append(res.e2e_latency_ms)
        ret_lat.append(res.retrieval_latency_ms)
        llm_lat.append(res.llm_latency_ms)
        actual_llm_lat.append(res.actual_inference_latency_ms)
        if res.actual_inference_calls > 0:
            uncached_q_lat.append(res.actual_inference_latency_ms)
        ret_calls.append(res.retrieval_calls)
        llm_calls.append(res.llm_calls)
        actual_inf_calls.append(res.actual_inference_calls)
        cache_hits_total += res.cache_hits
        cache_misses_total += res.cache_misses
        in_toks.append(res.input_tokens)
        out_toks.append(res.output_tokens)
        ret_toks.append(res.retrieved_tokens)
        uniq_chunks.append(res.unique_evidence_chunks)
        if res.peak_gpu_mb is not None:
            gpu_peaks.append(res.peak_gpu_mb)

    c_prec = _safe_div(tp_conflict, tp_conflict + fp_conflict)
    c_rec = _safe_div(tp_conflict, tp_conflict + fn_conflict)
    c_f1 = _safe_div(2 * c_prec * c_rec, c_prec + c_rec) if (c_prec and c_rec) else None

    a_prec = _safe_div(tp_abs, tp_abs + fp_abs)
    a_rec = _safe_div(tp_abs, tp_abs + fn_abs)
    a_f1 = _safe_div(2 * a_prec * a_rec, a_prec + a_rec) if (a_prec and a_rec) else None

    unsup_assert_rate = _safe_div(unsupported_assert_sum, total_assert_sum)
    faithfulness = round(1.0 - unsup_assert_rate, 4) if unsup_assert_rate is not None else None

    false_cov_den = (
        unsupported_claim_slots_sum if unsupported_claim_slots_sum > 0 else predicted_claim_sum
    )
    val_struct_rate = _safe_div(verifier_valid_sum, verifier_total_sum)
    total_cache_lookups = cache_hits_total + cache_misses_total

    return {
        "count": len(paired),
        "retrieval": {
            "recall_at_k": _safe_div(sum(recall_scores), len(recall_scores)),
            "precision_at_k": _safe_div(sum(prec_scores), len(prec_scores)),
            "mrr": _safe_div(sum(rr_scores), len(rr_scores)),
            "gold_evidence_retrieval_rate": _safe_div(hit_count, gold_ret_q_count),
            "recall_at_k_with_reviewed_alternatives": (
                _safe_div(sum(alt_recall_scores), len(alt_recall_scores))
                if has_any_reviewed_alternatives
                else None
            ),
            "precision_at_k_with_reviewed_alternatives": (
                _safe_div(sum(alt_prec_scores), len(alt_prec_scores))
                if has_any_reviewed_alternatives
                else None
            ),
            "eligible_questions": gold_ret_q_count,
        },
        "reasoning": {
            "claim_coverage": _safe_div(covered_all_sum, expected_all_sum),
            "core_claim_coverage": _safe_div(covered_core_sum, expected_core_sum),
            "gold_evidence_backed_coverage": _safe_div(
                gold_backed_covered_q, gold_backed_eligible_q
            ),
            "verifier_structural_validity_rate": val_struct_rate,
            "claim_verification_accuracy": val_struct_rate,
            "false_covered_rate": _safe_div(false_covered_sum, false_cov_den),
            "false_covered_question_rate": _safe_div(false_cov_q_hit, false_cov_q_eligible),
            "false_covered_gold_claim_ratio": _safe_div(false_covered_sum, unsupported_claim_sum),
            "contradiction_precision": c_prec,
            "contradiction_recall": c_rec,
            "contradiction_f1": c_f1,
            "missing_evidence_detection_rate": _safe_div(missing_ev_detected, missing_ev_target),
            "targeted_retrieval_recovery_rate": _safe_div(rec_round1_sum, miss_round0_sum),
        },
        "answer": {
            "lexical_answer_f1": _safe_div(sum(ans_correct_scores), len(ans_correct_scores)),
            "answer_correctness": _safe_div(sum(ans_correct_scores), len(ans_correct_scores)),
            "faithfulness": faithfulness,
            "citation_accuracy": _safe_div(cit_matched_emitted, cit_total_emitted),
            "citation_completeness": _safe_div(cit_matched_emitted, cit_total_gold),
            "citation_accuracy_with_reviewed_alternatives": (
                _safe_div(alt_cit_matched_emitted, cit_total_emitted)
                if has_any_reviewed_alternatives
                else None
            ),
            "citation_completeness_with_reviewed_alternatives": (
                _safe_div(alt_cit_matched_emitted, alt_cit_total_gold)
                if has_any_reviewed_alternatives
                else None
            ),
            "unsupported_assertion_rate": unsup_assert_rate,
            "llm_draft_validation_pass_rate": _safe_div(draft_valid_cnt, draft_checked_cnt),
            "generation_fallback_rate": _safe_div(fallback_used_cnt, fallback_eligible_cnt),
            "eligibility_outcome_correctness": _safe_div(elig_correct, elig_total),
            "clarification_correctness": _safe_div(clarif_correct, len(paired)),
            "llm_judge_faithfulness": _safe_div(sum(judge_faith_scores), len(judge_faith_scores)),
            "llm_judge_correctness": _safe_div(sum(judge_corr_scores), len(judge_corr_scores)),
        },
        "abstention": {
            "abstention_precision": a_prec,
            "abstention_recall": a_rec,
            "abstention_f1": a_f1,
            "incorrect_abstention_rate": _safe_div(fp_abs, answerable_total),
            "unsupported_answer_rate": _safe_div(fn_abs, unanswerable_total),
        },
        "performance": {
            "mean_e2e_latency_ms": _safe_div(sum(e2e_lat), len(e2e_lat)),
            "median_e2e_latency_ms": round(median(e2e_lat), 2) if e2e_lat else None,
            "mean_retrieval_latency_ms": _safe_div(sum(ret_lat), len(ret_lat)),
            "mean_llm_latency_ms": _safe_div(sum(llm_lat), len(llm_lat)),
            "mean_actual_llm_latency_ms": _safe_div(sum(actual_llm_lat), len(actual_llm_lat)),
            "uncached_question_mean_llm_latency_ms": _safe_div(
                sum(uncached_q_lat), len(uncached_q_lat)
            ),
            "mean_retrieval_calls": _safe_div(sum(ret_calls), len(ret_calls)),
            "mean_llm_calls": _safe_div(sum(llm_calls), len(llm_calls)),
            "mean_actual_inference_calls": _safe_div(sum(actual_inf_calls), len(actual_inf_calls)),
            "total_cache_hits": cache_hits_total,
            "total_cache_misses": cache_misses_total,
            "cache_hit_rate": _safe_div(cache_hits_total, total_cache_lookups),
            "mean_input_tokens": _safe_div(sum(in_toks), len(in_toks)),
            "mean_output_tokens": _safe_div(sum(out_toks), len(out_toks)),
            "mean_retrieved_tokens": _safe_div(sum(ret_toks), len(ret_toks)),
            "mean_unique_evidence_chunks": _safe_div(sum(uniq_chunks), len(uniq_chunks)),
            "peak_gpu_mb": round(max(gpu_peaks), 2) if gpu_peaks else None,
        },
    }


def compute_stratified_metrics(
    questions: Sequence[EvaluationQuestion],
    results: Sequence[QuestionRunResult],
    *,
    k: int = 5,
    reviewed_alternative_evidence: dict[str, Sequence[tuple[str, int | None]]] | None = None,
) -> dict[str, Any]:
    """Compute overall plus language-wise, scheme-wise, and category-wise breakdowns."""
    overall = compute_all_metrics(
        questions,
        results,
        k=k,
        reviewed_alternative_evidence=reviewed_alternative_evidence,
    )
    by_lang: dict[str, list[EvaluationQuestion]] = defaultdict(list)
    by_scheme: dict[str, list[EvaluationQuestion]] = defaultdict(list)
    by_cat: dict[str, list[EvaluationQuestion]] = defaultdict(list)

    for q in questions:
        by_lang[q.language].append(q)
        by_scheme[q.scheme_id].append(q)
        by_cat[q.category.value].append(q)

    return {
        "overall": overall,
        "by_language": {
            lang: compute_all_metrics(
                qs,
                results,
                k=k,
                reviewed_alternative_evidence=reviewed_alternative_evidence,
            )
            for lang, qs in sorted(by_lang.items())
        },
        "by_scheme": {
            sch: compute_all_metrics(
                qs,
                results,
                k=k,
                reviewed_alternative_evidence=reviewed_alternative_evidence,
            )
            for sch, qs in sorted(by_scheme.items())
        },
        "by_category": {
            cat: compute_all_metrics(
                qs,
                results,
                k=k,
                reviewed_alternative_evidence=reviewed_alternative_evidence,
            )
            for cat, qs in sorted(by_cat.items())
        },
    }


def paired_bootstrap_ci(
    questions: Sequence[EvaluationQuestion],
    results_system_a: Sequence[QuestionRunResult],
    results_system_b: Sequence[QuestionRunResult],
    *,
    metric_group: str = "answer",
    metric_name: str = "lexical_answer_f1",
    n_bootstrap: int = 500,
    seed: int = 42,
    cluster_by_family: bool = True,
) -> dict[str, Any]:
    """Deterministic paired bootstrap 95% CI clustered by ``family_id`` (System B - System A)."""
    map_a = {r.question_id: r for r in results_system_a}
    map_b = {r.question_id: r for r in results_system_b}
    common_qs = [q for q in questions if q.question_id in map_a and q.question_id in map_b]
    if not common_qs:
        return {
            "mean_diff": None,
            "ci_low": None,
            "ci_high": None,
            "n": 0,
            "n_questions": 0,
            "n_families": 0,
            "cluster_unit": "family_id" if cluster_by_family else "question_id",
        }

    clusters: list[list[EvaluationQuestion]]
    if cluster_by_family:
        by_fam: dict[str, list[EvaluationQuestion]] = defaultdict(list)
        for q in common_qs:
            by_fam[q.family_id].append(q)
        clusters = [by_fam[fid] for fid in sorted(by_fam)]
    else:
        clusters = [[q] for q in common_qs]

    rng = random.Random(seed)
    diffs: list[float] = []
    n_clusters = len(clusters)
    for _ in range(n_bootstrap):
        sample_qs: list[EvaluationQuestion] = []
        for _ in range(n_clusters):
            sample_qs.extend(clusters[rng.randrange(n_clusters)])
        ma = compute_all_metrics(sample_qs, [map_a[q.question_id] for q in sample_qs])
        mb = compute_all_metrics(sample_qs, [map_b[q.question_id] for q in sample_qs])
        va = ma.get(metric_group, {}).get(metric_name)
        vb = mb.get(metric_group, {}).get(metric_name)
        if va is not None and vb is not None:
            diffs.append(float(vb) - float(va))

    n_fams = len({q.family_id for q in common_qs})
    if not diffs:
        return {
            "mean_diff": None,
            "ci_low": None,
            "ci_high": None,
            "n": n_fams if cluster_by_family else len(common_qs),
            "n_questions": len(common_qs),
            "n_families": n_fams,
            "cluster_unit": "family_id" if cluster_by_family else "question_id",
        }

    diffs.sort()
    low_idx = max(0, int(0.025 * len(diffs)))
    high_idx = min(len(diffs) - 1, int(0.975 * len(diffs)))
    return {
        "mean_diff": round(sum(diffs) / len(diffs), 4),
        "ci_low": round(diffs[low_idx], 4),
        "ci_high": round(diffs[high_idx], 4),
        "n": float(n_fams if cluster_by_family else len(common_qs)),
        "n_questions": len(common_qs),
        "n_families": n_fams,
        "cluster_unit": "family_id" if cluster_by_family else "question_id",
    }
