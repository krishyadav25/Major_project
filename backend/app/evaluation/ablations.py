"""Controlled ablation configurations and threshold sweep definitions (Part E)."""

from __future__ import annotations

from pydantic import BaseModel, Field

DEFAULT_THRESHOLD_CANDIDATES: tuple[float, ...] = (0.4, 0.5, 0.6, 0.7, 0.8)


class AblationConfig(BaseModel):
    """Defines a single controlled experimental configuration isolating one component."""

    name: str
    description: str
    use_bm25: bool = True
    use_claim_decomposition: bool = True
    use_sufficiency_gate: bool = True
    use_targeted_retrieval: bool = True
    use_evidence_validation: bool = True
    use_conflict_detection: bool = True
    confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    top_k: int = Field(default=3, ge=1, le=20)
    is_threshold_sweep: bool = False


STANDARD_ABLATIONS: dict[str, AblationConfig] = {
    "full": AblationConfig(
        name="full",
        description="Full Proposed Adapted Reasoning RAG (baseline reference configuration).",
        confidence_threshold=0.6,
    ),
    "without_bm25": AblationConfig(
        name="without_bm25",
        description="Removes BM25 sparse branch and RRF; isolates dense BGE-M3 contribution.",
        use_bm25=False,
    ),
    "without_claim_decomposition": AblationConfig(
        name="without_claim_decomposition",
        description="Replaces LLM ClaimDecomposer with a single whole-question FACTUAL claim.",
        use_claim_decomposition=False,
    ),
    "without_sufficiency_gate": AblationConfig(
        name="without_sufficiency_gate",
        description="Replaces conservative SufficiencyGate with lenient pass-through whenever any passage is retrieved.",
        use_sufficiency_gate=False,
    ),
    "without_targeted_retrieval": AblationConfig(
        name="without_targeted_retrieval",
        description="Disables Round-1 targeted re-retrieval for missing core claims.",
        use_targeted_retrieval=False,
    ),
}


def build_threshold_ablation_configs(
    candidates: tuple[float, ...] = DEFAULT_THRESHOLD_CANDIDATES,
) -> list[AblationConfig]:
    """Generate frozen threshold-sweep ablation configs for DEV calibration only."""
    return [
        AblationConfig(
            name=f"threshold_{val:.1f}".replace(".", "_"),
            description=(
                f"Uncalibrated confidence threshold sweep tau={val:.1f} "
                "(evaluated strictly on development split)."
            ),
            confidence_threshold=val,
            is_threshold_sweep=True,
        )
        for val in candidates
    ]


def get_all_ablation_configs() -> dict[str, AblationConfig]:
    """Return standard structural ablations plus threshold sweep configurations."""
    combined = dict(STANDARD_ABLATIONS)
    for cfg in build_threshold_ablation_configs():
        combined[cfg.name] = cfg
    return combined
