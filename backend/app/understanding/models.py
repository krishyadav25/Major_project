"""Typed contracts for Milestone 6 Query Understanding and Applicant Profiling."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class QueryIntent(str, Enum):
    """Supported user intent categories for scheme QA and eligibility routing."""

    GENERAL_INFO = "general_info"
    ELIGIBILITY = "eligibility"
    BENEFITS = "benefits"
    APPLICATION_PROCEDURE = "application_procedure"
    REQUIRED_DOCUMENTS = "required_documents"
    SCHEME_COMPARISON = "scheme_comparison"
    FOLLOW_UP = "follow_up"
    UNSUPPORTED_OR_AMBIGUOUS = "unsupported_or_ambiguous"


class IncomeCadence(str, Enum):
    """Explicit time period stated for user income (never inferred silently)."""

    MONTHLY = "monthly"
    ANNUAL = "annual"
    UNKNOWN = "unknown"


class LandUnit(str, Enum):
    """Supported landholding measurement units."""

    HECTARE = "hectare"
    ACRE = "acre"
    BIGHA = "bigha"
    UNKNOWN = "unknown"


class ResidenceType(str, Enum):
    """Explicit rural vs. urban residence category."""

    RURAL = "rural"
    URBAN = "urban"
    UNKNOWN = "unknown"


class ApplicantProfile(BaseModel):
    """Session-scoped structured applicant facts explicitly stated by the user.

    Never stores Aadhaar numbers, bank account numbers, or unnecessary PII.
    Explicitly distinguishes ``None`` (missing/unknown) from ``False`` and ``0``.
    """

    age: int | None = Field(default=None, ge=0, le=120)
    is_senior_citizen_70_plus: bool | None = None
    income_amount: float | None = Field(default=None, ge=0.0)
    income_cadence: IncomeCadence = IncomeCadence.UNKNOWN
    income_monthly_inr: float | None = Field(default=None, ge=0.0)
    income_annual_inr: float | None = Field(default=None, ge=0.0)

    landholding_value: float | None = Field(default=None, ge=0.0)
    landholding_unit: LandUnit = LandUnit.UNKNOWN
    landholding_hectares: float | None = Field(default=None, ge=0.0)

    residence_type: ResidenceType = ResidenceType.UNKNOWN
    occupation: str | None = None
    household_notes: list[str] = Field(default_factory=list)

    # PM-Kisan / Exclusion attributes
    is_farmer_family: bool | None = None
    owns_cultivable_land: bool | None = None
    is_institutional_landholder: bool | None = None
    holds_constitutional_post: bool | None = None
    is_govt_employee: bool | None = None
    is_mts_or_group_d_employee: bool | None = None
    monthly_pension_inr: float | None = Field(default=None, ge=0.0)
    pays_income_tax: bool | None = None
    is_registered_professional: bool | None = None
    is_nri: bool | None = None

    # Ayushman Bharat attributes
    secc_deprivation_or_occupational_match: bool | None = None
    has_other_public_health_insurance: bool | None = None
    willing_to_opt_into_pmjay: bool | None = None

    # PM Mudra Yojana borrower attributes
    is_non_corporate_enterprise: bool | None = None
    loan_amount_inr: float | None = Field(default=None, ge=0.0)
    previous_tarun_loan_repaid: bool | None = None

    # PMAY-G housing attributes
    has_pucca_house: bool | None = None
    is_houseless: bool | None = None
    kutcha_rooms_count: int | None = Field(default=None, ge=0, le=20)

    # Sukanya Samriddhi Yojana account-opening attributes
    is_girl_child: bool | None = None
    girl_child_age: int | None = Field(default=None, ge=0, le=120)
    existing_ssy_accounts_in_family: int | None = Field(default=None, ge=0, le=20)
    is_multiple_birth_first_two_orders: bool | None = None
    deposit_amount_fy_inr: float | None = Field(default=None, ge=0.0)

    # Exact user substring provenance keyed by field name
    provenance: dict[str, str] = Field(default_factory=dict)

    def populated_fields(self) -> list[str]:
        """Return names of explicitly populated profile fields (preserving 0 and False)."""
        ignored = {
            "provenance",
            "household_notes",
            "income_cadence",
            "landholding_unit",
            "residence_type",
        }
        fields: list[str] = []
        for name, val in self.model_dump().items():
            if name in ignored:
                continue
            if val is not None:
                fields.append(name)
        if self.residence_type != ResidenceType.UNKNOWN:
            fields.append("residence_type")
        if self.income_cadence != IncomeCadence.UNKNOWN:
            fields.append("income_cadence")
        if self.landholding_unit != LandUnit.UNKNOWN:
            fields.append("landholding_unit")
        if self.household_notes:
            fields.append("household_notes")
        return sorted(set(fields))

    def to_safe_log_summary(self) -> dict[str, Any]:
        """Return a redacted diagnostic summary safe for structured logging."""
        return {
            "populated_fields": self.populated_fields(),
            "income_cadence": self.income_cadence.value,
            "landholding_unit": self.landholding_unit.value,
            "residence_type": self.residence_type.value,
            "provenance_keys": sorted(self.provenance.keys()),
        }

    def merge_from(
        self,
        incoming: ApplicantProfile,
        correction_fields: set[str] | None = None,
    ) -> list[str]:
        """Merge explicitly supplied attributes into this profile cleanly.

        Distinguishes ``None`` (missing) from ``False`` and ``0``: a new
        ``None`` never erases previously established knowledge, while any
        explicit non-None update (or correction) overwrites cleanly.
        Returns sorted list of updated field names.
        """
        updated: list[str] = []
        corrections = correction_fields or set()

        for field_name in type(self).model_fields:
            if field_name in {"provenance", "household_notes"}:
                continue
            new_val = getattr(incoming, field_name)
            cur_val = getattr(self, field_name)

            if field_name == "income_cadence":
                if new_val != IncomeCadence.UNKNOWN and (
                    new_val != cur_val or field_name in corrections
                ):
                    setattr(self, field_name, new_val)
                    updated.append(field_name)
                elif field_name in corrections and incoming.income_amount is not None:
                    # Explicitly re-set cadence to unknown if user corrected income without cadence
                    setattr(self, field_name, IncomeCadence.UNKNOWN)
                    updated.append(field_name)
                continue

            if field_name == "landholding_unit":
                if new_val != LandUnit.UNKNOWN and (
                    new_val != cur_val or field_name in corrections
                ):
                    setattr(self, field_name, new_val)
                    updated.append(field_name)
                continue

            if field_name == "residence_type":
                if new_val != ResidenceType.UNKNOWN and (
                    new_val != cur_val or field_name in corrections
                ):
                    setattr(self, field_name, new_val)
                    updated.append(field_name)
                continue

            if new_val is not None:
                setattr(self, field_name, new_val)
                updated.append(field_name)

        # Keep cadence-derived fields synchronized with corrections
        if (
            incoming.income_amount is not None
            and incoming.income_cadence == IncomeCadence.UNKNOWN
            and ("income_amount" in corrections or self.income_cadence == IncomeCadence.UNKNOWN)
        ):
            self.income_cadence = IncomeCadence.UNKNOWN
            self.income_monthly_inr = None
            self.income_annual_inr = None

        # Keep landholding unit conversions synchronized if corrected to bigha
        if incoming.landholding_value is not None and incoming.landholding_hectares is None:
            self.landholding_hectares = None

        for note in incoming.household_notes:
            if note not in self.household_notes:
                self.household_notes.append(note)
                updated.append("household_notes")

        for k, phrase in incoming.provenance.items():
            self.provenance[k] = phrase

        return sorted(set(updated))


class QueryUnderstandingResult(BaseModel):
    """Typed output produced by QueryUnderstander for downstream dialogue/reasoning."""

    original_text: str
    language: str
    intent: QueryIntent
    intent_source: str = "deterministic_rules"
    canonical_schemes: list[str] = Field(default_factory=list)
    primary_scheme: str | None = None
    has_multiple_schemes: bool = False
    has_ambiguous_pmay: bool = False
    unsupported_schemes: list[str] = Field(default_factory=list)
    rewritten_query: str
    extracted_profile: ApplicantProfile = Field(default_factory=ApplicantProfile)
    correction_detected: bool = False
    corrected_fields: list[str] = Field(default_factory=list)
    privacy_warnings: list[str] = Field(default_factory=list)
