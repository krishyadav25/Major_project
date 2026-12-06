"""Loader and integrity validator for verified scheme eligibility rules."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from app.core.config import ROOT_DIR
from app.core.schemes import canonicalize_scheme_name
from app.eligibility.models import EligibilityRuleCatalog, SchemeRuleSet
from app.understanding.models import ApplicantProfile

DEFAULT_RULES_PATH: Path = ROOT_DIR / "configs" / "eligibility_rules.json"


@lru_cache(maxsize=1)
def load_eligibility_catalog(
    rules_path: Path = DEFAULT_RULES_PATH,
) -> EligibilityRuleCatalog:
    """Load, validate, and cache verified scheme eligibility rules from JSON."""
    payload = json.loads(rules_path.read_text(encoding="utf-8"))
    catalog = EligibilityRuleCatalog.model_validate(payload)

    valid_profile_fields = set(ApplicantProfile.model_fields.keys())
    for scheme_set in catalog.schemes:
        for rule in scheme_set.rules:
            for field_name in rule.required_fields:
                if field_name not in valid_profile_fields:
                    raise ValueError(
                        f"Rule {rule.rule_id!r} references unknown ApplicantProfile field {field_name!r}."
                    )
            if rule.exempt_if_true and rule.exempt_if_true not in valid_profile_fields:
                raise ValueError(
                    f"Rule {rule.rule_id!r} references unknown exemption field {rule.exempt_if_true!r}."
                )
    return catalog


def get_scheme_ruleset(
    scheme_name: str | None,
    catalog: EligibilityRuleCatalog | None = None,
) -> SchemeRuleSet | None:
    """Return the verified SchemeRuleSet for a scheme name or alias, or None."""
    if not scheme_name:
        return None
    canonical = canonicalize_scheme_name(scheme_name)
    if canonical is None:
        return None
    cat = catalog or load_eligibility_catalog()
    for scheme_set in cat.schemes:
        if scheme_set.scheme_id == canonical:
            return scheme_set
    return None
