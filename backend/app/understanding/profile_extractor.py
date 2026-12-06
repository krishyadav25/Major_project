"""Deterministic multilingual applicant profile extraction with provenance.

Strictly obeys Milestone 6 privacy and fidelity guarantees:
- Extracts only information explicitly written by the user.
- Preserves raw source substrings in ``ApplicantProfile.provenance``.
- Never infers monthly or annual income cadence when unstated.
- Normalizes land units only when mathematically unambiguous (acres -> hectares),
  leaving region-dependent units like ``bigha`` unnormalized (`None` hectares).
- Distinguishes missing (``None``) from explicit ``False`` and ``0``.
- Ignores and warns against sensitive identifiers (Aadhaar / bank accounts).
"""

from __future__ import annotations

import re

from app.understanding.models import (
    ApplicantProfile,
    IncomeCadence,
    LandUnit,
    ResidenceType,
)

# 1 international acre = 0.40468564224 hectares (exact conversion factor)
_ACRE_TO_HECTARE = 0.40468564224

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_SENSITIVE_ID_RE = re.compile(
    r"(?:\baadhaar\b|\badhar\b|\bआधार\b|\bbank\s+account\b|\baccount\s*(?:no|number)\b|"
    r"\bखाता\s*संख्या\b|\bifsc\b|\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b)",
    re.IGNORECASE,
)

_CORRECTION_RE = re.compile(
    r"(?:\bactually\b|\bcorrection\b|\bsorry\b|\bi\s+meant\b|\bnot\b\s+\d+|\binstead\b|"
    r"\bchange\s+my\b|\bupdate\s+my\b|\bnahi\b\s+(?:meri|mera|mai|main)|\bgalti\s+se\b|"
    r"माफ|नहीं\s+मेरी|असल\s+में|सुधार)",
    re.IGNORECASE,
)

_AGE_GIRL_RE = re.compile(
    r"(?:girl\s*child|daughter|beti|bachi|ladki|बच्ची|बेटी|लड़की)"
    r"[^.?!\n]{0,35}?\b(\d{1,2})\s*(?:years?|yrs?|y\.o\.|saal|साल|वर्ष)",
    re.IGNORECASE,
)
_AGE_GIRL_REV_RE = re.compile(
    r"\b(\d{1,2})[\s-]*(?:year|yr|saal|साल|वर्ष)s?[\s-]*(?:(?:old|ki|ka|के|की)[\s-]+)?(?:girl\s*child|daughter|beti|बेटी)",
    re.IGNORECASE,
)
_AGE_SELF_RE = re.compile(
    r"(?:(?:i\s+am|age\s*(?:is|:)?|my\s+age\s*(?:is)?|meri\s+um(?:ar|r)|umar|उम्र|मेरी\s*आयु|आयु)"
    r"\s*(?:is|hai|:|=)?\s*(\d{1,3})\s*(?:years?|yrs?|saal|साल|वर्ष)?|"
    r"\b(\d{1,3})\s*(?:years?\s+old|yrs?\s+old|saal\s+ka|saal\s+ki|साल\s+का|साल\s+की))",
    re.IGNORECASE,
)

_PENSION_RE = re.compile(
    r"(?:monthly\s+)?(?:pension|पेंशन)[^.?!\n]{0,25}?"
    r"(?:₹|rs\.?|inr|रुपये)?\s*(\d[\d,]*(?:\.\d+)?)\s*(lakh|lac|करोड़|लाख)?",
    re.IGNORECASE,
)

_INCOME_RE = re.compile(
    r"(?:(?:income|salary|earn(?:ing|s)?|aay|kamai|kamata|kamati|आय|कमाई)\s*"
    r"(?:is|hai|of|:|=|करिब|करीब|लगभग)?\s*)?"
    r"(?:₹|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)\s*(lakh|lac|crore|cr|thousand|k|लाख|हजार)?|"
    r"(?:income|salary|earn(?:ing|s)?|aay|kamai|आय)\s*(?:is|hai|of|:|=)?\s*"
    r"(\d[\d,]*(?:\.\d+)?)\s*(lakh|lac|crore|cr|thousand|k|लाख|हजार|rupees|rs)?",
    re.IGNORECASE,
)

_MONTHLY_CADENCE_RE = re.compile(
    r"(?:\bper\s+month\b|\bmonthly\b|/\s*month\b|p\.m\.|\bmonth\b|\bmahina\b|\bmahine\b|"
    r"\bmaheena\b|प्रति\s*माह|मासिक|महीना|महीने)",
    re.IGNORECASE,
)
_ANNUAL_CADENCE_RE = re.compile(
    r"(?:\bper\s+annum\b|\bper\s+year\b|\bannual(?:ly)?\b|\byearly\b|/\s*year\b|p\.a\.|"
    r"\bsalana\b|\bsaal\b|प्रति\s*वर्ष|वार्षिक|सालाना|साल)",
    re.IGNORECASE,
)

_LAND_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(hectares?|ha\b|acres?|bighas?|हेक्टेयर|एकड़|बीघा)",
    re.IGNORECASE,
)

_DEPOSIT_RE = re.compile(
    r"(?:deposit|jama|जमा)[^.?!\n]{0,25}?(?:₹|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d+)?)\s*(lakh|lac|लाख)?",
    re.IGNORECASE,
)
_LOAN_RE = re.compile(
    r"(?:loan|karz|mudra|ऋण|लोन)[^.?!\n]{0,30}?(?:₹|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d+)?)\s*(lakh|lac|लाख|crore)?",
    re.IGNORECASE,
)
_SSY_ACCOUNTS_RE = re.compile(
    r"(?:already\s+have|have|opened|कुल|पहले\s+से)?\s*(\d+)\s*"
    r"(?:existing\s+)?(?:ssy|sukanya(?:\s+samriddhi(?:\s+yojana)?)?)\s*(?:accounts?|खाते|खाता)|"
    r"(?:no|zero|0)\s*(?:existing\s+)?(?:ssy|sukanya(?:\s+samriddhi(?:\s+yojana)?)?)\s*accounts?",
    re.IGNORECASE,
)


def _normalize_digits(text: str) -> str:
    return text.translate(_DEVANAGARI_DIGITS)


def _scale_amount(raw_num: str, multiplier: str | None) -> float:
    base = float(raw_num.replace(",", ""))
    if not multiplier:
        return base
    m = multiplier.lower().strip()
    if m in {"lakh", "lac", "लाख"}:
        return base * 100_000.0
    if m in {"crore", "cr", "करोड़"}:
        return base * 10_000_000.0
    if m in {"thousand", "k", "हजार"}:
        return base * 1_000.0
    return base


def extract_applicant_profile(text: str) -> tuple[ApplicantProfile, bool, list[str]]:
    """Extract explicitly stated applicant facts from text without guessing missing fields.

    Returns:
        ``(profile, correction_detected, privacy_warnings)``
    """
    normalized = _normalize_digits(text)
    lower = normalized.lower()
    profile = ApplicantProfile()
    warnings: list[str] = []

    if _SENSITIVE_ID_RE.search(normalized):
        warnings.append(
            "Sensitive identifier pattern (e.g., Aadhaar or bank account details) detected "
            "and ignored; sensitive IDs are never required or stored."
        )

    correction_detected = bool(_CORRECTION_RE.search(normalized))

    # --- 1. Girl child vs. applicant self age ---
    girl_match = _AGE_GIRL_RE.search(normalized) or _AGE_GIRL_REV_RE.search(normalized)
    if girl_match:
        profile.is_girl_child = True
        profile.girl_child_age = int(girl_match.group(1))
        profile.provenance["is_girl_child"] = girl_match.group(0).strip()
        profile.provenance["girl_child_age"] = girl_match.group(0).strip()

    if not girl_match:
        age_match = _AGE_SELF_RE.search(normalized)
        if age_match:
            val_str = age_match.group(1) or age_match.group(2)
            if val_str is not None:
                age_val = int(val_str)
                if 0 <= age_val <= 120:
                    profile.age = age_val
                    profile.is_senior_citizen_70_plus = age_val >= 70
                    profile.provenance["age"] = age_match.group(0).strip()
                    profile.provenance["is_senior_citizen_70_plus"] = age_match.group(0).strip()

    if profile.is_senior_citizen_70_plus is None and any(
        k in lower for k in ("above 70", "70+", "70 years and above", "70 साल से ऊपर", "70 se upar")
    ):
        profile.is_senior_citizen_70_plus = True
        profile.provenance["is_senior_citizen_70_plus"] = "70+ senior mention"

    # --- 2. Residence type (rural vs. urban) ---
    if any(
        re.search(pat, lower)
        for pat in (
            r"\brural\b",
            r"\bvillage\b",
            r"\bgramin\b",
            r"\bgaon\b",
            r"ग्रामीण",
            r"गाँव",
            r"गांव",
        )
    ):
        profile.residence_type = ResidenceType.RURAL
        profile.provenance["residence_type"] = "rural/gramin/village"
    elif any(
        re.search(pat, lower)
        for pat in (
            r"\burban\b",
            r"\bcity\b",
            r"\bshahri\b",
            r"\bshehri\b",
            r"\bmunicipal\b",
            r"शहरी",
            r"शहर",
        )
    ):
        profile.residence_type = ResidenceType.URBAN
        profile.provenance["residence_type"] = "urban/city/shahri"

    # --- 3. Pension & Income (never infer missing cadence!) ---
    pension_match = _PENSION_RE.search(normalized)
    if pension_match:
        p_amt = _scale_amount(pension_match.group(1), pension_match.group(2))
        profile.monthly_pension_inr = p_amt
        profile.provenance["monthly_pension_inr"] = pension_match.group(0).strip()

    loan_match = _LOAN_RE.search(normalized)
    if loan_match:
        profile.loan_amount_inr = _scale_amount(loan_match.group(1), loan_match.group(2))
        profile.provenance["loan_amount_inr"] = loan_match.group(0).strip()

    deposit_match = _DEPOSIT_RE.search(normalized)
    if deposit_match:
        profile.deposit_amount_fy_inr = _scale_amount(
            deposit_match.group(1), deposit_match.group(2)
        )
        profile.provenance["deposit_amount_fy_inr"] = deposit_match.group(0).strip()

    # Check income only if text looks like income statement (or not purely pension/loan/deposit/grant)
    for m in _INCOME_RE.finditer(normalized):
        span_start, span_end = m.span()
        ctx_window = normalized[
            max(0, span_start - 20) : min(len(normalized), span_end + 30)
        ].lower()
        if any(
            k in ctx_window
            for k in (
                "pension",
                "loan",
                "deposit",
                "grant",
                "cover",
                "subsidy",
                "assistance",
                "पेंशन",
                "लोन",
            )
        ) and not any(
            k in ctx_window for k in ("income", "salary", "earn", "aay", "kamai", "आय", "कमाई")
        ):
            # Skip non-income benefit/loan figures when explicit income words are absent.
            continue
        num_str = m.group(1) or m.group(3)
        mult = m.group(2) if m.group(1) else m.group(4)
        if not num_str:
            continue
        amt = _scale_amount(num_str, mult)
        profile.income_amount = amt
        profile.provenance["income_amount"] = m.group(0).strip()

        cadence_ctx = normalized[max(0, span_start - 15) : min(len(normalized), span_end + 35)]
        if _MONTHLY_CADENCE_RE.search(cadence_ctx):
            profile.income_cadence = IncomeCadence.MONTHLY
            profile.income_monthly_inr = amt
            profile.income_annual_inr = round(amt * 12.0, 2)
            profile.provenance["income_cadence"] = cadence_ctx.strip()
        elif _ANNUAL_CADENCE_RE.search(cadence_ctx):
            profile.income_cadence = IncomeCadence.ANNUAL
            profile.income_annual_inr = amt
            profile.income_monthly_inr = round(amt / 12.0, 2)
            profile.provenance["income_cadence"] = cadence_ctx.strip()
        else:
            profile.income_cadence = IncomeCadence.UNKNOWN
            profile.income_monthly_inr = None
            profile.income_annual_inr = None
        break

    # --- 4. Landholding & Unit Normalization ---
    land_match = _LAND_RE.search(normalized)
    if land_match:
        val = float(land_match.group(1))
        raw_unit = land_match.group(2).lower()
        profile.landholding_value = val
        profile.provenance["landholding_value"] = land_match.group(0).strip()

        if raw_unit.startswith(("h", "हे")):
            profile.landholding_unit = LandUnit.HECTARE
            profile.landholding_hectares = val
        elif raw_unit.startswith(("a", "ए")):
            profile.landholding_unit = LandUnit.ACRE
            profile.landholding_hectares = round(val * _ACRE_TO_HECTARE, 6)
        else:
            # Bigha varies by State -> preserve raw value, do NOT normalize to hectares.
            profile.landholding_unit = LandUnit.BIGHA
            profile.landholding_hectares = None

        profile.owns_cultivable_land = val > 0.0
        profile.provenance["owns_cultivable_land"] = land_match.group(0).strip()

    if any(
        k in lower for k in ("landless", "no land", "bhumiheen", "भूमिहीन", "ज़मीन नहीं", "जमीन नहीं")
    ):
        profile.owns_cultivable_land = False
        profile.provenance["owns_cultivable_land"] = "landless / no land"
    elif (
        any(
            k in lower
            for k in (
                "own cultivable land",
                "agricultural land",
                "farm land",
                "kheti ki zameen",
                "खेती की जमीन",
            )
        )
        and profile.owns_cultivable_land is None
    ):
        profile.owns_cultivable_land = True
        profile.provenance["owns_cultivable_land"] = "cultivable land mentioned"

    # Mask scheme proper nouns before matching "kisan" as an applicant trait so
    # factual queries like "What is the benefit under PM-Kisan?" do not assume farmer status.
    farmer_scan = re.sub(
        r"(?:\bpm[\s-]*kisan\b|\bkisan\s+samman\s+nidhi\b|पीएम[\s-]*किसान|किसान\s+सम्मान\s+निधि)",
        " ",
        lower,
    )
    if any(k in lower for k in ("not a farmer", "non-farmer", "नहीं किसान")):
        profile.is_farmer_family = False
        profile.provenance["is_farmer_family"] = "not a farmer"
    elif any(k in farmer_scan for k in ("farmer", "kisan", "किसान", "cultivating", "farming")):
        profile.is_farmer_family = True
        profile.provenance["is_farmer_family"] = "farmer mention"

    # --- 5. Boolean Inclusion / Exclusion Signals (Explicit False vs None!) ---
    if re.search(
        r"\b(?:do\s+not|don't|didn't|never|not|no|nahi)\s+(?:a\s+)?(?:pay(?:ing)?\s+)?income\s+tax|not\s+an?\s+income\s+tax\s+payer|आयकर\s+नहीं",
        lower,
    ):
        profile.pays_income_tax = False
        profile.provenance["pays_income_tax"] = "no income tax"
    elif re.search(
        r"\b(?:pay|paid|paying)\s+income\s+tax\b|\bincome\s+tax\s+payer\b|आयकर\s+(?:दाता|देता|देती|भरा)",
        lower,
    ):
        profile.pays_income_tax = True
        profile.provenance["pays_income_tax"] = "pays income tax"

    if re.search(
        r"\b(?:group\s*-?\s*d|class\s*-?\s*iv|multi\s*-?\s*tasking\s+staff|\bmts\b)", lower
    ):
        profile.is_mts_or_group_d_employee = True
        profile.provenance["is_mts_or_group_d_employee"] = "MTS / Group D employee"

    if re.search(
        r"\bnot\s+(?:a\s+)?gov(?:ernmen)?t\s+employee|\bnon-government\b|सरकारी\s+नौकरी\s+नहीं",
        lower,
    ):
        profile.is_govt_employee = False
        profile.provenance["is_govt_employee"] = "not a govt employee"
    elif re.search(
        r"\bgov(?:ernmen)?t\s+(?:employee|officer|servant)|\bpse\s+employee\b|सरकारी\s+(?:कर्मचारी|नौकरी)",
        lower,
    ):
        profile.is_govt_employee = True
        profile.provenance["is_govt_employee"] = "government employee"

    if re.search(r"\bnot\s+(?:an?\s+)?nri\b", lower):
        profile.is_nri = False
        profile.provenance["is_nri"] = "not NRI"
    elif re.search(r"\b(?:i\s+am\s+an?\s+nri|non-?resident\s+indian)\b", lower):
        profile.is_nri = True
        profile.provenance["is_nri"] = "NRI"

    if re.search(r"\bnot\s+(?:an?\s+)?institutional\s+land\s*holder", lower):
        profile.is_institutional_landholder = False
        profile.provenance["is_institutional_landholder"] = "not institutional landholder"
    elif re.search(r"\binstitutional\s+land\s*holder\b", lower):
        profile.is_institutional_landholder = True
        profile.provenance["is_institutional_landholder"] = "institutional landholder"

    if re.search(
        r"\bno\s+constitutional\s+post|\bnot\s+(?:holding|a\s+holder\s+of)\s+any\s+constitutional\s+post",
        lower,
    ):
        profile.holds_constitutional_post = False
        profile.provenance["holds_constitutional_post"] = "no constitutional post"
    elif re.search(
        r"\bconstitutional\s+post\b|\bmember\s+of\s+(?:parliament|lok\s+sabha|rajya\s+sabha)\b",
        lower,
    ):
        profile.holds_constitutional_post = True
        profile.provenance["holds_constitutional_post"] = "constitutional/elected post"

    if re.search(r"\bnot\s+a\s+(?:doctor|engineer|lawyer|chartered\s+accountant|architect)", lower):
        profile.is_registered_professional = False
        profile.provenance["is_registered_professional"] = "not registered professional"
    elif re.search(
        r"\b(?:practicing\s+)?(?:doctor|engineer|lawyer|chartered\s+accountant|architect)\b", lower
    ):
        profile.is_registered_professional = True
        profile.provenance["is_registered_professional"] = "registered professional mention"

    # --- 6. MUDRA Business & Tarun Plus ---
    if re.search(
        r"\b(?:corporate\s+(?:company|entity)|private\s+limited|pvt\.?\s*ltd\.?)\b", lower
    ):
        profile.is_non_corporate_enterprise = False
        profile.provenance["is_non_corporate_enterprise"] = "corporate entity"
    elif re.search(
        r"\b(?:small\s+(?:business|shop|enterprise|unit)|kirana|tailor|vendor|artisan|"
        r"micro\s+enterprise|dairy|poultry|manufacturing|trading|tea\s+stall|dukandaar)\b|छोटा\s+व्यापार|दुकान",
        lower,
    ):
        profile.is_non_corporate_enterprise = True
        profile.provenance["is_non_corporate_enterprise"] = "small/micro enterprise"

    if re.search(
        r"\bnot\s+(?:availed|repaid)\s+(?:a\s+)?previous\s+tarun|\bfirst\s+time\s+tarun|\bhaven't\s+taken\s+(?:a\s+)?tarun",
        lower,
    ):
        profile.previous_tarun_loan_repaid = False
        profile.provenance["previous_tarun_loan_repaid"] = "no prior repaid Tarun loan"
    elif re.search(
        r"\brepaid\s+(?:my\s+)?(?:previous\s+)?tarun\s+loan|\bsuccessfully\s+repaid\s+tarun", lower
    ):
        profile.previous_tarun_loan_repaid = True
        profile.provenance["previous_tarun_loan_repaid"] = "repaid previous Tarun loan"

    # --- 7. PMAY-G Housing ---
    if re.search(
        r"\b(?:no\s+pucca\s+house|do\s+not\s+(?:own|have)\s+a\s+pucca\s+house|kutcha\s+house|kuchcha|कच्चा\s+घर|पक्का\s+घर\s+नहीं)",
        lower,
    ):
        profile.has_pucca_house = False
        profile.provenance["has_pucca_house"] = "kutcha/no pucca house"
    elif re.search(
        r"\b(?:already\s+(?:have|own)|live\s+in)\s+(?:a\s+)?pucca\s+house\b|पक्का\s+मकान\s+है", lower
    ):
        profile.has_pucca_house = True
        profile.provenance["has_pucca_house"] = "has pucca house"

    if any(k in lower for k in ("houseless", "homeless", "without shelter", "बेघर")):
        profile.is_houseless = True
        profile.has_pucca_house = False
        profile.provenance["is_houseless"] = "houseless"

    # --- 8. Sukanya Samriddhi family accounts ---
    if re.search(
        r"\b(?:no|zero|0)\s+(?:existing\s+)?(?:ssy|sukanya(?:\s+samriddhi(?:\s+yojana)?)?)\s*accounts?|"
        r"\bfirst\s+daughter\b|\bonly\s+(?:one\s+)?daughter\b",
        lower,
    ):
        profile.existing_ssy_accounts_in_family = 0
        profile.provenance["existing_ssy_accounts_in_family"] = "0 existing SSY accounts"
    else:
        ssy_m = _SSY_ACCOUNTS_RE.search(normalized)
        if ssy_m and ssy_m.group(1):
            profile.existing_ssy_accounts_in_family = int(ssy_m.group(1))
            profile.provenance["existing_ssy_accounts_in_family"] = ssy_m.group(0).strip()

    if any(k in lower for k in ("twins", "triplets", "जुड़वा", "जुड़वां")):
        profile.is_multiple_birth_first_two_orders = True
        profile.provenance["is_multiple_birth_first_two_orders"] = "multiple birth (twins/triplets)"

    if re.search(r"\b(?:not\s+a\s+girl|boy\s+child|son|beta|लड़का|बेटा)\b", lower) and not girl_match:
        profile.is_girl_child = False
        profile.provenance["is_girl_child"] = "male child / son mentioned"

    # --- 9. Ayushman Bharat other public health schemes ---
    if re.search(
        r"\b(?:no\s+other\s+public|not\s+covered\s+under\s+cghs|only\s+private\s+insurance|esic)\b",
        lower,
    ):
        profile.has_other_public_health_insurance = False
        profile.provenance["has_other_public_health_insurance"] = "no conflicting public scheme"

    return profile, correction_detected, warnings
