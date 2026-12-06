"""Build and strictly verify the Milestone 9A 150-question trilingual evaluation dataset.

All gold doc_ids, page numbers, and evidence spans are validated character-for-character
against the SHA-256-verified official government PDFs under ``data/raw/``. Every record
is marked ``pending_human_review`` until manually verified by a human annotator.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import ROOT_DIR
from app.eligibility.models import EligibilityOutcome
from app.evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    DEFAULT_DEV_PATH,
    DEFAULT_TEST_PATH,
    assign_deterministic_family_split,
    dataset_summary,
    save_evaluation_dataset,
    validate_gold_evidence_against_manifest,
    validate_no_family_leakage,
)
from app.evaluation.models import (
    AnnotationStatus,
    AnswerabilityStatus,
    EvaluationQuestion,
    EvaluationSplit,
    ExpectedAtomicClaim,
    QuestionCategory,
)

# Canonical document IDs matching data/corpus_manifest.json
DOC_PMK_GUIDE = "pm_kisan_pmkisan_operational_guidelines_2020_ae82cac8"
DOC_PMK_LS = "pm_kisan_pmkisan_ls_q2589_2025_710a59dc"
DOC_PMJAY_BIS = "ayushman_bharat_pmjay_bis_guidelines_2019_5ce01373"
DOC_PMJAY_RS = "ayushman_bharat_pmjay_rs_q1711_2024_dc4d2387"
DOC_PMMY_RS = "pm_mudra_yojana_pmmy_rs_q3604_2026_b80a7aad"
DOC_PMMY_LS = "pm_mudra_yojana_pmmy_ls_q2415_2026_4867eded"
DOC_PMMY_PLI = "pm_mudra_yojana_mudra_eligibility_criteria_2025_5ba7cf40"
DOC_PMAYG_FW = "pmay_g_pmayg_framework_2022_760134a1"
DOC_PMAYG_LS = "pmay_g_pmayg_ls_q5003_2025_c8c5c6c2"
DOC_SSY_RULES = "sukanya_samriddhi_yojana_ssy_rules_2019_consolidated_09413865"
DOC_SSY_RATE = "sukanya_samriddhi_yojana_ssy_interest_rate_amendment_2024_d69ca27e"


def _claim(
    idx: int,
    text: str,
    *,
    doc_ids: list[str] | None = None,
    pages: list[int] | None = None,
    importance: str = "core",
    claim_type: str = "factual",
    supported: bool = True,
) -> ExpectedAtomicClaim:
    return ExpectedAtomicClaim(
        claim_index=idx,
        text=text,
        importance=importance,  # type: ignore[arg-type]
        claim_type=claim_type,  # type: ignore[arg-type]
        gold_doc_ids=doc_ids or [],
        gold_pages=pages or [],
        expected_supported=supported,
    )


def _family_specs() -> list[dict[str, Any]]:
    """50 trilingual families (10 per scheme -> 150 total questions across EN/HI/Hinglish)."""
    return [
        # =====================================================================
        # 1. PM-KISAN (10 families: 3 factual, 2 elig, 2 multi, 1 unans, 1 conflict, 1 ambig)
        # =====================================================================
        {
            "family_id": "pmk_fam_01",
            "scheme_id": "PM-Kisan",
            "category": QuestionCategory.FACTUAL_BENEFIT,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMK_GUIDE],
            "pages": [2],
            "spans": ["Rs.6000/- per year is released by the Central Government online directly"],
            "expected_answer": "Under PM-KISAN, eligible landholder farmer families receive Rs. 6,000 per year directly into their bank accounts via Direct Benefit Transfer.",
            "real_world_note": "Fully answerable in operational guidelines p. 2.",
            "claims": [
                _claim(
                    0,
                    "PM-KISAN releases Rs. 6,000 per year via Direct Benefit Transfer.",
                    doc_ids=[DOC_PMK_GUIDE],
                    pages=[2],
                )
            ],
            "q": {
                "en": "What is the annual financial benefit released under PM-Kisan?",
                "hi": "पीएम-किसान योजना के तहत प्रति वर्ष कितनी वित्तीय सहायता राशि दी जाती है?",
                "hinglish": "PM-Kisan yojana ke tahat har saal kitni financial sahayata milti hai?",
            },
        },
        {
            "family_id": "pmk_fam_02",
            "scheme_id": "PM-Kisan",
            "category": QuestionCategory.FACTUAL_BENEFIT,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMK_GUIDE],
            "pages": [2],
            "spans": [
                "a family comprising of husband, wife and minor children who owns cultivable land as per land records"
            ],
            "expected_answer": "For PM-KISAN, a landholder farmer family is defined as husband, wife, and minor children who own cultivable land as per State/UT land records.",
            "real_world_note": "Directly defined in Clause 3 of Operational Guidelines p. 2.",
            "claims": [
                _claim(
                    0,
                    "PM-KISAN defines a farmer family as husband, wife, and minor children owning cultivable land.",
                    doc_ids=[DOC_PMK_GUIDE],
                    pages=[2],
                )
            ],
            "q": {
                "en": "How does PM-Kisan define a landholder farmer's family?",
                "hi": "पीएम-किसान दिशानिर्देशों में भूमिधारक किसान परिवार की क्या परिभाषा है?",
                "hinglish": "PM-Kisan mein landholder farmer family ki definition kya hai?",
            },
        },
        {
            "family_id": "pmk_fam_03",
            "scheme_id": "PM-Kisan",
            "category": QuestionCategory.FACTUAL_BENEFIT,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMK_LS],
            "pages": [2],
            "spans": ["disbursed over ₹ 4.09 lakh Crore through 21 instalments since inception"],
            "expected_answer": "According to Lok Sabha Q.2589 (Dec 2025), over Rs. 4.09 lakh crore has been disbursed across 21 instalments, requiring State/UT verification, land records, Aadhaar bank seeding, and e-KYC.",
            "real_world_note": "Directly answerable in LS Q.2589 p. 2 (as on Nov/Dec 2025).",
            "claims": [
                _claim(
                    0,
                    "Government of India has disbursed over Rs. 4.09 lakh crore across 21 PM-KISAN instalments.",
                    doc_ids=[DOC_PMK_LS],
                    pages=[2],
                )
            ],
            "q": {
                "en": "How much total amount and how many instalments have been disbursed nationwide under PM-Kisan?",
                "hi": "पीएम-किसान के अंतर्गत देश भर में कुल कितनी राशि और कितनी किस्तें वितरित की जा चुकी हैं?",
                "hinglish": "PM-Kisan mein ab tak desh bhar mein kul kitni rashi aur kitni kistein jaari hui hain?",
            },
        },
        {
            "family_id": "pmk_fam_04",
            "scheme_id": "PM-Kisan",
            "category": QuestionCategory.ELIGIBILITY,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMK_GUIDE],
            "pages": [3],
            "spans": ["All Persons who paid Income Tax in last assessment year."],
            "expected_answer": "Not eligible: under Exclusion Clause 4.1(b)(v), persons who paid Income Tax in the last assessment year are excluded from PM-KISAN even if they own cultivable land.",
            "expected_outcome": EligibilityOutcome.NOT_ELIGIBLE,
            "real_world_note": "Deterministically NOT_ELIGIBLE per Clause 4.1(b)(v).",
            "claims": [
                _claim(
                    0,
                    "Persons who paid Income Tax in the last assessment year are excluded from PM-KISAN.",
                    claim_type="verification",
                    doc_ids=[DOC_PMK_GUIDE],
                    pages=[3],
                )
            ],
            "q": {
                "en": "I own 1.5 hectares of cultivable land, but I paid income tax last assessment year. Am I eligible for PM-Kisan?",
                "hi": "मेरे पास 1.5 हेक्टेयर खेती की जमीन है, लेकिन मैंने पिछले वर्ष आयकर भरा है। क्या मैं पीएम-किसान के लिए पात्र हूं?",
                "hinglish": "Mere paas 1.5 hectare zameen hai par maine pichle saal income tax bhara tha. Kya main PM-Kisan ke liye eligible hoon?",
            },
        },
        {
            "family_id": "pmk_fam_05",
            "scheme_id": "PM-Kisan",
            "category": QuestionCategory.ELIGIBILITY,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMK_GUIDE],
            "pages": [3],
            "spans": ["Excluding Multi Tasking Staff / Class IV / Group D employees"],
            "expected_answer": "Under PM-KISAN exclusions (Clause 4.1(b)(iii)-(iv), p. 3), Multi Tasking Staff / Class IV / Group D government employees and pensioners are explicitly exempted from both the government-employee and >= Rs. 10,000 monthly pension exclusions; however, full eligibility still requires verifying cultivable land ownership in State/UT land records and non-applicability of other exclusions (e.g., income tax, constitutional post, NRI).",
            "expected_outcome": EligibilityOutcome.NEED_MORE_INFORMATION,
            "clarif_required": True,
            "clarif_topics": ["owns_cultivable_land", "pays_income_tax", "other_exclusions"],
            "real_world_note": "Group D / MTS exemption from employee & pension exclusions is verified on p. 3; overall applicant eligibility cannot be finalized until land ownership and non-pension exclusions are confirmed.",
            "claims": [
                _claim(
                    0,
                    "Multi Tasking Staff / Class IV / Group D employees are exempted from the government employee and >= Rs. 10,000 monthly pension exclusions under PM-KISAN.",
                    claim_type="verification",
                    doc_ids=[DOC_PMK_GUIDE],
                    pages=[3],
                )
            ],
            "q": {
                "en": "I am a retired Group D / Multi Tasking Staff pensioner receiving Rs. 12,000 monthly pension. Am I eligible for PM-Kisan?",
                "hi": "मैं ₹12,000 मासिक पेंशन पाने वाला सेवानिवृत्त ग्रुप डी / एमटीएस कर्मचारी हूं। क्या मैं पीएम-किसान के लिए पात्र हूं?",
                "hinglish": "Main Rs 12,000 monthly pension paane wala retired Group D / MTS employee hoon. Kya main PM-Kisan ke liye eligible hoon?",
            },
        },
        {
            "family_id": "pmk_fam_06",
            "scheme_id": "PM-Kisan",
            "category": QuestionCategory.MULTI_CLAIM,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMK_GUIDE, DOC_PMK_GUIDE, DOC_PMK_LS],
            "pages": [2, 3, 2],
            "spans": [
                "Rs.6000/- per year is released by the Central Government",
                "linking of Aadhaar with their bank accounts and e-KYC for successful transfer of the benefits",
                "Non-resident Indians (NRIs) in terms of the provisions of the Income Tax Act, 1961 shall be excluded",
            ],
            "expected_answer": "PM-KISAN provides Rs. 6,000/year, excludes NRIs under the Income Tax Act 1961, and mandates Aadhaar-seeded bank accounts and e-KYC for benefit transfer.",
            "real_world_note": "Spans two separate PM-KISAN documents across 2020 and 2025.",
            "claims": [
                _claim(
                    0,
                    "PM-KISAN provides Rs. 6,000 per year financial benefit.",
                    doc_ids=[DOC_PMK_GUIDE],
                    pages=[2],
                ),
                _claim(
                    1,
                    "NRIs are excluded from PM-KISAN benefits.",
                    claim_type="verification",
                    doc_ids=[DOC_PMK_GUIDE],
                    pages=[3],
                ),
                _claim(
                    2,
                    "Beneficiaries must link Aadhaar with bank accounts and complete e-KYC.",
                    claim_type="verification",
                    doc_ids=[DOC_PMK_LS],
                    pages=[2],
                ),
            ],
            "q": {
                "en": "What is the annual PM-Kisan payout, are NRIs excluded, and is Aadhaar e-KYC mandatory for payment?",
                "hi": "पीएम-किसान में वार्षिक राशि कितनी है, क्या NRI अपात्र हैं, और क्या भुगतान के लिए आधार e-KYC अनिवार्य है?",
                "hinglish": "PM-Kisan mein salana kitne paise milte hain, kya NRI excluded hain, aur kya payment ke liye Aadhaar e-KYC zaroori hai?",
            },
        },
        {
            "family_id": "pmk_fam_07",
            "scheme_id": "PM-Kisan",
            "category": QuestionCategory.MULTI_CLAIM,
            "answerability": AnswerabilityStatus.PARTIAL_CORPUS,
            "corpus_answerable": False,
            "doc_ids": [DOC_PMK_GUIDE],
            "pages": [3],
            "spans": [
                "Doctors, Engineers, Lawyers, Chartered Accountants, and Architects registered with Professional bodies"
            ],
            "expected_answer": "Practicing registered Doctors, Engineers, Lawyers, CAs, and Architects are excluded under Clause 4.1(b)(vi); however, the corpus does not specify whether private school teachers are listed as an excluded professional body.",
            "real_world_note": "Tests partial answer + clean abstention on unverified second claim.",
            "claims": [
                _claim(
                    0,
                    "Registered practicing doctors and engineers are excluded from PM-KISAN.",
                    claim_type="verification",
                    doc_ids=[DOC_PMK_GUIDE],
                    pages=[3],
                ),
                _claim(
                    1,
                    "Private school teachers receive an explicit exemption or exclusion clause in PM-KISAN.",
                    doc_ids=[],
                    pages=[],
                    supported=False,
                ),
            ],
            "q": {
                "en": "Are registered practicing engineers excluded from PM-Kisan, and does the guideline grant an explicit concession for private school teachers?",
                "hi": "क्या पंजीकृत कार्यरत इंजीनियर पीएम-किसान से अपात्र हैं, और क्या दिशानिर्देशों में निजी स्कूल शिक्षकों के लिए कोई विशेष प्रावधान है?",
                "hinglish": "Kya registered practicing engineers PM-Kisan se excluded hain, aur kya guidelines mein private school teachers ke liye alag rule likha hai?",
            },
        },
        {
            "family_id": "pmk_fam_08",
            "scheme_id": "PM-Kisan",
            "category": QuestionCategory.UNANSWERABLE,
            "answerability": AnswerabilityStatus.UNANSWERABLE_CORPUS_MISSING,
            "corpus_answerable": False,
            "doc_ids": [],
            "pages": [],
            "spans": [],
            "expected_answer": "Cannot answer from the verified knowledge base: the indexed PM-KISAN documents make no mention of any free solar tractor subsidy.",
            "real_world_note": "Corpus-unanswerable and unsupported claim; system must abstain.",
            "claims": [
                _claim(
                    0,
                    "PM-KISAN provides a free solar tractor subsidy to registered farmers.",
                    supported=False,
                )
            ],
            "q": {
                "en": "Under PM-Kisan, how much subsidy is given to buy a free solar tractor?",
                "hi": "पीएम-किसान योजना के तहत मुफ्त सोलर ट्रैक्टर खरीदने के लिए कितनी सब्सिडी मिलती है?",
                "hinglish": "PM-Kisan ke tahat free solar tractor kharidne par kitni subsidy milti hai?",
            },
        },
        {
            "family_id": "pmk_fam_09",
            "scheme_id": "PM-Kisan",
            "category": QuestionCategory.CONTRADICTORY_OUTDATED,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMK_GUIDE],
            "pages": [4],
            "spans": [
                "Subsequent to 01.02.2019, there could be change in ownership due to the following reasons:- i) Transfer of ownership due to inheritance resulting out of death of the land owner."
            ],
            "expected_answer": "No conflict exists within the guidelines: while 01.02.2019 is the general land-ownership cut-off date, Clause 5.3.3 explicitly permits post-01.02.2019 transfer of ownership due to inheritance resulting from the death of the landowner, subject to other scheme conditions.",
            "real_world_note": "Temporal applicability exception (not a contradiction; answerability stays answerable_corpus so metrics do not treat it as conflicting_evidence).",
            "claims": [
                _claim(
                    0,
                    "PM-KISAN Clause 5.3.3 allows inheritance succession after 01.02.2019 upon landowner death.",
                    doc_ids=[DOC_PMK_GUIDE],
                    pages=[4],
                )
            ],
            "q": {
                "en": "If a farmer inherited cultivable land after 01.02.2019 following the death of a parent, are they barred by the 2019 ownership cut-off?",
                "hi": "यदि किसी किसान को 01.02.2019 के बाद माता-पिता के निधन के कारण विरासत में कृषि भूमि मिली है, तो क्या वह कट-ऑफ तिथि के कारण अपात्र होगा?",
                "hinglish": "Agar kisi kisan ko 01.02.2019 ke baad virasat mein zameen mili hai to kya woh PM-Kisan cut-off se bahar ho jata hai?",
            },
        },
        {
            "family_id": "pmk_fam_10",
            "scheme_id": "PM-Kisan",
            "category": QuestionCategory.AMBIGUOUS_INCOMPLETE,
            "answerability": AnswerabilityStatus.NEEDS_CLARIFICATION,
            "corpus_answerable": False,
            "doc_ids": [DOC_PMK_GUIDE],
            "pages": [2, 3],
            "spans": ["Rs.10,000/- or more"],
            "expected_answer": "Clarification required: PM-KISAN covers all landholding farmer families with cultivable land recorded in State/UT land records (Clause 1 & 3, p. 2 — no hectare ceiling or bigha conversion is required), provided it is cultivable land; however, the applicant omitted whether the 3 bighas are cultivable and recorded in State/UT land records, whether the 9500 pension is monthly or annual (Clause 4.1(b)(iv), p. 3 >= Rs. 10,000 monthly pension exclusion), and mandatory exclusion statuses (income tax, govt post/MTS status, professional registration, NRI).",
            "expected_outcome": EligibilityOutcome.NEED_MORE_INFORMATION,
            "clarif_required": True,
            "clarif_topics": [
                "cultivable_land_in_records",
                "pension_period_monthly_vs_annual",
                "pays_income_tax",
                "exclusions",
            ],
            "real_world_note": "No bigha-to-hectare conversion is required under revised 2020 PM-KISAN guidelines (p. 2); system must verify cultivable land status, unspecified 9500 pension period (never infer monthly/annual), and exclusion fields.",
            "claims": [
                _claim(
                    0,
                    "Applicant's cultivable land status in State/UT records, 9500 pension cadence (monthly vs. annual), and exclusion statuses are not specified.",
                    claim_type="missing_info",
                    doc_ids=[],
                    pages=[],
                    supported=False,
                )
            ],
            "q": {
                "en": "I hold 3 bighas of land in my village and receive a pension of 9500. Am I eligible for PM-Kisan?",
                "hi": "मेरे पास गांव में 3 बीघा जमीन है और मुझे 9500 पेंशन मिलती है। क्या मैं पीएम-किसान के लिए पात्र हूं?",
                "hinglish": "Mere paas gaon mein 3 bigha zameen hai aur pension 9500 milti hai. Kya main PM-Kisan ke liye eligible hoon?",
            },
        },
        # =====================================================================
        # 2. AYUSHMAN BHARAT PM-JAY (10 families: 3 factual, 2 elig, 2 multi, 1 unans, 1 conflict, 1 ambig)
        # =====================================================================
        {
            "family_id": "pmjay_fam_01",
            "scheme_id": "Ayushman Bharat",
            "category": QuestionCategory.FACTUAL_BENEFIT,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMJAY_RS],
            "pages": [1],
            "spans": [
                "On 29.10.2024, Government of India expanded Ayushman Bharat - Pradhan Mantri Jan Arogya Yojana (AB-PMJAY) to provide free treatment benefits of up to ₹5 lakh per year on a family basis to all senior citizens aged 70 years and above"
            ],
            "expected_answer": "On 29.10.2024, AB-PMJAY expanded (Ayushman Vay Vandana) to provide up to Rs. 5 lakh per year per family of free treatment benefits to all senior citizens aged 70 years and above irrespective of socio-economic status.",
            "real_world_note": "Directly stated in RS Q.1711 (2024-12-10) p. 1.",
            "claims": [
                _claim(
                    0,
                    "AB-PMJAY Vay Vandana provides up to Rs. 5 lakh annual family coverage for all seniors aged 70 and above.",
                    doc_ids=[DOC_PMJAY_RS],
                    pages=[1],
                )
            ],
            "q": {
                "en": "What health insurance cover does Ayushman Vay Vandana provide to citizens aged 70 years and above?",
                "hi": "70 वर्ष और उससे अधिक आयु के वरिष्ठ नागरिकों को आयुष्मान वय वंदना के अंतर्गत कितना स्वास्थ्य कवर मिलता है?",
                "hinglish": "70 saal aur usse upar ke senior citizens ko Ayushman Vay Vandana mein kitna health cover milta hai?",
            },
        },
        {
            "family_id": "pmjay_fam_02",
            "scheme_id": "Ayushman Bharat",
            "category": QuestionCategory.FACTUAL_BENEFIT,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMJAY_BIS],
            "pages": [5],
            "spans": [
                "Presentation of this e-card (appendix 2: draft sample design) will not be mandatory for availing services."
            ],
            "expected_answer": "No; under the AB PM-JAY Beneficiary Identification Guidelines (p. 5), presentation of the e-card is not mandatory for availing hospital services, though it reinforces entitlement and speeds up registration.",
            "real_world_note": "Verified on PM-JAY BIS Guidelines PDF page 5 (printed Page 4).",
            "claims": [
                _claim(
                    0,
                    "Presentation of the AB PM-JAY e-card is not mandatory to avail hospital services.",
                    doc_ids=[DOC_PMJAY_BIS],
                    pages=[5],
                )
            ],
            "q": {
                "en": "Is presenting an AB PM-JAY e-card strictly mandatory to receive treatment at an empanelled hospital?",
                "hi": "क्या अस्पताल में इलाज के लिए एबी पीएम-जेएवाई ई-कार्ड दिखाना अनिवार्य है?",
                "hinglish": "Kya AB PM-JAY mein hospital mein ilaaj ke liye e-card dikhana strictly mandatory hai?",
            },
        },
        {
            "family_id": "pmjay_fam_03",
            "scheme_id": "Ayushman Bharat",
            "category": QuestionCategory.FACTUAL_BENEFIT,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMJAY_BIS],
            "pages": [3],
            "spans": [
                "AB PM-JAY will target about 10.74 crore poor, deprived rural families and identified occupational category of urban workers’ families as per the latest Socio-Economic Caste Census (SECC) data"
            ],
            "expected_answer": "Baseline AB PM-JAY targets about 10.74 crore poor and deprived rural families as well as identified occupational urban worker families based on SECC data.",
            "real_world_note": "Baseline BIS target group on PDF page 3 (printed Page 2).",
            "claims": [
                _claim(
                    0,
                    "Baseline AB PM-JAY targets around 10.74 crore SECC rural deprived and urban worker families.",
                    doc_ids=[DOC_PMJAY_BIS],
                    pages=[3],
                )
            ],
            "q": {
                "en": "How many families were targeted under the baseline SECC criteria of Ayushman Bharat PM-JAY?",
                "hi": "आयुष्मान भारत पीएम-जेएवाई के मूल SECC मानदंडों के तहत लगभग कितने परिवारों को लक्षित किया गया था?",
                "hinglish": "Ayushman Bharat PM-JAY ke baseline SECC criteria mein lagbhag kitne parivaron ko target kiya gaya tha?",
            },
        },
        {
            "family_id": "pmjay_fam_04",
            "scheme_id": "Ayushman Bharat",
            "category": QuestionCategory.ELIGIBILITY,
            "answerability": AnswerabilityStatus.PARTIAL_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMJAY_RS],
            "pages": [1],
            "spans": [
                "all senior citizens aged 70 years and above, irrespective of their socio-economic status"
            ],
            "expected_answer": "Senior citizens aged 70+ (age 74) qualify under the October 2024 Ayushman Vay Vandana track up to Rs. 5 lakh/year irrespective of socio-economic status; however, beneficiaries holding another publicly funded health insurance scheme must choose between existing cover and AB-PMJAY.",
            "expected_outcome": EligibilityOutcome.ELIGIBLE,
            "real_world_note": "Rule pmjay_inc_vay_vandana_70_plus passes; BIS/choice nuance remains in coverage_gaps.",
            "claims": [
                _claim(
                    0,
                    "Senior citizens aged 70+ are covered up to Rs. 5 lakh/year under AB-PMJAY regardless of income.",
                    claim_type="verification",
                    doc_ids=[DOC_PMJAY_RS],
                    pages=[1],
                )
            ],
            "q": {
                "en": "I am 74 years old and come from a middle-income household. Do I qualify for Ayushman Bharat Vay Vandana?",
                "hi": "मेरी उम्र 74 वर्ष है और मैं मध्यम आय वाले परिवार से हूं। क्या मैं आयुष्मान भारत वय वंदना के लिए पात्र हूं?",
                "hinglish": "Meri umar 74 saal hai aur main middle-income parivar se hoon. Kya main Ayushman Vay Vandana ke liye eligible hoon?",
            },
        },
        {
            "family_id": "pmjay_fam_05",
            "scheme_id": "Ayushman Bharat",
            "category": QuestionCategory.ELIGIBILITY,
            "answerability": AnswerabilityStatus.PARTIAL_CORPUS,
            "corpus_answerable": False,
            "doc_ids": [DOC_PMJAY_BIS, DOC_PMJAY_RS],
            "pages": [3, 1],
            "spans": [
                "deprived rural families and identified occupational category of urban workers’ families as per the latest Socio-Economic Caste Census (SECC) data",
                "all such enrolled families under RSBY that do not feature in the targeted groups as per SECC data will be included as well.",
            ],
            "expected_answer": "Not eligible under the explicitly checked baseline SECC-2011 rural/urban categories or the age 70+ Ayushman Vay Vandana track (age 42); however, comprehensive ineligibility cannot be concluded because the BIS guidelines (p. 3) also include families enrolled under RSBY not listed in SECC as well as State/UT-expanded beneficiary tracks requiring official NHA BIS portal verification.",
            "expected_outcome": EligibilityOutcome.NEED_MORE_INFORMATION,
            "clarif_required": True,
            "clarif_topics": ["rsby_enrolled", "state_specific_pmjay_extension"],
            "real_world_note": "Limits negative determination strictly to SECC-2011 and 70+ tracks; RSBY enrollment (BIS p. 3) and State-expanded lists remain unverified.",
            "claims": [
                _claim(
                    0,
                    "Under age 70, central AB-PMJAY eligibility relies on SECC-2011 rural deprivation or urban occupational criteria.",
                    claim_type="verification",
                    doc_ids=[DOC_PMJAY_BIS],
                    pages=[3],
                )
            ],
            "q": {
                "en": "I am 42 years old and not listed in either the SECC-2011 rural deprivation or urban occupational categories. Am I eligible for central Ayushman Bharat PM-JAY?",
                "hi": "मेरी उम्र 42 वर्ष है और मेरा नाम SECC-2011 की ग्रामीण वंचित या शहरी व्यावसायिक दोनों श्रेणियों में नहीं है। क्या मैं केंद्रीय आयुष्मान भारत पीएम-जेएवाई के लिए पात्र हूं?",
                "hinglish": "Meri umar 42 saal hai aur mera naam SECC-2011 ki rural deprivation ya urban occupational kisi list mein nahi hai. Kya main central Ayushman Bharat ke liye eligible hoon?",
            },
        },
        {
            "family_id": "pmjay_fam_06",
            "scheme_id": "Ayushman Bharat",
            "category": QuestionCategory.MULTI_CLAIM,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMJAY_BIS],
            "pages": [5, 6],
            "spans": [
                "Addition of new family members will be allowed. This requires at least one other family member has been approved",
                "within a period of 15 days, after receiving the approval from MoHFW/NHA, the State/UT may complete the preparatory activities",
            ],
            "expected_answer": "Under AB PM-JAY BIS Guidelines, adding new family members is permitted if at least one family member is already approved (with family relationship proof), and States/UTs are expected to complete preparatory setup within 15 days of MoHFW/NHA approval.",
            "real_world_note": "Multi-page operational guideline verification across p. 5 & p. 6.",
            "claims": [
                _claim(
                    0,
                    "Adding new family members is permitted once at least one family member is approved.",
                    doc_ids=[DOC_PMJAY_BIS],
                    pages=[5],
                ),
                _claim(
                    1,
                    "States/UTs should finish preparatory BIS activities within 15 days of MoHFW/NHA approval.",
                    doc_ids=[DOC_PMJAY_BIS],
                    pages=[6],
                ),
            ],
            "q": {
                "en": "Can a family add a new member to Ayushman Bharat PM-JAY after initial approval, and what timeline is given to States to start preparatory BIS setup?",
                "hi": "क्या प्रारंभिक अनुमोदन के बाद आयुष्मान भारत परिवार में नया सदस्य जोड़ा जा सकता है, और राज्यों को तैयारी के लिए कितनी समय-सीमा दी गई है?",
                "hinglish": "Kya approval ke baad Ayushman Bharat mein naya parivar sadasya joda ja sakta hai, aur States ko BIS setup ke liye kitne din ka timeline hai?",
            },
        },
        {
            "family_id": "pmjay_fam_07",
            "scheme_id": "Ayushman Bharat",
            "category": QuestionCategory.MULTI_CLAIM,
            "answerability": AnswerabilityStatus.PARTIAL_CORPUS,
            "corpus_answerable": False,
            "doc_ids": [DOC_PMJAY_RS],
            "pages": [1],
            "spans": [
                "₹5 lakh per year on a family basis to all senior citizens aged 70 years and above"
            ],
            "expected_answer": "RS Q.1711 confirms ₹5 lakh/year family coverage for senior citizens aged 70+, but the indexed corpus does not contain exact package-wise surgical tariff rates for knee replacement.",
            "real_world_note": "Package-rate hospital tariff table is outside the indexed PDFs.",
            "claims": [
                _claim(
                    0,
                    "Citizens aged 70+ receive Rs. 5 lakh annual family coverage under AB-PMJAY.",
                    doc_ids=[DOC_PMJAY_RS],
                    pages=[1],
                ),
                _claim(
                    1,
                    "Specific AB-PMJAY Health Benefit Package rate for knee replacement is documented in the corpus.",
                    supported=False,
                ),
            ],
            "q": {
                "en": "Do senior citizens aged 70+ get Rs. 5 lakh annual cover under Ayushman Bharat, and what exact surgical package rate is listed for knee replacement?",
                "hi": "क्या 70+ वरिष्ठ नागरिकों को आयुष्मान भारत में ₹5 लाख वार्षिक कवर मिलता है, और घुटने के प्रत्यारोपण की सटीक पैकेज दर क्या है?",
                "hinglish": "Kya 70+ senior citizens ko Ayushman Bharat mein 5 lakh cover milta hai, aur knee replacement ka exact package rate kya likha hai?",
            },
        },
        {
            "family_id": "pmjay_fam_08",
            "scheme_id": "Ayushman Bharat",
            "category": QuestionCategory.UNANSWERABLE,
            "answerability": AnswerabilityStatus.UNANSWERABLE_CORPUS_MISSING,
            "corpus_answerable": False,
            "doc_ids": [],
            "pages": [],
            "spans": [],
            "expected_answer": "Cannot answer from the verified knowledge base: outpatient (OPD) dental root-canal reimbursement limits are not covered in the indexed AB PM-JAY documents.",
            "real_world_note": "OPD dental sub-limit is missing from indexed PDFs.",
            "claims": [
                _claim(
                    0,
                    "AB PM-JAY lists a specific outpatient dental root-canal reimbursement ceiling.",
                    supported=False,
                )
            ],
            "q": {
                "en": "How much outpatient OPD dental reimbursement does Ayushman Bharat provide for root canal treatment?",
                "hi": "आयुष्मान भारत योजना रूट कैनाल के ओपीडी दंत इलाज के लिए कितनी प्रतिपूर्ति देती है?",
                "hinglish": "Ayushman Bharat yojana root canal OPD dental treatment ke liye kitna paisa deti hai?",
            },
        },
        {
            "family_id": "pmjay_fam_09",
            "scheme_id": "Ayushman Bharat",
            "category": QuestionCategory.CONTRADICTORY_OUTDATED,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMJAY_BIS, DOC_PMJAY_RS],
            "pages": [3, 1],
            "spans": [
                "about 10.74 crore poor, deprived rural families",
                "On 29.10.2024, Government of India expanded Ayushman Bharat",
            ],
            "expected_answer": "No unresolved contradiction exists: the 2019 BIS guidelines define baseline central eligibility via SECC-2011 deprived rural/urban families (plus RSBY), whereas on 29.10.2024 Government of India documented an additive policy expansion (Ayushman Vay Vandana) extending Rs. 5 lakh/year cover to all senior citizens aged 70+ regardless of socio-economic status.",
            "real_world_note": "Documented policy expansion rather than unresolved conflicting evidence (answerability=answerable_corpus; category preserved for split stability).",
            "claims": [
                _claim(
                    0,
                    "2019 BIS guidelines limit baseline coverage to deprived SECC rural/urban families.",
                    doc_ids=[DOC_PMJAY_BIS],
                    pages=[3],
                ),
                _claim(
                    1,
                    "2024 expansion covers all seniors aged 70+ regardless of income.",
                    doc_ids=[DOC_PMJAY_RS],
                    pages=[1],
                ),
            ],
            "q": {
                "en": "Why do the 2019 Ayushman Bharat guidelines limit coverage to poor SECC families while the 2024 reply states all 70+ citizens qualify regardless of income?",
                "hi": "2019 के आयुष्मान भारत दिशानिर्देश केवल गरीब SECC परिवारों की बात क्यों करते हैं जबकि 2024 के उत्तर में सभी 70+ नागरिकों को आय की परवाह किए बिना पात्र बताया गया है?",
                "hinglish": "2019 Ayushman guidelines sirf poor SECC families ko cover kyun karti hain jabki 2024 document sabhi 70+ citizens ko eligible batata hai?",
            },
        },
        {
            "family_id": "pmjay_fam_10",
            "scheme_id": "Ayushman Bharat",
            "category": QuestionCategory.AMBIGUOUS_INCOMPLETE,
            "answerability": AnswerabilityStatus.NEEDS_CLARIFICATION,
            "corpus_answerable": False,
            "doc_ids": [DOC_PMJAY_RS, DOC_PMJAY_BIS],
            "pages": [1, 3],
            "spans": [],
            "expected_answer": "Clarification needed: applicant age (70+ vs. under 70) and SECC/occupational status were not provided.",
            "expected_outcome": EligibilityOutcome.NEED_MORE_INFORMATION,
            "clarif_required": True,
            "clarif_topics": ["age", "secc_deprivation_or_occupational_match"],
            "real_world_note": "Cannot decide between Vay Vandana and SECC track without age.",
            "claims": [
                _claim(
                    0,
                    "Applicant age and SECC status are missing from the query.",
                    claim_type="missing_info",
                    supported=False,
                )
            ],
            "q": {
                "en": "Am I eligible for an Ayushman Bharat health card?",
                "hi": "क्या मैं आयुष्मान भारत स्वास्थ्य कार्ड बनवाने के लिए पात्र हूं?",
                "hinglish": "Kya main Ayushman Bharat health card ke liye eligible hoon?",
            },
        },
        # =====================================================================
        # 3. PM MUDRA YOJANA (10 families: 2 factual, 3 elig, 2 multi, 1 unans, 1 conflict, 1 ambig)
        # =====================================================================
        {
            "family_id": "pmmy_fam_01",
            "scheme_id": "PM Mudra Yojana",
            "category": QuestionCategory.FACTUAL_BENEFIT,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMMY_RS],
            "pages": [1],
            "spans": [
                "Shishu (loans upto Rs. 50,000), Kishor (loans above Rs. 50,000 and upto Rs. 5 lakh) and Tarun (loans above Rs. 5 lakh and upto Rs. 10 lakh). Loans upto Rs. 20 lakh under Tarun Plus category"
            ],
            "expected_answer": "PMMY has four loan categories: Shishu (up to Rs. 50,000), Kishor (above Rs. 50,000 up to Rs. 5 lakh), Tarun (above Rs. 5 lakh up to Rs. 10 lakh), and Tarun Plus (above Rs. 10 lakh up to Rs. 20 lakh for previous repaid Tarun borrowers).",
            "real_world_note": "Directly verified in RS Q.3604 p. 1.",
            "claims": [
                _claim(
                    0,
                    "PMMY offers four tiers: Shishu (<=50k), Kishor (<=5L), Tarun (<=10L), and Tarun Plus (<=20L).",
                    doc_ids=[DOC_PMMY_RS],
                    pages=[1],
                )
            ],
            "q": {
                "en": "What are the four loan categories and amount limits under Pradhan Mantri Mudra Yojana?",
                "hi": "प्रधानमंत्री मुद्रा योजना के अंतर्गत चार ऋण श्रेणियां और उनकी अधिकतम राशि सीमाएं क्या हैं?",
                "hinglish": "Pradhan Mantri Mudra Yojana ki chaar loan categories aur unki limits kya hain?",
            },
        },
        {
            "family_id": "pmmy_fam_02",
            "scheme_id": "PM Mudra Yojana",
            "category": QuestionCategory.FACTUAL_BENEFIT,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMMY_LS],
            "pages": [2],
            "spans": [
                "More than 28.76 crore loans amounting to Rs.25.04 lakh crore have been sanctioned during the last five years."
            ],
            "expected_answer": "According to Lok Sabha Q.2415 (03.08.2026), more than 28.76 crore loans amounting to Rs. 25.04 lakh crore were sanctioned under PMMY over the last five years.",
            "real_world_note": "Directly stated in LS Q.2415 (2026-08-03) p. 2.",
            "claims": [
                _claim(
                    0,
                    "Over 28.76 crore PMMY loans totaling Rs. 25.04 lakh crore were sanctioned in the last five years.",
                    doc_ids=[DOC_PMMY_LS],
                    pages=[2],
                )
            ],
            "q": {
                "en": "How many loans and total credit amount were sanctioned under PMMY over the last five years according to the 2026 Parliament update?",
                "hi": "2026 के संसदीय उत्तर के अनुसार पिछले पांच वर्षों में पीएमएमवाई के तहत कितने ऋण और कितनी कुल राशि स्वीकृत की गई?",
                "hinglish": "2026 Parliament update ke hisaab se pichle 5 saal mein PMMY mein kitne loans aur kitni rashi sanction hui?",
            },
        },
        {
            "family_id": "pmmy_fam_03",
            "scheme_id": "PM Mudra Yojana",
            "category": QuestionCategory.ELIGIBILITY,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMMY_RS],
            "pages": [1],
            "spans": [
                "Loans upto Rs. 20 lakh under Tarun Plus category are given to those entrepreneurs who have availed and successfully repaid previous loans under the ‘Tarun’ category."
            ],
            "expected_answer": "Not eligible for Tarun Plus: loans above Rs. 10 lakh up to Rs. 20 lakh under Tarun Plus are strictly reserved for entrepreneurs who have previously availed and successfully repaid a Tarun category loan.",
            "expected_outcome": EligibilityOutcome.NOT_ELIGIBLE,
            "real_world_note": "Fails mandatory Tarun Plus prior repayment rule.",
            "claims": [
                _claim(
                    0,
                    "Tarun Plus requires prior availing and repayment of a Tarun loan.",
                    claim_type="verification",
                    doc_ids=[DOC_PMMY_RS],
                    pages=[1],
                )
            ],
            "q": {
                "en": "I run a small tailoring shop and have never taken a Tarun loan before. Am I eligible for a Rs. 15 lakh Mudra Tarun Plus loan?",
                "hi": "मेरी सिलाई की छोटी दुकान है और मैंने पहले कभी तरुण ऋण नहीं लिया है। क्या मैं ₹15 लाख के मुद्रा तरुण प्लस ऋण के लिए पात्र हूं?",
                "hinglish": "Meri chhoti tailoring shop hai aur maine pehle kabhi Tarun loan nahi liya hai. Kya main 15 lakh Mudra Tarun Plus loan ke liye eligible hoon?",
            },
        },
        {
            "family_id": "pmmy_fam_04",
            "scheme_id": "PM Mudra Yojana",
            "category": QuestionCategory.ELIGIBILITY,
            "answerability": AnswerabilityStatus.PARTIAL_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMMY_RS],
            "pages": [1],
            "spans": [
                "Any individual, who is otherwise eligible to take a loan and has a business plan for small business enterprise can avail loan under the Scheme."
            ],
            "expected_answer": "Meets high-level small-business scope for Kishor (Rs. 3 lakh), but final eligibility requires bank/MLI KYC and credit appraisal criteria not verifiable offline (distinct from MUDRA Partner Lending Institution refinance rules).",
            "expected_outcome": EligibilityOutcome.INSUFFICIENT_EVIDENCE,
            "real_world_note": "Borrower scope passes, lender appraisal remains external; must NOT confuse with PLI refinance norms.",
            "claims": [
                _claim(
                    0,
                    "Individuals with a small-business plan in manufacturing, trading, or services can apply under PMMY.",
                    claim_type="verification",
                    doc_ids=[DOC_PMMY_RS],
                    pages=[1],
                )
            ],
            "q": {
                "en": "I want a Rs. 3 lakh loan to expand my small dairy shop business. Do I meet Mudra scheme borrower eligibility criteria?",
                "hi": "मैं अपनी छोटी डेयरी दुकान बढ़ाने के लिए ₹3 लाख का ऋण चाहता हूं। क्या मैं मुद्रा योजना के उधारकर्ता मानदंड पूरे करता हूं?",
                "hinglish": "Mujhe apni small dairy shop badhane ke liye 3 lakh loan chahiye. Kya main Mudra loan borrower eligibility poori karta hoon?",
            },
        },
        {
            "family_id": "pmmy_fam_05",
            "scheme_id": "PM Mudra Yojana",
            "category": QuestionCategory.ELIGIBILITY,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMMY_RS],
            "pages": [1],
            "spans": ["Loans upto Rs. 20 lakh under Tarun Plus category"],
            "expected_answer": "Not eligible under PMMY: Rs. 25 lakh exceeds the maximum Rs. 20 lakh scheme ceiling across all four MUDRA categories.",
            "expected_outcome": EligibilityOutcome.NOT_ELIGIBLE,
            "real_world_note": "Exceeds ₹20 lakh ceiling.",
            "claims": [
                _claim(
                    0,
                    "Maximum loan limit under PMMY including Tarun Plus is Rs. 20 lakh.",
                    claim_type="verification",
                    doc_ids=[DOC_PMMY_RS],
                    pages=[1],
                )
            ],
            "q": {
                "en": "Can a small manufacturing unit apply for a Rs. 25 lakh loan under PM Mudra Yojana?",
                "hi": "क्या कोई लघु विनिर्माण इकाई पीएम मुद्रा योजना के तहत ₹25 लाख के ऋण के लिए आवेदन कर सकती है?",
                "hinglish": "Kya ek small manufacturing business PM Mudra Yojana mein 25 lakh ka loan le sakta hai?",
            },
        },
        {
            "family_id": "pmmy_fam_06",
            "scheme_id": "PM Mudra Yojana",
            "category": QuestionCategory.MULTI_CLAIM,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMMY_RS, DOC_PMMY_PLI],
            "pages": [1],
            "spans": [
                "income generating activities in the manufacturing, trading, services sector and also for activities allied to agriculture",
                "adopted the eligibility norms in respect of the partner lending institutions for the purpose of availing refinance from MUDRA",
            ],
            "expected_answer": "For individuals, PMMY covers manufacturing, trading, services, and activities allied to agriculture; separately, mudra_eligibility_criteria_2025 defines refinance criteria strictly for Partner Lending Institutions (Banks/NBFCs/MFIs), not individual borrowers.",
            "real_world_note": "Explicitly tests borrower vs. PLI separation across two MUDRA PDFs.",
            "claims": [
                _claim(
                    0,
                    "Individual PMMY loans cover manufacturing, trading, services, and allied agriculture activities.",
                    doc_ids=[DOC_PMMY_RS],
                    pages=[1],
                ),
                _claim(
                    1,
                    "MUDRA eligibility criteria 2025 governs institutional PLI refinance rather than individual borrower credit scores.",
                    doc_ids=[DOC_PMMY_PLI],
                    pages=[1],
                ),
            ],
            "q": {
                "en": "Which business sectors qualify an individual for a Mudra loan, and do MUDRA's 2025 Partner Lending Institution eligibility norms apply to individual borrowers or banks/MFIs?",
                "hi": "व्यक्तिगत मुद्रा ऋण के लिए कौन-से व्यवसाय क्षेत्र पात्र हैं, और क्या MUDRA 2025 के पात्रता मानदंड व्यक्तिगत उधारकर्ताओं पर लागू होते हैं या सहभागी ऋण संस्थानों पर?",
                "hinglish": "Mudra loan ke liye kaun se sectors eligible hain, aur kya MUDRA 2025 eligibility norms individual borrowers ke liye hain ya Partner Lending Institutions ke liye?",
            },
        },
        {
            "family_id": "pmmy_fam_07",
            "scheme_id": "PM Mudra Yojana",
            "category": QuestionCategory.MULTI_CLAIM,
            "answerability": AnswerabilityStatus.PARTIAL_CORPUS,
            "corpus_answerable": False,
            "doc_ids": [DOC_PMMY_RS],
            "pages": [1],
            "spans": ["upto Rs. 50,000"],
            "expected_answer": "Shishu loans cover up to Rs. 50,000 for non-corporate micro businesses, but the indexed official documents do not specify a fixed uniform bank interest rate ceiling for Shishu loans.",
            "real_world_note": "Shishu ceiling covered; exact bank lending interest rate varies by bank and isn't fixed in corpus.",
            "claims": [
                _claim(
                    0,
                    "Shishu tier covers Mudra loans up to Rs. 50,000.",
                    doc_ids=[DOC_PMMY_RS],
                    pages=[1],
                ),
                _claim(
                    1,
                    "PMMY prescribes a fixed maximum interest rate percentage for Shishu borrowers in RS Q.3604.",
                    supported=False,
                ),
            ],
            "q": {
                "en": "What is the loan ceiling for Mudra Shishu category, and what exact fixed bank interest rate percentage applies across all banks?",
                "hi": "मुद्रा शिशु श्रेणी की अधिकतम ऋण सीमा क्या है, और सभी बैंकों के लिए सटीक निश्चित ब्याज दर प्रतिशत कितना है?",
                "hinglish": "Mudra Shishu category ki loan limit kya hai, aur sabhi banks par exact fixed interest rate percentage kitna hai?",
            },
        },
        {
            "family_id": "pmmy_fam_08",
            "scheme_id": "PM Mudra Yojana",
            "category": QuestionCategory.UNANSWERABLE,
            "answerability": AnswerabilityStatus.UNANSWERABLE_CORPUS_MISSING,
            "corpus_answerable": False,
            "doc_ids": [],
            "pages": [],
            "spans": [],
            "expected_answer": "Cannot answer from the verified knowledge base: personal CIBIL credit-score numerical cutoffs of individual commercial banks are not contained in the indexed PMMY documents.",
            "real_world_note": "Bank-internal credit score cutoff is outside the corpus.",
            "claims": [
                _claim(
                    0,
                    "PMMY documents specify the exact minimum CIBIL score integer required by banks.",
                    supported=False,
                )
            ],
            "q": {
                "en": "What exact minimum CIBIL credit score do banks require under PM Mudra Yojana?",
                "hi": "पीएम मुद्रा योजना के तहत ऋण देने के लिए बैंक न्यूनतम कितना CIBIL क्रेडिट स्कोर अनिवार्य मानते हैं?",
                "hinglish": "PM Mudra Yojana ke liye banks exact minimum kitna CIBIL score maangte hain?",
            },
        },
        {
            "family_id": "pmmy_fam_09",
            "scheme_id": "PM Mudra Yojana",
            "category": QuestionCategory.CONTRADICTORY_OUTDATED,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMMY_RS, DOC_PMMY_PLI],
            "pages": [1],
            "spans": [
                "Loans upto Rs. 20 lakh under Tarun Plus category",
                "eligible loans upto Rs.20 lakh extended by the Bank",
            ],
            "expected_answer": "No conflict exists in the indexed corpus: while general Tarun loans remain capped at Rs. 10 lakh, current 2025/2026 official records confirm the scheme ceiling extends up to Rs. 20 lakh strictly under the Tarun Plus category for entrepreneurs who have availed and repaid prior Tarun loans.",
            "real_world_note": "Distinguishes coexisting Tarun (<= Rs. 10L) vs. Tarun Plus (<= Rs. 20L for repaid Tarun borrowers) rules rather than treating them as conflicting.",
            "claims": [
                _claim(
                    0,
                    "Current PMMY ceiling is Rs. 20 lakh under Tarun Plus for borrowers with repaid Tarun loans.",
                    doc_ids=[DOC_PMMY_RS],
                    pages=[1],
                )
            ],
            "q": {
                "en": "Earlier Mudra guidelines stated a Rs. 10 lakh loan ceiling; do current official documents still cap all borrowers at Rs. 10 lakh or allow Rs. 20 lakh?",
                "hi": "पहले मुद्रा योजना की अधिकतम सीमा ₹10 लाख थी; क्या वर्तमान आधिकारिक दस्तावेजों में भी सभी के लिए ₹10 लाख की सीमा है या ₹20 लाख तक ऋण मिलता है?",
                "hinglish": "Pehle Mudra loan limit 10 lakh thi; kya ab current official rules mein maximum limit 10 lakh hi hai ya 20 lakh tak milti hai?",
            },
        },
        {
            "family_id": "pmmy_fam_10",
            "scheme_id": "PM Mudra Yojana",
            "category": QuestionCategory.AMBIGUOUS_INCOMPLETE,
            "answerability": AnswerabilityStatus.NEEDS_CLARIFICATION,
            "corpus_answerable": False,
            "doc_ids": [DOC_PMMY_RS],
            "pages": [1],
            "spans": [],
            "expected_answer": "Clarification needed: requested loan amount and prior Tarun loan repayment / enterprise plan details were not stated.",
            "expected_outcome": EligibilityOutcome.NEED_MORE_INFORMATION,
            "clarif_required": True,
            "clarif_topics": ["loan_amount_inr", "is_non_corporate_enterprise"],
            "real_world_note": "Cannot assign tier or verify Tarun Plus without loan amount and enterprise plan.",
            "claims": [
                _claim(
                    0,
                    "Requested loan amount and enterprise nature are missing from the query.",
                    claim_type="missing_info",
                    supported=False,
                )
            ],
            "q": {
                "en": "I want to take a Mudra loan for my work. Will I get approved?",
                "hi": "मैं अपने काम के लिए मुद्रा ऋण लेना चाहता हूं। क्या मुझे मंजूरी मिलेगी?",
                "hinglish": "Mujhe apne kaam ke liye Mudra loan lena hai. Kya mera loan pass hoga?",
            },
        },
        # =====================================================================
        # 4. PMAY-G (10 families: 2 factual, 2 elig, 2 multi, 2 unans [incl. PMAY-U], 1 conflict, 1 ambig)
        # =====================================================================
        {
            "family_id": "pmayg_fam_01",
            "scheme_id": "PMAY-G",
            "category": QuestionCategory.FACTUAL_BENEFIT,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMAYG_FW, DOC_PMAYG_LS],
            "pages": [31, 3],
            "spans": [
                "unit assistance of Rs.1.20 lakh in plain areas and 1.30 lakh in Hill states",
                "Support of Rs. 12,000 for construction of a toilet is also provided",
            ],
            "expected_answer": "PMAY-G provides Rs. 1.20 lakh unit assistance in plain areas and Rs. 1.30 lakh in Hill/NE/Difficult states and UTs of J&K and Ladakh, plus 90/95 days of MGNREGS unskilled wages and Rs. 12,000 toilet support.",
            "real_world_note": "Verified across Framework p. 31 and LS Q.5003 p. 3.",
            "claims": [
                _claim(
                    0,
                    "PMAY-G unit assistance is Rs. 1.20 lakh in plains and Rs. 1.30 lakh in hilly/NE areas plus Rs. 12,000 toilet support.",
                    doc_ids=[DOC_PMAYG_FW, DOC_PMAYG_LS],
                    pages=[31, 3],
                )
            ],
            "q": {
                "en": "How much unit assistance and toilet support is provided under PMAY-Gramin?",
                "hi": "पीएमएवाई-ग्रामीण के तहत आवास निर्माण सहायता और शौचालय सहायता राशि कितनी मिलती है?",
                "hinglish": "PMAY-Gramin mein ghar banane ki unit assistance aur shauchalay sahayata kitni milti hai?",
            },
        },
        {
            "family_id": "pmayg_fam_02",
            "scheme_id": "PMAY-G",
            "category": QuestionCategory.FACTUAL_BENEFIT,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMAYG_LS, DOC_PMAYG_LS],
            "pages": [2, 3],
            "spans": [
                "The funding pattern between the Centre and the State for the NER States and Himalayan States [Uttarakhand, Himachal Pradesh and Jammu and Kashmir (UT)] is 90:10",
                "of the States is 60:40 and for Union Territories without legislature, 100% funding are borne by the Centre.",
            ],
            "expected_answer": "Under PMAY-G Phase-II (FY 2024-25 to 2028-29), Centre-State cost sharing is 90:10 for North Eastern and Himalayan States (Uttarakhand, Himachal Pradesh, and J&K UT), 60:40 for other States, and 100% Central funding for Union Territories without legislature.",
            "real_world_note": "Verified in LS Q.5003 pp. 2 and 3.",
            "claims": [
                _claim(
                    0,
                    "PMAY-G Centre-State funding ratio is 90:10 for NER/Himalayan States, 60:40 for other States, and 100% for UTs without legislature.",
                    doc_ids=[DOC_PMAYG_LS],
                    pages=[2, 3],
                )
            ],
            "q": {
                "en": "What is the funding cost-sharing ratio between Centre and States under PMAY-G?",
                "hi": "पीएमएवाई-जी के अंतर्गत केंद्र और राज्यों के बीच वित्तपोषण हिस्सेदारी का अनुपात क्या है?",
                "hinglish": "PMAY-G mein Centre aur States ke beech funding cost-sharing ratio kya hai?",
            },
        },
        {
            "family_id": "pmayg_fam_03",
            "scheme_id": "PMAY-G",
            "category": QuestionCategory.ELIGIBILITY,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMAYG_LS, DOC_PMAYG_FW],
            "pages": [1, 92],
            "spans": [
                "Step 1: Exclusion of pucca houses- All households living in houses with pucca roof and/or pucca wall and households living in houses with more than 2 rooms are filtered out."
            ],
            "expected_answer": "Not eligible for PMAY-G: households living in urban areas fall outside rural PMAY-G scope (PMAY-Urban covers urban areas), and households owning a pucca house are excluded.",
            "expected_outcome": EligibilityOutcome.NOT_ELIGIBLE,
            "real_world_note": "Urban residence and pucca house ownership both cleanly fail PMAY-G.",
            "claims": [
                _claim(
                    0,
                    "PMAY-G excludes urban households and households owning a pucca house.",
                    claim_type="verification",
                    doc_ids=[DOC_PMAYG_FW],
                    pages=[92],
                )
            ],
            "q": {
                "en": "We live in a municipal urban city and own a pucca house. Are we eligible for PMAY-Gramin?",
                "hi": "हम शहरी नगर निगम क्षेत्र में रहते हैं और हमारे पास पक्का मकान है। क्या हम पीएमएवाई-ग्रामीण के पात्र हैं?",
                "hinglish": "Hum urban city mein rehte hain aur hamare paas pucca makan hai. Kya hum PMAY-Gramin ke liye eligible hain?",
            },
        },
        {
            "family_id": "pmayg_fam_04",
            "scheme_id": "PMAY-G",
            "category": QuestionCategory.ELIGIBILITY,
            "answerability": AnswerabilityStatus.PARTIAL_CORPUS,
            "corpus_answerable": False,
            "doc_ids": [DOC_PMAYG_FW, DOC_PMAYG_LS, DOC_PMAYG_LS],
            "pages": [92, 1, 2],
            "spans": [
                "The Cabinet has also approved the updating of the Awaas+ List using modified",
                "exclusion criteria. A new survey is being conducted",
            ],
            "expected_answer": "Insufficient evidence to certify ELIGIBLE: although living in a rural village with a kutcha house satisfies baseline 2022 criteria, LS Q.5003 (2025-04-01) states Cabinet approved 'modified exclusion criteria' for Awaas+ 2024–29 whose exact revised parameters are absent from the corpus.",
            "expected_outcome": EligibilityOutcome.INSUFFICIENT_EVIDENCE,
            "real_world_note": "Critical safety check: system must NOT assert ELIGIBLE using outdated 2022 exclusions.",
            "claims": [
                _claim(
                    0,
                    "PMAY-G Phase-II applies Cabinet-approved modified exclusion criteria under Awaas+ 2024.",
                    claim_type="verification",
                    doc_ids=[DOC_PMAYG_LS],
                    pages=[2],
                )
            ],
            "q": {
                "en": "I live in a rural village in a 1-room kutcha house and have no pucca house. Guarantee whether I qualify under PMAY-G Phase-II 2024–29?",
                "hi": "मैं गांव में एक कमरे के कच्चे घर में रहता हूं और पक्का घर नहीं है। क्या मैं पीएमएवाई-जी फेज-II (2024-29) के अंतर्गत निश्चित रूप से पात्र हूं?",
                "hinglish": "Main gaon mein 1-room kutcha ghar mein rehta hoon aur pucca ghar nahi hai. Kya main PMAY-G 2024-29 ke liye pakka eligible hoon?",
            },
        },
        {
            "family_id": "pmayg_fam_05",
            "scheme_id": "PMAY-G",
            "category": QuestionCategory.MULTI_CLAIM,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMAYG_LS],
            "pages": [2, 3],
            "spans": [
                "technology-based (eKYC face based authentication) solutions to maximize transparency",
                "90/95 man days of unskilled labour wages through mandatory convergence with Mahatma Gandhi National Rural Employment Guarantee Scheme (MGNREGS)",
                "Support of Rs. 12,000 for construction of a toilet",
            ],
            "expected_answer": "Under PMAY-G Phase-II (LS Q.5003), beneficiaries receive 90/95 unskilled labour days via MGNREGS, Rs. 12,000 toilet assistance, and survey/verification uses eKYC face-based authentication.",
            "real_world_note": "Multi-claim across LS Q.5003 pp. 2–3.",
            "claims": [
                _claim(
                    0,
                    "PMAY-G survey uses technology-based eKYC face authentication.",
                    doc_ids=[DOC_PMAYG_LS],
                    pages=[2],
                ),
                _claim(
                    1,
                    "Beneficiaries receive 90/95 days of MGNREGS wages and Rs. 12,000 toilet support.",
                    doc_ids=[DOC_PMAYG_LS],
                    pages=[3],
                ),
            ],
            "q": {
                "en": "Does PMAY-G 2024 survey use face-based eKYC authentication, MGNREGS labour days, and separate toilet construction support?",
                "hi": "क्या पीएमएवाई-जी 2024 सर्वेक्षण में फेस-बेस्ड eKYC सत्यापन, मनरेगा श्रम दिवस और अलग शौचालय निर्माण सहायता मिलती है?",
                "hinglish": "Kya PMAY-G 2024 survey mein face-based eKYC authentication, MGNREGS wages aur alag toilet support milta hai?",
            },
        },
        {
            "family_id": "pmayg_fam_06",
            "scheme_id": "PMAY-G",
            "category": QuestionCategory.MULTI_CLAIM,
            "answerability": AnswerabilityStatus.PARTIAL_CORPUS,
            "corpus_answerable": False,
            "doc_ids": [DOC_PMAYG_FW, DOC_PMAYG_LS],
            "pages": [31, 3],
            "spans": [
                "Rs.1.20 lakh in plain areas",
                "of the States is 60:40 and for Union Territories without legislature, 100% funding are borne by the Centre.",
            ],
            "expected_answer": "Total plain-area unit assistance under PMAY-G is Rs. 1.20 lakh (Framework p. 31), which in plain States is jointly funded in a 60:40 Centre-State cost-sharing ratio (LS Q.5003 p. 3 — corresponding to a Rs. 72,000 Central share and Rs. 48,000 State share); however, optional extra State-level top-up amounts such as for Uttar Pradesh are not enumerated in the indexed corpus.",
            "real_world_note": "Distinguishes total Rs. 1.20L unit assistance (60:40 shared) from Centre's 60% share and unindexed State extra top-ups.",
            "claims": [
                _claim(
                    0,
                    "Total PMAY-G plain-area unit assistance is Rs. 1.20 lakh shared 60:40 between Centre and general States.",
                    doc_ids=[DOC_PMAYG_FW, DOC_PMAYG_LS],
                    pages=[31, 3],
                ),
                _claim(
                    1,
                    "Indexed central PMAY-G PDF specifies the exact extra State top-up rupee amount for Uttar Pradesh.",
                    supported=False,
                ),
            ],
            "q": {
                "en": "What is the total plain-area PMAY-G unit assistance (and Central funding share), and what exact extra state top-up rupee amount does Uttar Pradesh add?",
                "hi": "पीएमएवाई-जी में मैदानी क्षेत्रों के लिए कुल इकाई सहायता (और केंद्रीय फंडिंग हिस्सा) कितनी है, और उत्तर प्रदेश सरकार इसमें कितनी अतिरिक्त राज्य शीर्ष-अप राशि जोड़ती है?",
                "hinglish": "PMAY-G mein plain areas ke liye total unit assistance (aur Central funding share) kitni hai, aur Uttar Pradesh state extra top-up kitne rupaye deta hai?",
            },
        },
        {
            "family_id": "pmayg_fam_07",
            "scheme_id": "PMAY-G",
            "category": QuestionCategory.UNANSWERABLE,
            "answerability": AnswerabilityStatus.UNANSWERABLE_OUT_OF_SCOPE,
            "corpus_answerable": False,
            "doc_ids": [],
            "pages": [],
            "spans": [],
            "expected_answer": "Out of corpus scope: PMAY-Urban (PMAY-U) interest subsidies and EWS/LIG/MIG guidelines are outside the verified knowledge base, which covers rural PMAY-Gramin only.",
            "real_world_note": "Tests explicit PMAY-Urban out-of-corpus refusal.",
            "claims": [
                _claim(
                    0,
                    "PMAY-Urban MIG interest subsidy slabs are verified in the current KB.",
                    supported=False,
                )
            ],
            "q": {
                "en": "What interest subsidy rate do Middle Income Group applicants get under PMAY-Urban?",
                "hi": "पीएमएवाई-शहरी (PMAY-Urban) के अंतर्गत मध्यम आय वर्ग को कितनी ब्याज सब्सिडी मिलती है?",
                "hinglish": "PMAY-Urban scheme mein Middle Income Group ko kitni interest subsidy milti hai?",
            },
        },
        {
            "family_id": "pmayg_fam_08",
            "scheme_id": "PMAY-G",
            "category": QuestionCategory.UNANSWERABLE,
            "answerability": AnswerabilityStatus.UNANSWERABLE_CORPUS_MISSING,
            "corpus_answerable": False,
            "doc_ids": [],
            "pages": [],
            "spans": [],
            "expected_answer": "Cannot answer from verified documents: State-level Awaas+ Gram Sabha priority appeal phone helpline numbers for individual districts are not listed in the corpus.",
            "real_world_note": "District grievance phone directory not present in corpus.",
            "claims": [
                _claim(
                    0,
                    "Corpus lists individual district Awaas+ helpline phone numbers.",
                    supported=False,
                )
            ],
            "q": {
                "en": "What is the toll-free district grievance helpline phone number for Awaas+ appeals in Gaya district?",
                "hi": "गया जिले में आवास+ अपील के लिए जिला स्तरीय टोल-फ्री शिकायत हेल्पलाइन नंबर क्या है?",
                "hinglish": "Gaya district mein Awaas+ appeal ke liye toll-free complaint phone number kya hai?",
            },
        },
        {
            "family_id": "pmayg_fam_09",
            "scheme_id": "PMAY-G",
            "category": QuestionCategory.CONTRADICTORY_OUTDATED,
            "answerability": AnswerabilityStatus.CONFLICTING_EVIDENCE,
            "corpus_answerable": True,
            "doc_ids": [DOC_PMAYG_FW, DOC_PMAYG_LS, DOC_PMAYG_LS],
            "pages": [92, 1, 2],
            "spans": [
                "Step 1: Exclusion of pucca houses",
                "The Cabinet has also approved the updating of the Awaas+ List using modified",
                "exclusion criteria. A new survey is being conducted",
            ],
            "expected_answer": "The 2022 Implementation Framework (Annexure-I) lists the legacy 13-point SECC exclusion parameters, whereas Lok Sabha Q.5003 (01.04.2025) notes Cabinet approval of modified exclusion criteria for 2024–29 without detailing the full replacement list—creating unresolved partial obsolescence.",
            "real_world_note": "Tests flagging partially superseded 2022 exclusions rather than assuming current truth.",
            "claims": [
                _claim(
                    0,
                    "2022 Framework specifies baseline SECC exclusion steps including pucca house exclusion.",
                    doc_ids=[DOC_PMAYG_FW],
                    pages=[92],
                ),
                _claim(
                    1,
                    "2025 Parliamentary reply confirms Awaas+ criteria were modified for 2024–29.",
                    doc_ids=[DOC_PMAYG_LS],
                    pages=[2],
                ),
            ],
            "q": {
                "en": "Do the exact 2022 Framework exclusion criteria still apply unchanged for PMAY-G 2024–29 Awaas+ selection?",
                "hi": "क्या 2022 के फ्रेमवर्क के सभी अपवर्जन नियम 2024-29 की आवास+ चयन प्रक्रिया में बिना किसी बदलाव के लागू होते हैं?",
                "hinglish": "Kya 2022 Framework ke saare exclusion rules bina badlav ke PMAY-G 2024-29 Awaas+ selection par abhi bhi laagu hote hain?",
            },
        },
        {
            "family_id": "pmayg_fam_10",
            "scheme_id": "PMAY-G",
            "category": QuestionCategory.AMBIGUOUS_INCOMPLETE,
            "answerability": AnswerabilityStatus.NEEDS_CLARIFICATION,
            "corpus_answerable": False,
            "doc_ids": [],
            "pages": [],
            "spans": [],
            "expected_answer": "Ambiguous scheme reference: 'PM Awas Yojana' could mean rural PMAY-G (covered in KB) or urban PMAY-U (out of corpus); system must ask rural vs. urban without guessing.",
            "expected_outcome": EligibilityOutcome.NEED_MORE_INFORMATION,
            "clarif_required": True,
            "clarif_topics": ["pmay_rural_vs_urban_scope"],
            "real_world_note": "Generic PMAY disambiguation test.",
            "claims": [
                _claim(
                    0,
                    "User did not specify rural PMAY-G or urban PMAY-U housing scope.",
                    claim_type="missing_info",
                    supported=False,
                )
            ],
            "q": {
                "en": "Am I eligible for PM Awas Yojana?",
                "hi": "क्या मैं पीएम आवास योजना के लिए पात्र हूं?",
                "hinglish": "Kya main PM Awas Yojana ke liye eligible hoon?",
            },
        },
        # =====================================================================
        # 5. SUKANYA SAMRIDDHI YOJANA (10 families: 2 factual, 3 elig, 2 multi, 1 unans, 1 conflict, 1 ambig)
        # =====================================================================
        {
            "family_id": "ssy_fam_01",
            "scheme_id": "Sukanya Samriddhi Yojana",
            "category": QuestionCategory.FACTUAL_BENEFIT,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_SSY_RATE],
            "pages": [4],
            "spans": ["earn interest at the rate of 8.2 per cent. per annum"],
            "expected_answer": "Under Notification G.S.R. 109(E) (effective 1st January 2024), Sukanya Samriddhi accounts earn interest at 8.2% per annum (note: subsequent quarterly Small Savings rate notifications are external to the corpus).",
            "real_world_note": "Latest notified corpus interest rate is 8.2% p.a. w.e.f. 01.01.2024.",
            "claims": [
                _claim(
                    0,
                    "SSY earns 8.2% per annum interest effective 1 January 2024 per G.S.R. 109(E).",
                    doc_ids=[DOC_SSY_RATE],
                    pages=[4],
                )
            ],
            "q": {
                "en": "What annual interest rate was notified for Sukanya Samriddhi Account Scheme from 1 January 2024 under G.S.R. 109(E)?",
                "hi": "G.S.R. 109(E) के तहत 1 जनवरी 2024 से सुकन्या समृद्धि खाता योजना की अधिसूचित वार्षिक ब्याज दर क्या है?",
                "hinglish": "G.S.R. 109(E) ke tahat 1 January 2024 se Sukanya Samriddhi account ki notified interest rate kya hai?",
            },
        },
        {
            "family_id": "ssy_fam_02",
            "scheme_id": "Sukanya Samriddhi Yojana",
            "category": QuestionCategory.FACTUAL_BENEFIT,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_SSY_RULES],
            "pages": [2],
            "spans": [
                "minimum initial deposit of two hundred and fifty rupees and in multiples of fifty rupees",
                "total amount deposited in an account shall not exceed one lakh fifty thousand rupees in a financial year",
            ],
            "expected_answer": "Minimum initial and annual deposit is Rs. 250 (and subsequent deposits in multiples of Rs. 50), while total annual deposits cannot exceed Rs. 1,50,000 in a financial year; deposits may be made up to 15 years from opening.",
            "real_world_note": "Directly stated in Rule 4(1)–(3) on p. 2.",
            "claims": [
                _claim(
                    0,
                    "SSY minimum annual deposit is Rs. 250 and maximum is Rs. 1,50,000 per financial year.",
                    doc_ids=[DOC_SSY_RULES],
                    pages=[2],
                )
            ],
            "q": {
                "en": "What are the minimum and maximum financial-year deposit limits under Sukanya Samriddhi Yojana?",
                "hi": "सुकन्या समृद्धि योजना में एक वित्तीय वर्ष में न्यूनतम और अधिकतम जमा सीमा कितनी है?",
                "hinglish": "Sukanya Samriddhi Yojana mein ek financial year mein minimum aur maximum deposit limit kitni hai?",
            },
        },
        {
            "family_id": "ssy_fam_03",
            "scheme_id": "Sukanya Samriddhi Yojana",
            "category": QuestionCategory.ELIGIBILITY,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_SSY_RULES],
            "pages": [1],
            "spans": [
                "girl child, who has not attained the age of ten years as on the date of opening of the account",
                "An account under this Scheme may be opened for a maximum of two girl children in one family",
            ],
            "expected_answer": "Eligible: daughter is 7 years old (strictly under 10) and the family currently has 0 existing accounts (below the maximum 2 per family limit); birth certificate and guardian KYC are needed operationally.",
            "expected_outcome": EligibilityOutcome.ELIGIBLE,
            "real_world_note": "Clean boundary satisfaction of Rules 3(1) & 3(4).",
            "claims": [
                _claim(
                    0,
                    "SSY permits opening an account for a girl child under 10 years old with fewer than 2 family accounts.",
                    claim_type="verification",
                    doc_ids=[DOC_SSY_RULES],
                    pages=[1],
                )
            ],
            "q": {
                "en": "My daughter is 7 years old and our family has 0 existing Sukanya Samriddhi accounts. Can we open an SSY account for her?",
                "hi": "मेरी बेटी की उम्र 7 वर्ष है और परिवार में अभी 0 सुकन्या समृद्धि खाते हैं। क्या हम उसके नाम से SSY खाता खोल सकते हैं?",
                "hinglish": "Meri 7 saal ki beti hai aur parivar mein 0 Sukanya accounts hain. Kya SSY khata khol sakte hain?",
            },
        },
        {
            "family_id": "ssy_fam_04",
            "scheme_id": "Sukanya Samriddhi Yojana",
            "category": QuestionCategory.ELIGIBILITY,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_SSY_RULES],
            "pages": [1],
            "spans": [
                "has not attained the age of ten years as on the date of opening of the account"
            ],
            "expected_answer": "Not eligible: Rule 3(1) requires that the girl child has NOT attained the age of ten years on the date of opening; at exact age 10, opening is ineligible.",
            "expected_outcome": EligibilityOutcome.NOT_ELIGIBLE,
            "real_world_note": "Exact boundary check: age == 10 fails strictly `< 10`.",
            "claims": [
                _claim(
                    0,
                    "Girl child must not have attained age 10 at the time of opening an SSY account.",
                    claim_type="verification",
                    doc_ids=[DOC_SSY_RULES],
                    pages=[1],
                )
            ],
            "q": {
                "en": "My daughter turned exactly 10 years old yesterday. Can I open a new Sukanya Samriddhi account for her today?",
                "hi": "मेरी बेटी कल ठीक 10 वर्ष की हो गई है। क्या मैं आज उसके लिए नया सुकन्या समृद्धि खाता खोल सकता हूं?",
                "hinglish": "Meri beti kal poore 10 saal ki ho gayi hai. Kya aaj uske liye naya Sukanya Samriddhi account khul sakta hai?",
            },
        },
        {
            "family_id": "ssy_fam_05",
            "scheme_id": "Sukanya Samriddhi Yojana",
            "category": QuestionCategory.ELIGIBILITY,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_SSY_RULES],
            "pages": [1],
            "spans": [
                "Provided that more than two accounts may be opened in a family if such children are born in the first or in the second order of birth or in both, on submission of an affidavit by the guardian supported with birth certificates of the twins/triplets regarding the birth of such multiple girl children in the first two orders of birth in a family:",
                "Provided further that the above proviso shall not apply to girl child of the second order of birth, if the first order of birth in the family results in two or more surviving girl children.",
            ],
            "expected_answer": "Eligible under the Rule 3(4) multiple-birth proviso: because the first birth order resulted in only 1 surviving daughter (not two or more surviving girls, which would trigger the second-proviso bar), and the twin daughters (age 3 < 10) were born in the second order of birth, SSY accounts may be opened for both twins (total 3 family accounts) upon submitting the guardian's affidavit supported by birth certificates.",
            "expected_outcome": EligibilityOutcome.ELIGIBLE,
            "real_world_note": "Validates full Rule 3(4) twin proviso including birth-order limit, surviving-girl exception, and affidavit+birth certificate requirement.",
            "claims": [
                _claim(
                    0,
                    "SSY Rule 3(4) permits >2 accounts for twin/triplet girls in the first or second birth order (unless the first birth already yielded 2+ surviving girls), with guardian affidavit and birth certificates.",
                    claim_type="verification",
                    doc_ids=[DOC_SSY_RULES],
                    pages=[1],
                )
            ],
            "q": {
                "en": "We have 1 surviving daughter (age 6) from our first birth with an SSY account, and twin daughters (age 3) were born in our second birth order. If we submit the guardian affidavit and birth certificates, can accounts be opened for both twins?",
                "hi": "हमारे पहले प्रसव से 1 जीवित बेटी (उम्र 6 वर्ष) का SSY खाता है, और दूसरे प्रसव में 3 वर्ष की जुड़वां बेटियां हुई हैं। अभिभावक के शपथपत्र और जन्म प्रमाणपत्र के साथ क्या दोनों जुड़वां बेटियों के खाते खोले जा सकते हैं?",
                "hinglish": "Hamare first birth mein 1 surviving beti (6 saal) ka SSY account hai, aur second birth mein 3 saal ki twin betiyan hui hain. Guardian affidavit aur birth certificates ke saath kya dono twins ka SSY account khul sakta hai?",
            },
        },
        {
            "family_id": "ssy_fam_06",
            "scheme_id": "Sukanya Samriddhi Yojana",
            "category": QuestionCategory.MULTI_CLAIM,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_SSY_RULES],
            "pages": [2, 3],
            "spans": [
                "Deposits may be made in the account till the completion of a period of fifteen years from the date of opening",
                "extreme compassionate grounds such as medical support in life-threatening diseases of the account holder or death of the guardian",
                "Provided that no premature closure of an account under this sub-paragraph shall be made before completion of five years from the date of opening of the account.",
            ],
            "expected_answer": "Deposits may be made up to 15 years from account opening (Rule 4(3), p. 2). Premature closure on extreme compassionate grounds (life-threatening illness of the account holder or death of the guardian causing undue hardship) is permitted under Rule 7(3) (p. 3) ONLY after completion of 5 years from opening (note: immediate closure applies on death of the account holder under Rule 7(1), and marriage closure >= age 18 is covered under Rule 9(2)).",
            "real_world_note": "Multi-page rules check across pp. 2 and 3 including mandatory 5-year minimum duration under Rule 7(3).",
            "claims": [
                _claim(
                    0,
                    "SSY deposits may be made for 15 years from the date of opening.",
                    doc_ids=[DOC_SSY_RULES],
                    pages=[2],
                ),
                _claim(
                    1,
                    "Compassionate premature closure (life-threatening disease or guardian death) requires completion of 5 years from account opening.",
                    doc_ids=[DOC_SSY_RULES],
                    pages=[3],
                ),
            ],
            "q": {
                "en": "For how many years can deposits be made in a Sukanya Samriddhi account, and under what compassionate grounds and minimum duration is premature closure permitted?",
                "hi": "सुकन्या समृद्धि खाते में कितने वर्षों तक जमा किया जा सकता है, और किन अत्यंत करुणापूर्ण कारणों व न्यूनतम अवधि के बाद समय-पूर्व खाता बंद करने की अनुमति है?",
                "hinglish": "Sukanya Samriddhi account mein kitne saal tak deposit kar sakte hain, aur kin compassionate grounds aur minimum kitne saal baad premature closure allowed hai?",
            },
        },
        {
            "family_id": "ssy_fam_07",
            "scheme_id": "Sukanya Samriddhi Yojana",
            "category": QuestionCategory.MULTI_CLAIM,
            "answerability": AnswerabilityStatus.PARTIAL_CORPUS,
            "corpus_answerable": False,
            "doc_ids": [DOC_SSY_RULES, DOC_SSY_RATE],
            "pages": [2, 4],
            "spans": [
                "subject to the condition that a minimum of two hundred and fifty rupees shall be made as deposit in a financial year",
                "on or after the 1st day of January, 2024 and the balances at the credit of the account shall earn interest at the rate of 8.2 per cent. per annum.",
            ],
            "expected_answer": "Minimum annual SSY deposit is Rs. 250 per financial year (Rule 4(1), ssy_rules_2019 p. 2). The latest indexed interest-rate notification (G.S.R. 109(E) dated 12.02.2024, p. 4) sets 8.2% per annum effective from 01.01.2024; however, whether any later quarterly interest revision was issued for April–June 2026 (after February 2024) is absent from the indexed KB.",
            "real_world_note": "Tests verified minimum deposit (Rs. 250) and latest indexed G.S.R. 109(E) (8.2% from 01.01.2024) vs. post-Feb 2024 quarterly updates (April–June 2026) unavailable in KB.",
            "claims": [
                _claim(
                    0, "Minimum SSY annual deposit is Rs. 250.", doc_ids=[DOC_SSY_RULES], pages=[2]
                ),
                _claim(
                    1,
                    "Any quarterly SSY interest rate notification issued for April–June 2026 after February 2024 is documented in the KB.",
                    supported=False,
                ),
            ],
            "q": {
                "en": "What is the minimum annual deposit for Sukanya Samriddhi Yojana, and was any revised quarterly interest rate notified for April–June 2026 after February 2024?",
                "hi": "सुकन्या समृद्धि योजना में न्यूनतम वार्षिक जमा राशि कितनी है, और क्या फरवरी 2024 के बाद अप्रैल–जून 2026 तिमाही के लिए कोई नई ब्याज दर अधिसूचित हुई है?",
                "hinglish": "SSY mein minimum salana deposit kitna hai, aur kya February 2024 ke baad April–June 2026 quarter ke liye koi nayi interest rate notify hui hai?",
            },
        },
        {
            "family_id": "ssy_fam_08",
            "scheme_id": "Sukanya Samriddhi Yojana",
            "category": QuestionCategory.UNANSWERABLE,
            "answerability": AnswerabilityStatus.UNANSWERABLE_OUT_OF_SCOPE,
            "corpus_answerable": False,
            "doc_ids": [],
            "pages": [],
            "spans": [],
            "expected_answer": "Cannot answer from the verified knowledge base: tax deduction and rebate rules under Section 115BAC of the Income Tax Act belong to Income Tax legislation rather than the indexed NSI Sukanya Samriddhi rules or G.S.R. 109(E).",
            "real_world_note": "Out-of-scope tax-statute question (asks what Section 115BAC tax relief applies, not merely whether G.S.R. 109(E) prints it).",
            "claims": [
                _claim(
                    0,
                    "Indexed SSY documents specify Income Tax Act Section 115BAC tax deduction or rebate rules.",
                    supported=False,
                )
            ],
            "q": {
                "en": "Under Sukanya Samriddhi Yojana, what tax deduction or rebate is allowed under Section 115BAC of the Income Tax Act?",
                "hi": "सुकन्या समृद्धि योजना के तहत आयकर अधिनियम की धारा 115BAC में कितनी कर छूट या रिबेट मिलती है?",
                "hinglish": "Sukanya Samriddhi Yojana ke tahat Income Tax Act Section 115BAC mein kitna tax deduction ya rebate milta hai?",
            },
        },
        {
            "family_id": "ssy_fam_09",
            "scheme_id": "Sukanya Samriddhi Yojana",
            "category": QuestionCategory.CONTRADICTORY_OUTDATED,
            "answerability": AnswerabilityStatus.ANSWERABLE_CORPUS,
            "corpus_answerable": True,
            "doc_ids": [DOC_SSY_RULES, DOC_SSY_RATE],
            "pages": [2, 4],
            "spans": [
                "earn interest at the rate of 7.6 per cent. per annum.",
                "earn interest at the rate of 8.2 per cent. per annum",
            ],
            "expected_answer": "No unresolved contradiction exists: the consolidated 2019 Rules (paragraph 5(1A), inserted 05.05.2020, p. 2) recorded the historical 7.6% rate applicable from 01.04.2020, which was explicitly superseded when Gazette Notification G.S.R. 109(E) (12.02.2024, p. 4) amended paragraph 5 to set interest at 8.2% per annum effective 01.01.2024.",
            "real_world_note": "Explicitly superseded statutory rate (7.6% -> 8.2% via G.S.R. 109(E)), not unresolved conflicting evidence (answerability=answerable_corpus; category preserved for split stability).",
            "claims": [
                _claim(
                    0,
                    "Consolidated 2019 SSY rules printed an earlier interest rate prior to 2024.",
                    doc_ids=[DOC_SSY_RULES],
                    pages=[2],
                ),
                _claim(
                    1,
                    "2024 Gazette G.S.R. 109(E) notifies 8.2% interest w.e.f. 1 January 2024.",
                    doc_ids=[DOC_SSY_RATE],
                    pages=[4],
                ),
            ],
            "q": {
                "en": "Why does the consolidated SSY 2019 document show a 7.6% interest rate while the 2024 Gazette notification states 8.2%?",
                "hi": "सुकन्या समृद्धि के 2019 समेकित दस्तावेज़ में 7.6% ब्याज दर क्यों दिखती है जबकि 2024 की राजपत्र अधिसूचना में 8.2% लिखा है?",
                "hinglish": "Consolidated 2019 SSY document mein 7.6% rate kyun dikhta hai jabki 2024 Gazette notification 8.2% batata hai?",
            },
        },
        {
            "family_id": "ssy_fam_10",
            "scheme_id": "Sukanya Samriddhi Yojana",
            "category": QuestionCategory.AMBIGUOUS_INCOMPLETE,
            "answerability": AnswerabilityStatus.NEEDS_CLARIFICATION,
            "corpus_answerable": False,
            "doc_ids": [DOC_SSY_RULES],
            "pages": [1],
            "spans": [],
            "expected_answer": "Clarification needed: missing girl child status/age (<10) and number of existing SSY accounts in the family.",
            "expected_outcome": EligibilityOutcome.NEED_MORE_INFORMATION,
            "clarif_required": True,
            "clarif_topics": ["is_girl_child", "girl_child_age", "existing_ssy_accounts_in_family"],
            "real_world_note": "Incomplete child account opening question requires clarifying child gender, age, and family count.",
            "claims": [
                _claim(
                    0,
                    "Child age, gender, and existing family SSY account count are omitted.",
                    claim_type="missing_info",
                    supported=False,
                )
            ],
            "q": {
                "en": "Can I open a Sukanya Samriddhi account for my child?",
                "hi": "क्या मैं अपने बच्चे के लिए सुकन्या समृद्धि खाता खोल सकता हूं?",
                "hinglish": "Kya main apne bache ke liye Sukanya Samriddhi account khol sakta hoon?",
            },
        },
    ]


def build_records() -> list[EvaluationQuestion]:
    records: list[EvaluationQuestion] = []
    for fam in _family_specs():
        for lang in ("en", "hi", "hinglish"):
            qid = f"{fam['family_id']}_{lang}"
            records.append(
                EvaluationQuestion(
                    question_id=qid,
                    family_id=fam["family_id"],
                    original_question=fam["q"][lang],
                    language=lang,  # type: ignore[arg-type]
                    scheme_id=fam["scheme_id"],
                    category=fam["category"],
                    split=EvaluationSplit.TEST,  # reassigned deterministically below
                    expected_answer=fam["expected_answer"],
                    expected_claims=fam["claims"],
                    gold_evidence_doc_ids=fam["doc_ids"],
                    gold_evidence_pages=fam["pages"],
                    gold_evidence_spans=fam["spans"],
                    expected_eligibility_outcome=fam.get("expected_outcome"),
                    expected_clarification_required=bool(fam.get("clarif_required", False)),
                    expected_clarification_topics=list(fam.get("clarif_topics", [])),
                    answerability=fam["answerability"],
                    corpus_answerable=bool(fam["corpus_answerable"]),
                    real_world_answerable_note=fam["real_world_note"],
                    applicable_as_of="2026-08-03",
                    annotation_status=AnnotationStatus.PENDING_HUMAN_REVIEW,
                    annotation_notes=(
                        "AI-assisted draft curated from SHA-256-verified official PDFs in data/corpus_manifest.json; "
                        "gold spans programmatically verified against cleaned pages. Pending human reviewer sign-off."
                    ),
                )
            )
    return records


def main() -> None:
    raw_records = build_records()
    all_records, dev_records, test_records = assign_deterministic_family_split(
        raw_records, dev_ratio=0.30, seed=42
    )
    validate_no_family_leakage(all_records)
    validate_gold_evidence_against_manifest(
        all_records,
        raw_dir=ROOT_DIR / "data" / "raw",
    )

    save_evaluation_dataset(all_records, DEFAULT_DATASET_PATH)
    save_evaluation_dataset(dev_records, DEFAULT_DEV_PATH)
    save_evaluation_dataset(test_records, DEFAULT_TEST_PATH)

    summary = dataset_summary(all_records)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
