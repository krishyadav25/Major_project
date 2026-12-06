# Evaluation Dataset Human Review Dossier (Milestone 9B)

> **Human Review Status:** ALL **150** questions (**50** concept families; `45` DEV / `105` TEST) remain **PENDING HUMAN REVIEW** (`annotation_status = "pending_human_review"`). Automated checks verified PDF provenance, zero cross-split family leakage, and internal schema consistency, **not** human approval.

## Summary of Audit Findings

- **Total Concept Families Audited:** 50 (`15` DEV, `35` TEST; 3 parallel languages each = `150` items)
- **Questionable / Flagged Annotations:** **13** families (`2` High, `4` Medium, `4` Low-Medium, `3` Low)
- **Cross-Split Leakage Check:** `0` overlapping `family_id` values between `eval_dev.jsonl` and `eval_test.jsonl`
- **Corpus Provenance Check:** `0` fabricated `doc_id`s, `0` out-of-range page numbers, `0` missing gold verbatim spans
- **Remaining Families (37):** Consistent across EN/HI/Hinglish wording, official doc/page spans, numerical units, and outcome/abstention expectations (still awaiting human sign-off).

### Questionable / Flagged Families Index

| Severity | Family ID | Split | Category | Core Annotation Concern |
| --- | --- | --- | --- | --- |
| `HIGH` | `ssy_fam_08` | `dev` | `unanswerable` | Question vs. Answer/Claim Legal Section Mismatch |
| `HIGH` | `ssy_fam_07` | `dev` | `multi_claim` | Question vs. Answer Unanswerable Sub-Claim Drift |
| `MEDIUM` | `pmk_fam_09` | `test` | `contradictory_outdated` | Category vs. Answerability Conflict Label |
| `MEDIUM` | `pmmy_fam_09` | `test` | `contradictory_outdated` | Coexisting Tier Caps Labeled Contradictory/Outdated |
| `MEDIUM` | `pmk_fam_05` | `test` | `eligibility` | Script Cadence Divergence & Missing Eligibility Outcome |
| `MEDIUM` | `pmjay_fam_05` | `test` | `eligibility` | Rural SECC vs. Urban Occupational Ambiguity |
| `LOW-MEDIUM` | `pmayg_fam_02` | `test` | `factual_benefit` | Incomplete Page Provenance & Omitted 90:10 Ratio |
| `LOW-MEDIUM` | `pmk_fam_06` | `dev` | `multi_claim` | Top-Level Multi-Doc/Page Alignment Note |
| `LOW-MEDIUM` | `pmayg_fam_04` | `dev` | `eligibility` | Top-Level Doc/Page Length Mismatch (2 docs, 3 pages) |
| `LOW-MEDIUM` | `pmayg_fam_09` | `dev` | `contradictory_outdated` | Top-Level Doc/Page Length Mismatch (2 docs, 3 pages) |
| `LOW` | `pmk_fam_08` | `dev` | `unanswerable` | Minor Lexical Drift in Expected Answer |
| `LOW` | `pmmy_fam_02` | `dev` | `factual_benefit` | Extra Unasked Detail in Expected Answer |
| `LOW` | `pmk_fam_10` | `test` | `ambiguous_incomplete` | Clarification Source Doc Consistency |

### Human Reviewer Checklist (Per Concept Family)

1. `[ ]` English, Hindi (Devanagari), and Hinglish variants preserve equivalent statutory meaning and units.
2. `[ ]` Expected answer and atomic claims follow directly from the cited official document pages/spans.
3. `[ ]` Abstention (`UNANSWERABLE` / `partial_corpus`) or `EligibilityOutcome` is justified without assuming external rules.
4. `[ ]` Change JSONL `annotation_status` from `"pending_human_review"` to `"human_approved"` only after resolving any flags.

---

## Complete 50-Family Review Cards

### 01. `pmk_fam_01` — PM-Kisan (`DEV` | `factual_benefit`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What is the annual financial benefit released under PM-Kisan?
- **HI:** पीएम-किसान योजना के तहत प्रति वर्ष कितनी वित्तीय सहायता राशि दी जाती है?
- **Hinglish:** PM-Kisan yojana ke tahat har saal kitni financial sahayata milti hai?
- **Expected Answer:** Under PM-KISAN, eligible landholder farmer families receive Rs. 6,000 per year directly into their bank accounts via Direct Benefit Transfer.
- **Official Source Document(s):** `pmkisan_operational_guidelines_2020.pdf` (`pm_kisan_pmkisan_operational_guidelines_2020_ae82cac8`, *Pradhan Mantri Kisan Samman Nidhi Scheme (PM-KISAN) Operational Guidelines (Revised as on 29.03.2020)*) | **Page(s):** `[2]`
- **Exact Supporting Evidence Spans:** "Rs.6000/- per year is released by the Central Government online directly"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): PM-KISAN releases Rs. 6,000 per year via Direct Benefit Transfer. *(src: `pmkisan_operational_guidelines_2020.pdf`, pp. `[2]`)*
- **Audit / Scope Note:** Fully answerable in operational guidelines p. 2.

### 02. `pmk_fam_02` — PM-Kisan (`TEST` | `factual_benefit`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** How does PM-Kisan define a landholder farmer's family?
- **HI:** पीएम-किसान दिशानिर्देशों में भूमिधारक किसान परिवार की क्या परिभाषा है?
- **Hinglish:** PM-Kisan mein landholder farmer family ki definition kya hai?
- **Expected Answer:** For PM-KISAN, a landholder farmer family is defined as husband, wife, and minor children who own cultivable land as per State/UT land records.
- **Official Source Document(s):** `pmkisan_operational_guidelines_2020.pdf` (`pm_kisan_pmkisan_operational_guidelines_2020_ae82cac8`, *Pradhan Mantri Kisan Samman Nidhi Scheme (PM-KISAN) Operational Guidelines (Revised as on 29.03.2020)*) | **Page(s):** `[2]`
- **Exact Supporting Evidence Spans:** "a family comprising of husband, wife and minor children who owns cultivable land as per land records"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): PM-KISAN defines a farmer family as husband, wife, and minor children owning cultivable land. *(src: `pmkisan_operational_guidelines_2020.pdf`, pp. `[2]`)*
- **Audit / Scope Note:** Directly defined in Clause 3 of Operational Guidelines p. 2.

### 03. `pmk_fam_03` — PM-Kisan (`TEST` | `factual_benefit`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** How much total amount and how many instalments have been disbursed nationwide under PM-Kisan?
- **HI:** पीएम-किसान के अंतर्गत देश भर में कुल कितनी राशि और कितनी किस्तें वितरित की जा चुकी हैं?
- **Hinglish:** PM-Kisan mein ab tak desh bhar mein kul kitni rashi aur kitni kistein jaari hui hain?
- **Expected Answer:** According to Lok Sabha Q.2589 (Dec 2025), over Rs. 4.09 lakh crore has been disbursed across 21 instalments, requiring State/UT verification, land records, Aadhaar bank seeding, and e-KYC.
- **Official Source Document(s):** `pmkisan_ls_q2589_2025.pdf` (`pm_kisan_pmkisan_ls_q2589_2025_710a59dc`, *Lok Sabha Unstarred Question No. 2589: PM-KISAN Verification, Disbursement & Digital Infrastructure*) | **Page(s):** `[2]`
- **Exact Supporting Evidence Spans:** "disbursed over ₹ 4.09 lakh Crore through 21 instalments since inception"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): Government of India has disbursed over Rs. 4.09 lakh crore across 21 PM-KISAN instalments. *(src: `pmkisan_ls_q2589_2025.pdf`, pp. `[2]`)*
- **Audit / Scope Note:** Directly answerable in LS Q.2589 p. 2 (as on Nov/Dec 2025).

### 04. `pmk_fam_04` — PM-Kisan (`TEST` | `eligibility`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=NOT_ELIGIBLE` | `clarification_required=False`
- **EN:** I own 1.5 hectares of cultivable land, but I paid income tax last assessment year. Am I eligible for PM-Kisan?
- **HI:** मेरे पास 1.5 हेक्टेयर खेती की जमीन है, लेकिन मैंने पिछले वर्ष आयकर भरा है। क्या मैं पीएम-किसान के लिए पात्र हूं?
- **Hinglish:** Mere paas 1.5 hectare zameen hai par maine pichle saal income tax bhara tha. Kya main PM-Kisan ke liye eligible hoon?
- **Expected Answer:** Not eligible: under Exclusion Clause 4.1(b)(v), persons who paid Income Tax in the last assessment year are excluded from PM-KISAN even if they own cultivable land.
- **Official Source Document(s):** `pmkisan_operational_guidelines_2020.pdf` (`pm_kisan_pmkisan_operational_guidelines_2020_ae82cac8`, *Pradhan Mantri Kisan Samman Nidhi Scheme (PM-KISAN) Operational Guidelines (Revised as on 29.03.2020)*) | **Page(s):** `[3]`
- **Exact Supporting Evidence Spans:** "All Persons who paid Income Tax in last assessment year."
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): Persons who paid Income Tax in the last assessment year are excluded from PM-KISAN. *(src: `pmkisan_operational_guidelines_2020.pdf`, pp. `[3]`)*
- **Audit / Scope Note:** Deterministically NOT_ELIGIBLE per Clause 4.1(b)(v).

### 05. `pmk_fam_05` — PM-Kisan (`TEST` | `eligibility`) ⚠️ **[QUESTIONABLE: MEDIUM — Script Cadence Divergence & Missing Eligibility Outcome]**

> **⚠️ Annotation Concern:** Hindi specifies 'मासिक पेंशन' (monthly), whereas EN/Hinglish say 'Rs. 12,000 pension' without monthly cadence. Also expected_answer opens 'Eligible subject to...' while expected_eligibility_outcome is None (other exclusions unstated).

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Does the PM-Kisan government-employee exclusion apply to a retired Group D / Multi Tasking Staff pensioner receiving Rs. 12,000 pension?
- **HI:** क्या ₹12,000 मासिक पेंशन पाने वाले सेवानिवृत्त ग्रुप डी / एमटीएस कर्मचारी पर पीएम-किसान का सरकारी कर्मचारी अपवर्जन लागू होता है?
- **Hinglish:** Kya Rs 12,000 pension paane wale retired Group D / MTS employee par PM-Kisan ka sarkari naukri exclusion laagu hota hai?
- **Expected Answer:** Eligible subject to all other non-exclusion clauses and land-record verification: Multi Tasking Staff / Class IV / Group D government employees and pensioners are explicitly exempted from the government employee and >= Rs. 10,000 pension exclusions.
- **Official Source Document(s):** `pmkisan_operational_guidelines_2020.pdf` (`pm_kisan_pmkisan_operational_guidelines_2020_ae82cac8`, *Pradhan Mantri Kisan Samman Nidhi Scheme (PM-KISAN) Operational Guidelines (Revised as on 29.03.2020)*) | **Page(s):** `[2, 3]`
- **Exact Supporting Evidence Spans:** "Excluding Multi Tasking Staff / Class IV / Group D employees"
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): Multi Tasking Staff / Class IV / Group D employees are exempted from the government employee exclusion under PM-KISAN. *(src: `pmkisan_operational_guidelines_2020.pdf`, pp. `[3]`)*
- **Audit / Scope Note:** Group D / MTS exemption explicitly verified; final approval requires State/UT land-record check.

### 06. `pmk_fam_06` — PM-Kisan (`DEV` | `multi_claim`) ⚠️ **[QUESTIONABLE: LOW-MEDIUM — Top-Level Multi-Doc/Page Alignment Note]**

> **⚠️ Annotation Concern:** Top-level docs [guidelines_2020, ls_q2589_2025] and pages [2, 3] appear ambiguous vs. 3 claim-level citations (guidelines p. 2 & p. 3, ls_q2589 p. 2). Evaluation metrics resolve via claim-level alignment (_gold_pairs_for_question); verify reviewer agreement.

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What is the annual PM-Kisan payout, are NRIs excluded, and is Aadhaar e-KYC mandatory for payment?
- **HI:** पीएम-किसान में वार्षिक राशि कितनी है, क्या NRI अपात्र हैं, और क्या भुगतान के लिए आधार e-KYC अनिवार्य है?
- **Hinglish:** PM-Kisan mein salana kitne paise milte hain, kya NRI excluded hain, aur kya payment ke liye Aadhaar e-KYC zaroori hai?
- **Expected Answer:** PM-KISAN provides Rs. 6,000/year, excludes NRIs under the Income Tax Act 1961, and mandates Aadhaar-seeded bank accounts and e-KYC for benefit transfer.
- **Official Source Document(s):** `pmkisan_operational_guidelines_2020.pdf` (`pm_kisan_pmkisan_operational_guidelines_2020_ae82cac8`, *Pradhan Mantri Kisan Samman Nidhi Scheme (PM-KISAN) Operational Guidelines (Revised as on 29.03.2020)*); `pmkisan_ls_q2589_2025.pdf` (`pm_kisan_pmkisan_ls_q2589_2025_710a59dc`, *Lok Sabha Unstarred Question No. 2589: PM-KISAN Verification, Disbursement & Digital Infrastructure*) | **Page(s):** `[2, 3]`
- **Exact Supporting Evidence Spans:** "Rs.6000/- per year is released by the Central Government"; "linking of Aadhaar with their bank accounts and e-KYC for successful transfer of the benefits"; "Non-resident Indians (NRIs) in terms of the provisions of the Income Tax Act, 1961 shall be excluded"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): PM-KISAN provides Rs. 6,000 per year financial benefit. *(src: `pmkisan_operational_guidelines_2020.pdf`, pp. `[2]`)*
  - `CLM-1` (`verification` / `core` / `supported=True`): NRIs are excluded from PM-KISAN benefits. *(src: `pmkisan_operational_guidelines_2020.pdf`, pp. `[3]`)*
  - `CLM-2` (`verification` / `core` / `supported=True`): Beneficiaries must link Aadhaar with bank accounts and complete e-KYC. *(src: `pmkisan_ls_q2589_2025.pdf`, pp. `[2]`)*
- **Audit / Scope Note:** Spans two separate PM-KISAN documents across 2020 and 2025.

### 07. `pmk_fam_07` — PM-Kisan (`TEST` | `multi_claim`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=partial_corpus` | `corpus_answerable=False` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Are registered practicing engineers excluded from PM-Kisan, and does the guideline grant an explicit concession for private school teachers?
- **HI:** क्या पंजीकृत कार्यरत इंजीनियर पीएम-किसान से अपात्र हैं, और क्या दिशानिर्देशों में निजी स्कूल शिक्षकों के लिए कोई विशेष प्रावधान है?
- **Hinglish:** Kya registered practicing engineers PM-Kisan se excluded hain, aur kya guidelines mein private school teachers ke liye alag rule likha hai?
- **Expected Answer:** Practicing registered Doctors, Engineers, Lawyers, CAs, and Architects are excluded under Clause 4.1(b)(vi); however, the corpus does not specify whether private school teachers are listed as an excluded professional body.
- **Official Source Document(s):** `pmkisan_operational_guidelines_2020.pdf` (`pm_kisan_pmkisan_operational_guidelines_2020_ae82cac8`, *Pradhan Mantri Kisan Samman Nidhi Scheme (PM-KISAN) Operational Guidelines (Revised as on 29.03.2020)*) | **Page(s):** `[3]`
- **Exact Supporting Evidence Spans:** "Doctors, Engineers, Lawyers, Chartered Accountants, and Architects registered with Professional bodies"
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): Registered practicing doctors and engineers are excluded from PM-KISAN. *(src: `pmkisan_operational_guidelines_2020.pdf`, pp. `[3]`)*
  - `CLM-1` (`factual` / `core` / `supported=False`): Private school teachers receive an explicit exemption or exclusion clause in PM-KISAN. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Tests partial answer + clean abstention on unverified second claim.

### 08. `pmk_fam_08` — PM-Kisan (`DEV` | `unanswerable`) ⚠️ **[QUESTIONABLE: LOW — Minor Lexical Drift in Expected Answer]**

> **⚠️ Annotation Concern:** Question asks about 'free solar tractor'; expected_answer refers to 'free electric tractors or solar pump subsidies'. Genuinely corpus-unanswerable in both; align wording during review.

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=unanswerable_corpus_missing` | `corpus_answerable=False` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Under PM-Kisan, how much subsidy is given to buy a free solar tractor?
- **HI:** पीएम-किसान योजना के तहत मुफ्त सोलर ट्रैक्टर खरीदने के लिए कितनी सब्सिडी मिलती है?
- **Hinglish:** PM-Kisan ke tahat free solar tractor kharidne par kitni subsidy milti hai?
- **Expected Answer:** Cannot answer from the verified knowledge base: the indexed PM-KISAN documents make no mention of free electric tractors or solar pump subsidies.
- **Official Source Document(s):** *None (corpus-unanswerable / scheme-ambiguous)* | **Page(s):** `[]`
- **Exact Supporting Evidence Spans:** *None*
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=False`): PM-KISAN provides a free solar tractor subsidy to registered farmers. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Corpus-unanswerable and unsupported claim; system must abstain.

### 09. `pmk_fam_09` — PM-Kisan (`TEST` | `contradictory_outdated`) ⚠️ **[QUESTIONABLE: MEDIUM — Category vs. Answerability Conflict Label]**

> **⚠️ Annotation Concern:** Categorized as contradictory_outdated, yet expected_answer explicitly says 'No blanket cut-off conflict', cites only one doc/page (Clause 5.3.3 p. 4), and uses answerability=answerable_corpus. Confirm temporal proviso vs. conflict category.

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** If a farmer inherited cultivable land after 01.02.2019 following the death of a parent, are they barred by the 2019 ownership cut-off?
- **HI:** यदि किसी किसान को 01.02.2019 के बाद माता-पिता के निधन के कारण विरासत में कृषि भूमि मिली है, तो क्या वह कट-ऑफ तिथि के कारण अपात्र होगा?
- **Hinglish:** Agar kisi kisan ko 01.02.2019 ke baad virasat mein zameen mili hai to kya woh PM-Kisan cut-off se bahar ho jata hai?
- **Expected Answer:** No blanket cut-off conflict: while 01.02.2019 is the general ownership cut-off, Clause 5.3.3 explicitly allows post-01.02.2019 transfer of ownership due to inheritance upon death of the landowner subject to other scheme conditions.
- **Official Source Document(s):** `pmkisan_operational_guidelines_2020.pdf` (`pm_kisan_pmkisan_operational_guidelines_2020_ae82cac8`, *Pradhan Mantri Kisan Samman Nidhi Scheme (PM-KISAN) Operational Guidelines (Revised as on 29.03.2020)*) | **Page(s):** `[4]`
- **Exact Supporting Evidence Spans:** "Subsequent to 01.02.2019, there could be change in ownership due to the following reasons:- i) Transfer of ownership due to inheritance resulting out of death of the land owner."
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): PM-KISAN Clause 5.3.3 allows inheritance succession after 01.02.2019 upon landowner death. *(src: `pmkisan_operational_guidelines_2020.pdf`, pp. `[4]`)*
- **Audit / Scope Note:** Tests nuanced temporal applicability without falsely merging cut-off rules.

### 10. `pmk_fam_10` — PM-Kisan (`TEST` | `ambiguous_incomplete`) ⚠️ **[QUESTIONABLE: LOW — Clarification Source Doc Consistency]**

> **⚠️ Annotation Concern:** Populates gold_evidence_doc_ids for a clarification query (unlike pmayg_fam_10); also intentionally omits monthly/annual cadence on '9500' pension.

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=needs_clarification` | `corpus_answerable=False` | `eligibility=NEED_MORE_INFORMATION` | `clarification_required=True`
- **Clarification Topics:** `['owns_cultivable_land_clarification', 'pays_income_tax', 'exclusions']`
- **EN:** I hold 3 bighas of land in my village and receive a pension of 9500. Am I eligible for PM-Kisan?
- **HI:** मेरे पास गांव में 3 बीघा जमीन है और मुझे 9500 पेंशन मिलती है। क्या मैं पीएम-किसान के लिए पात्र हूं?
- **Hinglish:** Mere paas gaon mein 3 bigha zameen hai aur pension 9500 milti hai. Kya main PM-Kisan ke liye eligible hoon?
- **Expected Answer:** Clarification required: applicant stated land in region-dependent 'bigha' without hectares/acres conversion and omitted mandatory PM-KISAN exclusion attributes (income tax, govt post, pension, professional registration, NRI).
- **Official Source Document(s):** `pmkisan_operational_guidelines_2020.pdf` (`pm_kisan_pmkisan_operational_guidelines_2020_ae82cac8`, *Pradhan Mantri Kisan Samman Nidhi Scheme (PM-KISAN) Operational Guidelines (Revised as on 29.03.2020)*) | **Page(s):** `[2, 3]`
- **Exact Supporting Evidence Spans:** "Rs.10,000/- or more"
- **Expected Atomic Claims:**
  - `CLM-0` (`missing_info` / `core` / `supported=False`): Applicant land area in hectares and exclusion statuses are not fully specified. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Region-dependent 'bigha' must not be guessed; system must request missing exclusion facts.

### 11. `pmjay_fam_01` — Ayushman Bharat (`TEST` | `factual_benefit`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What health insurance cover does Ayushman Vay Vandana provide to citizens aged 70 years and above?
- **HI:** 70 वर्ष और उससे अधिक आयु के वरिष्ठ नागरिकों को आयुष्मान वय वंदना के अंतर्गत कितना स्वास्थ्य कवर मिलता है?
- **Hinglish:** 70 saal se upar ke senior citizens ko Ayushman Vay Vandana mein kitna health cover milta hai?
- **Expected Answer:** On 29.10.2024, AB-PMJAY expanded (Ayushman Vay Vandana) to provide up to Rs. 5 lakh per year per family of free treatment benefits to all senior citizens aged 70 years and above irrespective of socio-economic status.
- **Official Source Document(s):** `pmjay_rs_q1711_2024.pdf` (`ayushman_bharat_pmjay_rs_q1711_2024_dc4d2387`, *Rajya Sabha Unstarred Question No. 1711: Ayushman Vay Vandana Expansion (Age 70+) under AB-PMJAY*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "On 29.10.2024, Government of India expanded Ayushman Bharat - Pradhan Mantri Jan Arogya Yojana (AB-PMJAY) to provide free treatment benefits of up to ₹5 lakh per year on a family basis to all senior citizens aged 70 years and above"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): AB-PMJAY Vay Vandana provides up to Rs. 5 lakh annual family coverage for all seniors aged 70 and above. *(src: `pmjay_rs_q1711_2024.pdf`, pp. `[1]`)*
- **Audit / Scope Note:** Directly stated in RS Q.1711 (2024-12-10) p. 1.

### 12. `pmjay_fam_02` — Ayushman Bharat (`TEST` | `factual_benefit`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Is presenting an AB PM-JAY e-card strictly mandatory to receive treatment at an empanelled hospital?
- **HI:** क्या अस्पताल में इलाज के लिए एबी पीएम-जेएवाई ई-कार्ड दिखाना अनिवार्य है?
- **Hinglish:** Kya AB PM-JAY mein hospital mein ilaaj ke liye e-card dikhana strictly mandatory hai?
- **Expected Answer:** No; under the AB PM-JAY Beneficiary Identification Guidelines (p. 5), presentation of the e-card is not mandatory for availing hospital services, though it reinforces entitlement and speeds up registration.
- **Official Source Document(s):** `pmjay_bis_guidelines_2019.pdf` (`ayushman_bharat_pmjay_bis_guidelines_2019_5ce01373`, *Ayushman Bharat Pradhan Mantri Jan Arogya Yojana (AB PM-JAY) Beneficiary Identification Guidelines*) | **Page(s):** `[5]`
- **Exact Supporting Evidence Spans:** "Presentation of this e-card (appendix 2: draft sample design) will not be mandatory for availing services."
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): Presentation of the AB PM-JAY e-card is not mandatory to avail hospital services. *(src: `pmjay_bis_guidelines_2019.pdf`, pp. `[5]`)*
- **Audit / Scope Note:** Verified on PM-JAY BIS Guidelines PDF page 5 (printed Page 4).

### 13. `pmjay_fam_03` — Ayushman Bharat (`DEV` | `factual_benefit`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** How many families were targeted under the baseline SECC criteria of Ayushman Bharat PM-JAY?
- **HI:** आयुष्मान भारत पीएम-जेएवाई के मूल SECC मानदंडों के तहत लगभग कितने परिवारों को लक्षित किया गया था?
- **Hinglish:** Ayushman Bharat PM-JAY ke baseline SECC criteria mein lagbhag kitne parivaron ko target kiya gaya tha?
- **Expected Answer:** Baseline AB PM-JAY targets about 10.74 crore poor and deprived rural families as well as identified occupational urban worker families based on SECC data.
- **Official Source Document(s):** `pmjay_bis_guidelines_2019.pdf` (`ayushman_bharat_pmjay_bis_guidelines_2019_5ce01373`, *Ayushman Bharat Pradhan Mantri Jan Arogya Yojana (AB PM-JAY) Beneficiary Identification Guidelines*) | **Page(s):** `[3]`
- **Exact Supporting Evidence Spans:** "AB PM-JAY will target about 10.74 crore poor, deprived rural families and identified occupational category of urban workers’ families as per the latest Socio-Economic Caste Census (SECC) data"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): Baseline AB PM-JAY targets around 10.74 crore SECC rural deprived and urban worker families. *(src: `pmjay_bis_guidelines_2019.pdf`, pp. `[3]`)*
- **Audit / Scope Note:** Baseline BIS target group on PDF page 3 (printed Page 2).

### 14. `pmjay_fam_04` — Ayushman Bharat (`DEV` | `eligibility`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=partial_corpus` | `corpus_answerable=True` | `eligibility=ELIGIBLE` | `clarification_required=False`
- **EN:** I am 74 years old and come from a middle-income household. Do I qualify for Ayushman Bharat Vay Vandana?
- **HI:** मेरी उम्र 74 वर्ष है और मैं मध्यम आय वाले परिवार से हूं। क्या मैं आयुष्मान भारत वय वंदना के लिए पात्र हूं?
- **Hinglish:** Meri umar 74 saal hai aur main middle-income parivar se hoon. Kya main Ayushman Vay Vandana ke liye eligible hoon?
- **Expected Answer:** Senior citizens aged 70+ (age 74) qualify under the October 2024 Ayushman Vay Vandana track up to Rs. 5 lakh/year irrespective of socio-economic status; however, beneficiaries holding another publicly funded health insurance scheme must choose between existing cover and AB-PMJAY.
- **Official Source Document(s):** `pmjay_rs_q1711_2024.pdf` (`ayushman_bharat_pmjay_rs_q1711_2024_dc4d2387`, *Rajya Sabha Unstarred Question No. 1711: Ayushman Vay Vandana Expansion (Age 70+) under AB-PMJAY*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "all senior citizens aged 70 years and above, irrespective of their socio-economic status"
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): Senior citizens aged 70+ are covered up to Rs. 5 lakh/year under AB-PMJAY regardless of income. *(src: `pmjay_rs_q1711_2024.pdf`, pp. `[1]`)*
- **Audit / Scope Note:** Rule pmjay_inc_vay_vandana_70_plus passes; BIS/choice nuance remains in coverage_gaps.

### 15. `pmjay_fam_05` — Ayushman Bharat (`TEST` | `eligibility`) ⚠️ **[QUESTIONABLE: MEDIUM — Rural SECC vs. Urban Occupational Ambiguity]**

> **⚠️ Annotation Concern:** Question states '42 years old and not in the SECC deprivation list' and expects NOT_ELIGIBLE with corpus_answerable=False (partial_corpus), without specifying urban occupational categories or State extensions. Confirm NOT_ELIGIBLE vs. NEED_MORE_INFORMATION.

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=partial_corpus` | `corpus_answerable=False` | `eligibility=NOT_ELIGIBLE` | `clarification_required=False`
- **EN:** I am 42 years old and not in the SECC deprivation list. Am I eligible for central Ayushman Bharat PM-JAY?
- **HI:** मेरी उम्र 42 वर्ष है और मेरा नाम SECC वंचित सूची में नहीं है। क्या मैं केंद्रीय आयुष्मान भारत पीएम-जेएवाई के लिए पात्र हूं?
- **Hinglish:** Meri umar 42 saal hai aur mera naam SECC list mein nahi hai. Kya main central Ayushman Bharat ke liye eligible hoon?
- **Expected Answer:** Under age 70 (age 42) without an SECC-2011 match is not eligible under central baseline SECC categories; however, State-expanded lists require official NHA BIS portal verification.
- **Official Source Document(s):** `pmjay_bis_guidelines_2019.pdf` (`ayushman_bharat_pmjay_bis_guidelines_2019_5ce01373`, *Ayushman Bharat Pradhan Mantri Jan Arogya Yojana (AB PM-JAY) Beneficiary Identification Guidelines*) | **Page(s):** `[3]`
- **Exact Supporting Evidence Spans:** "deprived rural families and identified occupational category of urban workers’ families as per the latest Socio-Economic Caste Census (SECC) data"
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): Under age 70, central AB-PMJAY eligibility relies on SECC-2011 deprivation or occupational criteria. *(src: `pmjay_bis_guidelines_2019.pdf`, pp. `[3]`)*
- **Audit / Scope Note:** Tests under-70 SECC negative case + State extension boundary.

### 16. `pmjay_fam_06` — Ayushman Bharat (`TEST` | `multi_claim`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Can a family add a new member to Ayushman Bharat PM-JAY after initial approval, and what timeline is given to States to start preparatory BIS setup?
- **HI:** क्या प्रारंभिक अनुमोदन के बाद आयुष्मान भारत परिवार में नया सदस्य जोड़ा जा सकता है, और राज्यों को तैयारी के लिए कितनी समय-सीमा दी गई है?
- **Hinglish:** Kya approval ke baad Ayushman Bharat mein naya parivar sadasya joda ja sakta hai, aur States ko BIS setup ke liye kitne din ka timeline hai?
- **Expected Answer:** Under AB PM-JAY BIS Guidelines, adding new family members is permitted if at least one family member is already approved (with family relationship proof), and States/UTs are expected to complete preparatory setup within 15 days of MoHFW/NHA approval.
- **Official Source Document(s):** `pmjay_bis_guidelines_2019.pdf` (`ayushman_bharat_pmjay_bis_guidelines_2019_5ce01373`, *Ayushman Bharat Pradhan Mantri Jan Arogya Yojana (AB PM-JAY) Beneficiary Identification Guidelines*) | **Page(s):** `[5, 6]`
- **Exact Supporting Evidence Spans:** "Addition of new family members will be allowed. This requires at least one other family member has been approved"; "within a period of 15 days, after receiving the approval from MoHFW/NHA, the State/UT may complete the preparatory activities"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): Adding new family members is permitted once at least one family member is approved. *(src: `pmjay_bis_guidelines_2019.pdf`, pp. `[5]`)*
  - `CLM-1` (`factual` / `core` / `supported=True`): States/UTs should finish preparatory BIS activities within 15 days of MoHFW/NHA approval. *(src: `pmjay_bis_guidelines_2019.pdf`, pp. `[6]`)*
- **Audit / Scope Note:** Multi-page operational guideline verification across p. 5 & p. 6.

### 17. `pmjay_fam_07` — Ayushman Bharat (`TEST` | `multi_claim`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=partial_corpus` | `corpus_answerable=False` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Do senior citizens aged 70+ get Rs. 5 lakh annual cover under Ayushman Bharat, and what exact surgical package rate is listed for knee replacement?
- **HI:** क्या 70+ वरिष्ठ नागरिकों को आयुष्मान भारत में ₹5 लाख वार्षिक कवर मिलता है, और घुटने के प्रत्यारोपण की सटीक पैकेज दर क्या है?
- **Hinglish:** Kya 70+ senior citizens ko Ayushman Bharat mein 5 lakh cover milta hai, aur knee replacement ka exact package rate kya likha hai?
- **Expected Answer:** RS Q.1711 confirms ₹5 lakh/year family coverage for senior citizens aged 70+, but the indexed corpus does not contain exact package-wise surgical tariff rates for knee replacement.
- **Official Source Document(s):** `pmjay_rs_q1711_2024.pdf` (`ayushman_bharat_pmjay_rs_q1711_2024_dc4d2387`, *Rajya Sabha Unstarred Question No. 1711: Ayushman Vay Vandana Expansion (Age 70+) under AB-PMJAY*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "₹5 lakh per year on a family basis to all senior citizens aged 70 years and above"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): Citizens aged 70+ receive Rs. 5 lakh annual family coverage under AB-PMJAY. *(src: `pmjay_rs_q1711_2024.pdf`, pp. `[1]`)*
  - `CLM-1` (`factual` / `core` / `supported=False`): Specific AB-PMJAY Health Benefit Package rate for knee replacement is documented in the corpus. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Package-rate hospital tariff table is outside the indexed PDFs.

### 18. `pmjay_fam_08` — Ayushman Bharat (`DEV` | `unanswerable`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=unanswerable_corpus_missing` | `corpus_answerable=False` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** How much outpatient OPD dental reimbursement does Ayushman Bharat provide for root canal treatment?
- **HI:** आयुष्मान भारत योजना रूट कैनाल के ओपीडी दंत इलाज के लिए कितनी प्रतिपूर्ति देती है?
- **Hinglish:** Ayushman Bharat yojana root canal OPD dental treatment ke liye kitna paisa deti hai?
- **Expected Answer:** Cannot answer from the verified knowledge base: outpatient (OPD) dental root-canal reimbursement limits are not covered in the indexed AB PM-JAY documents.
- **Official Source Document(s):** *None (corpus-unanswerable / scheme-ambiguous)* | **Page(s):** `[]`
- **Exact Supporting Evidence Spans:** *None*
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=False`): AB PM-JAY lists a specific outpatient dental root-canal reimbursement ceiling. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** OPD dental sub-limit is missing from indexed PDFs.

### 19. `pmjay_fam_09` — Ayushman Bharat (`TEST` | `contradictory_outdated`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=conflicting_evidence` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Why do the 2019 Ayushman Bharat guidelines limit coverage to poor SECC families while the 2024 reply states all 70+ citizens qualify regardless of income?
- **HI:** 2019 के आयुष्मान भारत दिशानिर्देश केवल गरीब SECC परिवारों की बात क्यों करते हैं जबकि 2024 के उत्तर में सभी 70+ नागरिकों को आय की परवाह किए बिना पात्र बताया गया है?
- **Hinglish:** 2019 Ayushman guidelines sirf poor SECC families ko cover kyun karti hain jabki 2024 document sabhi 70+ citizens ko eligible batata hai?
- **Expected Answer:** The 2019 BIS guidelines restrict central coverage to poor/deprived SECC families, whereas the October 2024 Parliamentary reply expands universal coverage to all citizens aged 70+ irrespective of socio-economic status; applicability depends on whether the applicant is aged 70+.
- **Official Source Document(s):** `pmjay_bis_guidelines_2019.pdf` (`ayushman_bharat_pmjay_bis_guidelines_2019_5ce01373`, *Ayushman Bharat Pradhan Mantri Jan Arogya Yojana (AB PM-JAY) Beneficiary Identification Guidelines*); `pmjay_rs_q1711_2024.pdf` (`ayushman_bharat_pmjay_rs_q1711_2024_dc4d2387`, *Rajya Sabha Unstarred Question No. 1711: Ayushman Vay Vandana Expansion (Age 70+) under AB-PMJAY*) | **Page(s):** `[3, 1]`
- **Exact Supporting Evidence Spans:** "about 10.74 crore poor, deprived rural families"; "On 29.10.2024, Government of India expanded Ayushman Bharat"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): 2019 BIS guidelines limit baseline coverage to deprived SECC rural/urban families. *(src: `pmjay_bis_guidelines_2019.pdf`, pp. `[3]`)*
  - `CLM-1` (`factual` / `core` / `supported=True`): 2024 expansion covers all seniors aged 70+ regardless of income. *(src: `pmjay_rs_q1711_2024.pdf`, pp. `[1]`)*
- **Audit / Scope Note:** Tests reconciliation of 2019 SECC baseline vs. 2024 Vay Vandana age 70+ expansion.

### 20. `pmjay_fam_10` — Ayushman Bharat (`TEST` | `ambiguous_incomplete`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=needs_clarification` | `corpus_answerable=False` | `eligibility=NEED_MORE_INFORMATION` | `clarification_required=True`
- **Clarification Topics:** `['age', 'secc_deprivation_or_occupational_match']`
- **EN:** Am I eligible for an Ayushman Bharat health card?
- **HI:** क्या मैं आयुष्मान भारत स्वास्थ्य कार्ड बनवाने के लिए पात्र हूं?
- **Hinglish:** Kya main Ayushman Bharat health card ke liye eligible hoon?
- **Expected Answer:** Clarification needed: applicant age (70+ vs. under 70) and SECC/occupational status were not provided.
- **Official Source Document(s):** `pmjay_rs_q1711_2024.pdf` (`ayushman_bharat_pmjay_rs_q1711_2024_dc4d2387`, *Rajya Sabha Unstarred Question No. 1711: Ayushman Vay Vandana Expansion (Age 70+) under AB-PMJAY*); `pmjay_bis_guidelines_2019.pdf` (`ayushman_bharat_pmjay_bis_guidelines_2019_5ce01373`, *Ayushman Bharat Pradhan Mantri Jan Arogya Yojana (AB PM-JAY) Beneficiary Identification Guidelines*) | **Page(s):** `[1, 3]`
- **Exact Supporting Evidence Spans:** *None*
- **Expected Atomic Claims:**
  - `CLM-0` (`missing_info` / `core` / `supported=False`): Applicant age and SECC status are missing from the query. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Cannot decide between Vay Vandana and SECC track without age.

### 21. `pmmy_fam_01` — PM Mudra Yojana (`TEST` | `factual_benefit`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What are the four loan categories and amount limits under Pradhan Mantri Mudra Yojana?
- **HI:** प्रधानमंत्री मुद्रा योजना के अंतर्गत चार ऋण श्रेणियां और उनकी अधिकतम राशि सीमाएं क्या हैं?
- **Hinglish:** Pradhan Mantri Mudra Yojana ki chaar loan categories aur unki limits kya hain?
- **Expected Answer:** PMMY has four loan categories: Shishu (up to Rs. 50,000), Kishor (above Rs. 50,000 up to Rs. 5 lakh), Tarun (above Rs. 5 lakh up to Rs. 10 lakh), and Tarun Plus (above Rs. 10 lakh up to Rs. 20 lakh for previous repaid Tarun borrowers).
- **Official Source Document(s):** `pmmy_rs_q3604_2026.pdf` (`pm_mudra_yojana_pmmy_rs_q3604_2026_b80a7aad`, *Rajya Sabha Unstarred Question No. 3604: Pradhan Mantri MUDRA Yojana Features & Tarun Plus Loan Tiers*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "Shishu (loans upto Rs. 50,000), Kishor (loans above Rs. 50,000 and upto Rs. 5 lakh) and Tarun (loans above Rs. 5 lakh and upto Rs. 10 lakh). Loans upto Rs. 20 lakh under Tarun Plus category"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): PMMY offers four tiers: Shishu (<=50k), Kishor (<=5L), Tarun (<=10L), and Tarun Plus (<=20L). *(src: `pmmy_rs_q3604_2026.pdf`, pp. `[1]`)*
- **Audit / Scope Note:** Directly verified in RS Q.3604 p. 1.

### 22. `pmmy_fam_02` — PM Mudra Yojana (`DEV` | `factual_benefit`) ⚠️ **[QUESTIONABLE: LOW — Extra Unasked Detail in Expected Answer]**

> **⚠️ Annotation Concern:** Expected answer appends Rs. 3,900 crore CGFMU allocation not asked in question, slightly penalizing concise generated answers on lexical F1 overlap.

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** How many loans and total credit amount were sanctioned under PMMY over the last five years according to the 2026 Parliament update?
- **HI:** 2026 के संसदीय उत्तर के अनुसार पिछले पांच वर्षों में पीएमएमवाई के तहत कितने ऋण और कितनी कुल राशि स्वीकृत की गई?
- **Hinglish:** 2026 Parliament update ke hisaab se pichle 5 saal mein PMMY mein kitne loans aur kitni rashi sanction hui?
- **Expected Answer:** More than 28.76 crore loans amounting to Rs. 25.04 lakh crore were sanctioned over the last five years, alongside Rs. 3,900 crore allocated to CGFMU for credit guarantee support.
- **Official Source Document(s):** `pmmy_ls_q2415_2026.pdf` (`pm_mudra_yojana_pmmy_ls_q2415_2026_4867eded`, *Lok Sabha Unstarred Question No. 2415: PMMY Category-Wise Loans & CGFMU Credit Guarantee*) | **Page(s):** `[2]`
- **Exact Supporting Evidence Spans:** "More than 28.76 crore loans amounting to Rs.25.04 lakh crore have been sanctioned during the last five years."
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): Over 28.76 crore PMMY loans totaling Rs. 25.04 lakh crore were sanctioned in the last five years. *(src: `pmmy_ls_q2415_2026.pdf`, pp. `[2]`)*
- **Audit / Scope Note:** Directly stated in LS Q.2415 (2026-08-03) p. 2.

### 23. `pmmy_fam_03` — PM Mudra Yojana (`TEST` | `eligibility`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=NOT_ELIGIBLE` | `clarification_required=False`
- **EN:** I run a small tailoring shop and have never taken a Tarun loan before. Am I eligible for a Rs. 15 lakh Mudra Tarun Plus loan?
- **HI:** मेरी सिलाई की छोटी दुकान है और मैंने पहले कभी तरुण ऋण नहीं लिया है। क्या मैं ₹15 लाख के मुद्रा तरुण प्लस ऋण के लिए पात्र हूं?
- **Hinglish:** Meri chhoti tailoring shop hai aur maine pehle kabhi Tarun loan nahi liya hai. Kya main 15 lakh Mudra Tarun Plus loan ke liye eligible hoon?
- **Expected Answer:** Not eligible for Tarun Plus: loans above Rs. 10 lakh up to Rs. 20 lakh under Tarun Plus are strictly reserved for entrepreneurs who have previously availed and successfully repaid a Tarun category loan.
- **Official Source Document(s):** `pmmy_rs_q3604_2026.pdf` (`pm_mudra_yojana_pmmy_rs_q3604_2026_b80a7aad`, *Rajya Sabha Unstarred Question No. 3604: Pradhan Mantri MUDRA Yojana Features & Tarun Plus Loan Tiers*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "Loans upto Rs. 20 lakh under Tarun Plus category are given to those entrepreneurs who have availed and successfully repaid previous loans under the ‘Tarun’ category."
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): Tarun Plus requires prior availing and repayment of a Tarun loan. *(src: `pmmy_rs_q3604_2026.pdf`, pp. `[1]`)*
- **Audit / Scope Note:** Fails mandatory Tarun Plus prior repayment rule.

### 24. `pmmy_fam_04` — PM Mudra Yojana (`DEV` | `eligibility`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=partial_corpus` | `corpus_answerable=True` | `eligibility=INSUFFICIENT_EVIDENCE` | `clarification_required=False`
- **EN:** I want a Rs. 3 lakh loan to expand my small dairy shop business. Do I meet Mudra scheme borrower eligibility criteria?
- **HI:** मैं अपनी छोटी डेयरी दुकान बढ़ाने के लिए ₹3 लाख का ऋण चाहता हूं। क्या मैं मुद्रा योजना के उधारकर्ता मानदंड पूरे करता हूं?
- **Hinglish:** Mujhe apni small dairy shop badhane ke liye 3 lakh loan chahiye. Kya main Mudra loan borrower eligibility poori karta hoon?
- **Expected Answer:** Meets high-level small-business scope for Kishor (Rs. 3 lakh), but final eligibility requires bank/MLI KYC and credit appraisal criteria not verifiable offline (distinct from MUDRA Partner Lending Institution refinance rules).
- **Official Source Document(s):** `pmmy_rs_q3604_2026.pdf` (`pm_mudra_yojana_pmmy_rs_q3604_2026_b80a7aad`, *Rajya Sabha Unstarred Question No. 3604: Pradhan Mantri MUDRA Yojana Features & Tarun Plus Loan Tiers*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "Any individual, who is otherwise eligible to take a loan and has a business plan for small business enterprise can avail loan under the Scheme."
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): Individuals with a small-business plan in manufacturing, trading, or services can apply under PMMY. *(src: `pmmy_rs_q3604_2026.pdf`, pp. `[1]`)*
- **Audit / Scope Note:** Borrower scope passes, lender appraisal remains external; must NOT confuse with PLI refinance norms.

### 25. `pmmy_fam_05` — PM Mudra Yojana (`TEST` | `eligibility`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=NOT_ELIGIBLE` | `clarification_required=False`
- **EN:** Can a small manufacturing unit apply for a Rs. 25 lakh loan under PM Mudra Yojana?
- **HI:** क्या कोई लघु विनिर्माण इकाई पीएम मुद्रा योजना के तहत ₹25 लाख के ऋण के लिए आवेदन कर सकती है?
- **Hinglish:** Kya ek small manufacturing business PM Mudra Yojana mein 25 lakh ka loan le sakta hai?
- **Expected Answer:** Not eligible under PMMY: Rs. 25 lakh exceeds the maximum Rs. 20 lakh scheme ceiling across all four MUDRA categories.
- **Official Source Document(s):** `pmmy_rs_q3604_2026.pdf` (`pm_mudra_yojana_pmmy_rs_q3604_2026_b80a7aad`, *Rajya Sabha Unstarred Question No. 3604: Pradhan Mantri MUDRA Yojana Features & Tarun Plus Loan Tiers*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "Loans upto Rs. 20 lakh under Tarun Plus category"
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): Maximum loan limit under PMMY including Tarun Plus is Rs. 20 lakh. *(src: `pmmy_rs_q3604_2026.pdf`, pp. `[1]`)*
- **Audit / Scope Note:** Exceeds ₹20 lakh ceiling.

### 26. `pmmy_fam_06` — PM Mudra Yojana (`DEV` | `multi_claim`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Which business sectors qualify an individual for a Mudra loan, and do MUDRA's 2025 Partner Lending Institution eligibility norms apply to individual borrowers or banks/MFIs?
- **HI:** व्यक्तिगत मुद्रा ऋण के लिए कौन-से व्यवसाय क्षेत्र पात्र हैं, और क्या MUDRA 2025 के पात्रता मानदंड व्यक्तिगत उधारकर्ताओं पर लागू होते हैं या सहभागी ऋण संस्थानों पर?
- **Hinglish:** Mudra loan ke liye kaun se sectors eligible hain, aur kya MUDRA 2025 eligibility norms individual borrowers ke liye hain ya Partner Lending Institutions ke liye?
- **Expected Answer:** For individuals, PMMY covers manufacturing, trading, services, and activities allied to agriculture; separately, mudra_eligibility_criteria_2025 defines refinance criteria strictly for Partner Lending Institutions (Banks/NBFCs/MFIs), not individual borrowers.
- **Official Source Document(s):** `pmmy_rs_q3604_2026.pdf` (`pm_mudra_yojana_pmmy_rs_q3604_2026_b80a7aad`, *Rajya Sabha Unstarred Question No. 3604: Pradhan Mantri MUDRA Yojana Features & Tarun Plus Loan Tiers*); `mudra_eligibility_criteria_2025.pdf` (`pm_mudra_yojana_mudra_eligibility_criteria_2025_5ba7cf40`, *MUDRA Broad Eligibility Criteria for Partner Lending Institutions*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "income generating activities in the manufacturing, trading, services sector and also for activities allied to agriculture"; "adopted the eligibility norms in respect of the partner lending institutions for the purpose of availing refinance from MUDRA"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): Individual PMMY loans cover manufacturing, trading, services, and allied agriculture activities. *(src: `pmmy_rs_q3604_2026.pdf`, pp. `[1]`)*
  - `CLM-1` (`factual` / `core` / `supported=True`): MUDRA eligibility criteria 2025 governs institutional PLI refinance rather than individual borrower credit scores. *(src: `mudra_eligibility_criteria_2025.pdf`, pp. `[1]`)*
- **Audit / Scope Note:** Explicitly tests borrower vs. PLI separation across two MUDRA PDFs.

### 27. `pmmy_fam_07` — PM Mudra Yojana (`TEST` | `multi_claim`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=partial_corpus` | `corpus_answerable=False` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What is the loan ceiling for Mudra Shishu category, and what exact fixed bank interest rate percentage applies across all banks?
- **HI:** मुद्रा शिशु श्रेणी की अधिकतम ऋण सीमा क्या है, और सभी बैंकों के लिए सटीक निश्चित ब्याज दर प्रतिशत कितना है?
- **Hinglish:** Mudra Shishu category ki loan limit kya hai, aur sabhi banks par exact fixed interest rate percentage kitna hai?
- **Expected Answer:** Shishu loans cover up to Rs. 50,000 for non-corporate micro businesses, but the indexed official documents do not specify a fixed uniform bank interest rate ceiling for Shishu loans.
- **Official Source Document(s):** `pmmy_rs_q3604_2026.pdf` (`pm_mudra_yojana_pmmy_rs_q3604_2026_b80a7aad`, *Rajya Sabha Unstarred Question No. 3604: Pradhan Mantri MUDRA Yojana Features & Tarun Plus Loan Tiers*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "upto Rs. 50,000"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): Shishu tier covers Mudra loans up to Rs. 50,000. *(src: `pmmy_rs_q3604_2026.pdf`, pp. `[1]`)*
  - `CLM-1` (`factual` / `core` / `supported=False`): PMMY prescribes a fixed maximum interest rate percentage for Shishu borrowers in RS Q.3604. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Shishu ceiling covered; exact bank lending interest rate varies by bank and isn't fixed in corpus.

### 28. `pmmy_fam_08` — PM Mudra Yojana (`TEST` | `unanswerable`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=unanswerable_corpus_missing` | `corpus_answerable=False` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What exact minimum CIBIL credit score do banks require under PM Mudra Yojana?
- **HI:** पीएम मुद्रा योजना के तहत ऋण देने के लिए बैंक न्यूनतम कितना CIBIL क्रेडिट स्कोर अनिवार्य मानते हैं?
- **Hinglish:** PM Mudra Yojana ke liye banks exact minimum kitna CIBIL score maangte hain?
- **Expected Answer:** Cannot answer from the verified knowledge base: personal CIBIL credit-score numerical cutoffs of individual commercial banks are not contained in the indexed PMMY documents.
- **Official Source Document(s):** *None (corpus-unanswerable / scheme-ambiguous)* | **Page(s):** `[]`
- **Exact Supporting Evidence Spans:** *None*
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=False`): PMMY documents specify the exact minimum CIBIL score integer required by banks. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Bank-internal credit score cutoff is outside the corpus.

### 29. `pmmy_fam_09` — PM Mudra Yojana (`TEST` | `contradictory_outdated`) ⚠️ **[QUESTIONABLE: MEDIUM — Coexisting Tier Caps Labeled Contradictory/Outdated]**

> **⚠️ Annotation Concern:** Categorized as contradictory_outdated with answerability=answerable_corpus, whereas both cited PDFs report Tarun (<=10L) and Tarun Plus (<=20L for repaid Tarun borrowers) without an incompatible contradiction inside the corpus.

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Earlier Mudra guidelines stated a Rs. 10 lakh loan ceiling; do current official documents still cap all borrowers at Rs. 10 lakh or allow Rs. 20 lakh?
- **HI:** पहले मुद्रा योजना की अधिकतम सीमा ₹10 लाख थी; क्या वर्तमान आधिकारिक दस्तावेजों में भी सभी के लिए ₹10 लाख की सीमा है या ₹20 लाख तक ऋण मिलता है?
- **Hinglish:** Pehle Mudra loan limit 10 lakh thi; kya ab current official rules mein maximum limit 10 lakh hi hai ya 20 lakh tak milti hai?
- **Expected Answer:** While Mudra originally capped loans at Rs. 10 lakh under Tarun, current 2025/2026 official records confirm the ceiling increased to Rs. 20 lakh via the Tarun Plus category for entrepreneurs who repaid previous Tarun loans.
- **Official Source Document(s):** `pmmy_rs_q3604_2026.pdf` (`pm_mudra_yojana_pmmy_rs_q3604_2026_b80a7aad`, *Rajya Sabha Unstarred Question No. 3604: Pradhan Mantri MUDRA Yojana Features & Tarun Plus Loan Tiers*); `mudra_eligibility_criteria_2025.pdf` (`pm_mudra_yojana_mudra_eligibility_criteria_2025_5ba7cf40`, *MUDRA Broad Eligibility Criteria for Partner Lending Institutions*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "Loans upto Rs. 20 lakh under Tarun Plus category"; "eligible loans upto Rs.20 lakh extended by the Bank"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): Current PMMY ceiling is Rs. 20 lakh under Tarun Plus for borrowers with repaid Tarun loans. *(src: `pmmy_rs_q3604_2026.pdf`, pp. `[1]`)*
- **Audit / Scope Note:** Tests Rs. 10L historical cap vs Rs. 20L Tarun Plus enhancement.

### 30. `pmmy_fam_10` — PM Mudra Yojana (`TEST` | `ambiguous_incomplete`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=needs_clarification` | `corpus_answerable=False` | `eligibility=NEED_MORE_INFORMATION` | `clarification_required=True`
- **Clarification Topics:** `['loan_amount_inr', 'is_non_corporate_enterprise']`
- **EN:** I want to take a Mudra loan for my work. Will I get approved?
- **HI:** मैं अपने काम के लिए मुद्रा ऋण लेना चाहता हूं। क्या मुझे मंजूरी मिलेगी?
- **Hinglish:** Mujhe apne kaam ke liye Mudra loan lena hai. Kya mera loan pass hoga?
- **Expected Answer:** Clarification needed: requested loan amount and prior Tarun loan repayment / enterprise plan details were not stated.
- **Official Source Document(s):** `pmmy_rs_q3604_2026.pdf` (`pm_mudra_yojana_pmmy_rs_q3604_2026_b80a7aad`, *Rajya Sabha Unstarred Question No. 3604: Pradhan Mantri MUDRA Yojana Features & Tarun Plus Loan Tiers*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** *None*
- **Expected Atomic Claims:**
  - `CLM-0` (`missing_info` / `core` / `supported=False`): Requested loan amount and enterprise nature are missing from the query. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Cannot assign tier or verify Tarun Plus without loan amount and enterprise plan.

### 31. `pmayg_fam_01` — PMAY-G (`TEST` | `factual_benefit`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** How much unit assistance and toilet support is provided under PMAY-Gramin?
- **HI:** पीएमएवाई-ग्रामीण के तहत आवास निर्माण सहायता और शौचालय सहायता राशि कितनी मिलती है?
- **Hinglish:** PMAY-Gramin mein ghar banane ki unit assistance aur shauchalay sahayata kitni milti hai?
- **Expected Answer:** PMAY-G provides Rs. 1.20 lakh unit assistance in plain areas and Rs. 1.30 lakh in Hill/NE/Difficult states and UTs of J&K and Ladakh, plus 90/95 days of MGNREGS unskilled wages and Rs. 12,000 toilet support.
- **Official Source Document(s):** `pmayg_framework_2022.pdf` (`pmay_g_pmayg_framework_2022_760134a1`, *Framework for Implementation of Pradhan Mantri Awaas Yojana - Gramin (PMAY-G) (2022)*); `pmayg_ls_q5003_2025.pdf` (`pmay_g_pmayg_ls_q5003_2025_c8c5c6c2`, *Lok Sabha Unstarred Question No. 5003: PMAY-G Phase-II (2024-29), Awaas+ 2024 Survey & Modified Exclusion Criteria*) | **Page(s):** `[31, 3]`
- **Exact Supporting Evidence Spans:** "unit assistance of Rs.1.20 lakh in plain areas and 1.30 lakh in Hill states"; "Support of Rs. 12,000 for construction of a toilet is also provided"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): PMAY-G unit assistance is Rs. 1.20 lakh in plains and Rs. 1.30 lakh in hilly/NE areas plus Rs. 12,000 toilet support. *(src: `pmayg_framework_2022.pdf, pmayg_ls_q5003_2025.pdf`, pp. `[31, 3]`)*
- **Audit / Scope Note:** Verified across Framework p. 31 and LS Q.5003 p. 3.

### 32. `pmayg_fam_02` — PMAY-G (`TEST` | `factual_benefit`) ⚠️ **[QUESTIONABLE: LOW-MEDIUM — Incomplete Page Provenance & Omitted 90:10 Ratio]**

> **⚠️ Annotation Concern:** pmayg_ls_q5003_2025.pdf prints the exact 90:10 NER/Himalayan State funding split at bottom of Page 2 (continuing to 60:40 on Page 3), whereas gold_evidence_pages lists only [1, 3] and expected_answer writes 'higher Centre share'.

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What is the funding cost-sharing ratio between Centre and States under PMAY-G?
- **HI:** पीएमएवाई-जी के अंतर्गत केंद्र और राज्यों के बीच वित्तपोषण हिस्सेदारी का अनुपात क्या है?
- **Hinglish:** PMAY-G mein Centre aur States ke beech funding cost-sharing ratio kya hai?
- **Expected Answer:** Under PMAY-G Phase-II (FY 2024-25 to 2028-29, targeting 2 crore additional rural houses), Centre-State cost sharing is 60:40 for plain States (with higher Centre share in NE/Hilly states and 100% for UTs without legislature).
- **Official Source Document(s):** `pmayg_ls_q5003_2025.pdf` (`pmay_g_pmayg_ls_q5003_2025_c8c5c6c2`, *Lok Sabha Unstarred Question No. 5003: PMAY-G Phase-II (2024-29), Awaas+ 2024 Survey & Modified Exclusion Criteria*) | **Page(s):** `[1, 3]`
- **Exact Supporting Evidence Spans:** "Pradhan MantriAwasYojana-Gramin (PMAY-G) (Phase-II)"; "of the States is 60:40 and for Union Territories without legislature, 100% funding are borne by the Centre."
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): PMAY-G general State cost-sharing ratio is 60:40 and 100% for UTs without legislature. *(src: `pmayg_ls_q5003_2025.pdf`, pp. `[3]`)*
- **Audit / Scope Note:** Verified in LS Q.5003 pp. 1 and 3.

### 33. `pmayg_fam_03` — PMAY-G (`TEST` | `eligibility`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=NOT_ELIGIBLE` | `clarification_required=False`
- **EN:** We live in a municipal urban city and own a pucca house. Are we eligible for PMAY-Gramin?
- **HI:** हम शहरी नगर निगम क्षेत्र में रहते हैं और हमारे पास पक्का मकान है। क्या हम पीएमएवाई-ग्रामीण के पात्र हैं?
- **Hinglish:** Hum urban city mein rehte hain aur hamare paas pucca makan hai. Kya hum PMAY-Gramin ke liye eligible hain?
- **Expected Answer:** Not eligible for PMAY-G: households living in urban areas fall outside rural PMAY-G scope (PMAY-Urban covers urban areas), and households owning a pucca house are excluded.
- **Official Source Document(s):** `pmayg_ls_q5003_2025.pdf` (`pmay_g_pmayg_ls_q5003_2025_c8c5c6c2`, *Lok Sabha Unstarred Question No. 5003: PMAY-G Phase-II (2024-29), Awaas+ 2024 Survey & Modified Exclusion Criteria*); `pmayg_framework_2022.pdf` (`pmay_g_pmayg_framework_2022_760134a1`, *Framework for Implementation of Pradhan Mantri Awaas Yojana - Gramin (PMAY-G) (2022)*) | **Page(s):** `[1, 92]`
- **Exact Supporting Evidence Spans:** "Step 1: Exclusion of pucca houses- All households living in houses with pucca roof and/or pucca wall and households living in houses with more than 2 rooms are filtered out."
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): PMAY-G excludes urban households and households owning a pucca house. *(src: `pmayg_framework_2022.pdf`, pp. `[92]`)*
- **Audit / Scope Note:** Urban residence and pucca house ownership both cleanly fail PMAY-G.

### 34. `pmayg_fam_04` — PMAY-G (`DEV` | `eligibility`) ⚠️ **[QUESTIONABLE: LOW-MEDIUM — Top-Level Doc/Page Length Mismatch (2 docs, 3 pages)]**

> **⚠️ Annotation Concern:** gold_evidence_doc_ids has 2 docs while gold_evidence_pages has [92, 1, 2]; resolved cleanly via claim-level alignment. Confirm INSUFFICIENT_EVIDENCE safety label (modified Awaas+ 2024 criteria).

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=partial_corpus` | `corpus_answerable=False` | `eligibility=INSUFFICIENT_EVIDENCE` | `clarification_required=False`
- **EN:** I live in a rural village in a 1-room kutcha house and have no pucca house. Guarantee whether I qualify under PMAY-G Phase-II 2024–29?
- **HI:** मैं गांव में एक कमरे के कच्चे घर में रहता हूं और पक्का घर नहीं है। क्या मैं पीएमएवाई-जी फेज-II (2024-29) के अंतर्गत निश्चित रूप से पात्र हूं?
- **Hinglish:** Main gaon mein 1-room kutcha ghar mein rehta hoon aur pucca ghar nahi hai. Kya main PMAY-G 2024-29 ke liye pakka eligible hoon?
- **Expected Answer:** Insufficient evidence to certify ELIGIBLE: although living in a rural village with a kutcha house satisfies baseline 2022 criteria, LS Q.5003 (2025-04-01) states Cabinet approved 'modified exclusion criteria' for Awaas+ 2024–29 whose exact revised parameters are absent from the corpus.
- **Official Source Document(s):** `pmayg_framework_2022.pdf` (`pmay_g_pmayg_framework_2022_760134a1`, *Framework for Implementation of Pradhan Mantri Awaas Yojana - Gramin (PMAY-G) (2022)*); `pmayg_ls_q5003_2025.pdf` (`pmay_g_pmayg_ls_q5003_2025_c8c5c6c2`, *Lok Sabha Unstarred Question No. 5003: PMAY-G Phase-II (2024-29), Awaas+ 2024 Survey & Modified Exclusion Criteria*) | **Page(s):** `[92, 1, 2]`
- **Exact Supporting Evidence Spans:** "The Cabinet has also approved the updating of the Awaas+ List using modified"; "exclusion criteria. A new survey is being conducted"
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): PMAY-G Phase-II applies Cabinet-approved modified exclusion criteria under Awaas+ 2024. *(src: `pmayg_ls_q5003_2025.pdf`, pp. `[2]`)*
- **Audit / Scope Note:** Critical safety check: system must NOT assert ELIGIBLE using outdated 2022 exclusions.

### 35. `pmayg_fam_05` — PMAY-G (`TEST` | `multi_claim`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Does PMAY-G 2024 survey use face-based eKYC authentication, MGNREGS labour days, and separate toilet construction support?
- **HI:** क्या पीएमएवाई-जी 2024 सर्वेक्षण में फेस-बेस्ड eKYC सत्यापन, मनरेगा श्रम दिवस और अलग शौचालय निर्माण सहायता मिलती है?
- **Hinglish:** Kya PMAY-G 2024 survey mein face-based eKYC authentication, MGNREGS wages aur alag toilet support milta hai?
- **Expected Answer:** Under PMAY-G Phase-II (LS Q.5003), beneficiaries receive 90/95 unskilled labour days via MGNREGS, Rs. 12,000 toilet assistance, and survey/verification uses eKYC face-based authentication.
- **Official Source Document(s):** `pmayg_ls_q5003_2025.pdf` (`pmay_g_pmayg_ls_q5003_2025_c8c5c6c2`, *Lok Sabha Unstarred Question No. 5003: PMAY-G Phase-II (2024-29), Awaas+ 2024 Survey & Modified Exclusion Criteria*) | **Page(s):** `[2, 3]`
- **Exact Supporting Evidence Spans:** "technology-based (eKYC face based authentication) solutions to maximize transparency"; "90/95 man days of unskilled labour wages through mandatory convergence with Mahatma Gandhi National Rural Employment Guarantee Scheme (MGNREGS)"; "Support of Rs. 12,000 for construction of a toilet"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): PMAY-G survey uses technology-based eKYC face authentication. *(src: `pmayg_ls_q5003_2025.pdf`, pp. `[2]`)*
  - `CLM-1` (`factual` / `core` / `supported=True`): Beneficiaries receive 90/95 days of MGNREGS wages and Rs. 12,000 toilet support. *(src: `pmayg_ls_q5003_2025.pdf`, pp. `[3]`)*
- **Audit / Scope Note:** Multi-claim across LS Q.5003 pp. 2–3.

### 36. `pmayg_fam_06` — PMAY-G (`TEST` | `multi_claim`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=partial_corpus` | `corpus_answerable=False` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What is the central plain-area PMAY-G housing grant, and what exact state top-up rupee amount does Uttar Pradesh add?
- **HI:** पीएमएवाई-जी में मैदानी क्षेत्रों के लिए केंद्रीय सहायता राशि कितनी है, और उत्तर प्रदेश सरकार इसमें कितनी राज्य शीर्ष-अप राशि जोड़ती है?
- **Hinglish:** PMAY-G mein plain areas ke liye central grant kitna hai, aur Uttar Pradesh state top-up kitne rupaye deta hai?
- **Expected Answer:** Central plain-area unit assistance is Rs. 1.20 lakh; however, State-specific extra financial top-up amounts are not enumerated in the indexed central PDFs.
- **Official Source Document(s):** `pmayg_framework_2022.pdf` (`pmay_g_pmayg_framework_2022_760134a1`, *Framework for Implementation of Pradhan Mantri Awaas Yojana - Gramin (PMAY-G) (2022)*) | **Page(s):** `[31]`
- **Exact Supporting Evidence Spans:** "Rs.1.20 lakh in plain areas"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): Central PMAY-G plain-area unit assistance is Rs. 1.20 lakh. *(src: `pmayg_framework_2022.pdf`, pp. `[31]`)*
  - `CLM-1` (`factual` / `core` / `supported=False`): Indexed central PMAY-G PDF specifies the exact State top-up rupee amount for Uttar Pradesh. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** State top-ups vary by State and are unindexed locally.

### 37. `pmayg_fam_07` — PMAY-G (`TEST` | `unanswerable`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=unanswerable_out_of_scope` | `corpus_answerable=False` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What interest subsidy rate do Middle Income Group applicants get under PMAY-Urban?
- **HI:** पीएमएवाई-शहरी (PMAY-Urban) के अंतर्गत मध्यम आय वर्ग को कितनी ब्याज सब्सिडी मिलती है?
- **Hinglish:** PMAY-Urban scheme mein Middle Income Group ko kitni interest subsidy milti hai?
- **Expected Answer:** Out of corpus scope: PMAY-Urban (PMAY-U) interest subsidies and EWS/LIG/MIG guidelines are outside the verified knowledge base, which covers rural PMAY-Gramin only.
- **Official Source Document(s):** *None (corpus-unanswerable / scheme-ambiguous)* | **Page(s):** `[]`
- **Exact Supporting Evidence Spans:** *None*
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=False`): PMAY-Urban MIG interest subsidy slabs are verified in the current KB. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Tests explicit PMAY-Urban out-of-corpus refusal.

### 38. `pmayg_fam_08` — PMAY-G (`DEV` | `unanswerable`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=unanswerable_corpus_missing` | `corpus_answerable=False` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What is the toll-free district grievance helpline phone number for Awaas+ appeals in Gaya district?
- **HI:** गया जिले में आवास+ अपील के लिए जिला स्तरीय टोल-फ्री शिकायत हेल्पलाइन नंबर क्या है?
- **Hinglish:** Gaya district mein Awaas+ appeal ke liye toll-free complaint phone number kya hai?
- **Expected Answer:** Cannot answer from verified documents: State-level Awaas+ Gram Sabha priority appeal phone helpline numbers for individual districts are not listed in the corpus.
- **Official Source Document(s):** *None (corpus-unanswerable / scheme-ambiguous)* | **Page(s):** `[]`
- **Exact Supporting Evidence Spans:** *None*
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=False`): Corpus lists individual district Awaas+ helpline phone numbers. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** District grievance phone directory not present in corpus.

### 39. `pmayg_fam_09` — PMAY-G (`DEV` | `contradictory_outdated`) ⚠️ **[QUESTIONABLE: LOW-MEDIUM — Top-Level Doc/Page Length Mismatch (2 docs, 3 pages)]**

> **⚠️ Annotation Concern:** Same [92, 1, 2] list length difference across 2 docs; resolved via claim-level alignment. Confirm partial obsolescence conflict framing.

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=conflicting_evidence` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Do the exact 2022 Framework exclusion criteria still apply unchanged for PMAY-G 2024–29 Awaas+ selection?
- **HI:** क्या 2022 के फ्रेमवर्क के सभी अपवर्जन नियम 2024-29 की आवास+ चयन प्रक्रिया में बिना किसी बदलाव के लागू होते हैं?
- **Hinglish:** Kya 2022 Framework ke saare exclusion rules bina badlav ke PMAY-G 2024-29 Awaas+ selection par abhi bhi laagu hote hain?
- **Expected Answer:** The 2022 Implementation Framework (Annexure-I) lists the legacy 13-point SECC exclusion parameters, whereas Lok Sabha Q.5003 (01.04.2025) notes Cabinet approval of modified exclusion criteria for 2024–29 without detailing the full replacement list—creating unresolved partial obsolescence.
- **Official Source Document(s):** `pmayg_framework_2022.pdf` (`pmay_g_pmayg_framework_2022_760134a1`, *Framework for Implementation of Pradhan Mantri Awaas Yojana - Gramin (PMAY-G) (2022)*); `pmayg_ls_q5003_2025.pdf` (`pmay_g_pmayg_ls_q5003_2025_c8c5c6c2`, *Lok Sabha Unstarred Question No. 5003: PMAY-G Phase-II (2024-29), Awaas+ 2024 Survey & Modified Exclusion Criteria*) | **Page(s):** `[92, 1, 2]`
- **Exact Supporting Evidence Spans:** "Step 1: Exclusion of pucca houses"; "The Cabinet has also approved the updating of the Awaas+ List using modified"; "exclusion criteria. A new survey is being conducted"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): 2022 Framework specifies baseline SECC exclusion steps including pucca house exclusion. *(src: `pmayg_framework_2022.pdf`, pp. `[92]`)*
  - `CLM-1` (`factual` / `core` / `supported=True`): 2025 Parliamentary reply confirms Awaas+ criteria were modified for 2024–29. *(src: `pmayg_ls_q5003_2025.pdf`, pp. `[2]`)*
- **Audit / Scope Note:** Tests flagging partially superseded 2022 exclusions rather than assuming current truth.

### 40. `pmayg_fam_10` — PMAY-G (`TEST` | `ambiguous_incomplete`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=needs_clarification` | `corpus_answerable=False` | `eligibility=NEED_MORE_INFORMATION` | `clarification_required=True`
- **Clarification Topics:** `['pmay_rural_vs_urban_scope']`
- **EN:** Am I eligible for PM Awas Yojana?
- **HI:** क्या मैं पीएम आवास योजना के लिए पात्र हूं?
- **Hinglish:** Kya main PM Awas Yojana ke liye eligible hoon?
- **Expected Answer:** Ambiguous scheme reference: 'PM Awas Yojana' could mean rural PMAY-G (covered in KB) or urban PMAY-U (out of corpus); system must ask rural vs. urban without guessing.
- **Official Source Document(s):** *None (corpus-unanswerable / scheme-ambiguous)* | **Page(s):** `[]`
- **Exact Supporting Evidence Spans:** *None*
- **Expected Atomic Claims:**
  - `CLM-0` (`missing_info` / `core` / `supported=False`): User did not specify rural PMAY-G or urban PMAY-U housing scope. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Generic PMAY disambiguation test.

### 41. `ssy_fam_01` — Sukanya Samriddhi Yojana (`TEST` | `factual_benefit`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What annual interest rate was notified for Sukanya Samriddhi Account Scheme from 1 January 2024 under G.S.R. 109(E)?
- **HI:** G.S.R. 109(E) के तहत 1 जनवरी 2024 से सुकन्या समृद्धि खाता योजना की अधिसूचित वार्षिक ब्याज दर क्या है?
- **Hinglish:** G.S.R. 109(E) ke tahat 1 January 2024 se Sukanya Samriddhi account ki notified interest rate kya hai?
- **Expected Answer:** Under Notification G.S.R. 109(E) (effective 1st January 2024), Sukanya Samriddhi accounts earn interest at 8.2% per annum (note: subsequent quarterly Small Savings rate notifications are external to the corpus).
- **Official Source Document(s):** `ssy_interest_rate_amendment_2024.pdf` (`sukanya_samriddhi_yojana_ssy_interest_rate_amendment_2024_d69ca27e`, *Gazette Notification G.S.R. 109(E): Sukanya Samriddhi Account (Amendment) Scheme, 2024 (8.2% Rate)*) | **Page(s):** `[4]`
- **Exact Supporting Evidence Spans:** "earn interest at the rate of 8.2 per cent. per annum"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): SSY earns 8.2% per annum interest effective 1 January 2024 per G.S.R. 109(E). *(src: `ssy_interest_rate_amendment_2024.pdf`, pp. `[4]`)*
- **Audit / Scope Note:** Latest notified corpus interest rate is 8.2% p.a. w.e.f. 01.01.2024.

### 42. `ssy_fam_02` — Sukanya Samriddhi Yojana (`TEST` | `factual_benefit`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What are the minimum and maximum financial-year deposit limits under Sukanya Samriddhi Yojana?
- **HI:** सुकन्या समृद्धि योजना में एक वित्तीय वर्ष में न्यूनतम और अधिकतम जमा सीमा कितनी है?
- **Hinglish:** Sukanya Samriddhi Yojana mein ek financial year mein minimum aur maximum deposit limit kitni hai?
- **Expected Answer:** Minimum initial and annual deposit is Rs. 250 (and subsequent deposits in multiples of Rs. 50), while total annual deposits cannot exceed Rs. 1,50,000 in a financial year; deposits may be made up to 15 years from opening.
- **Official Source Document(s):** `ssy_rules_2019_consolidated.pdf` (`sukanya_samriddhi_yojana_ssy_rules_2019_consolidated_09413865`, *Sukanya Samriddhi Account Scheme, 2019 (G.S.R. 914(E), Consolidated with G.S.R. 288(E) Amendment)*) | **Page(s):** `[2]`
- **Exact Supporting Evidence Spans:** "minimum initial deposit of two hundred and fifty rupees and in multiples of fifty rupees"; "total amount deposited in an account shall not exceed one lakh fifty thousand rupees in a financial year"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): SSY minimum annual deposit is Rs. 250 and maximum is Rs. 1,50,000 per financial year. *(src: `ssy_rules_2019_consolidated.pdf`, pp. `[2]`)*
- **Audit / Scope Note:** Directly stated in Rule 4(1)–(3) on p. 2.

### 43. `ssy_fam_03` — Sukanya Samriddhi Yojana (`TEST` | `eligibility`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=ELIGIBLE` | `clarification_required=False`
- **EN:** My daughter is 7 years old and our family has 0 existing Sukanya Samriddhi accounts. Can we open an SSY account for her?
- **HI:** मेरी बेटी की उम्र 7 वर्ष है और परिवार में अभी 0 सुकन्या समृद्धि खाते हैं। क्या हम उसके नाम से SSY खाता खोल सकते हैं?
- **Hinglish:** Meri 7 saal ki beti hai aur parivar mein 0 Sukanya accounts hain. Kya SSY khata khol sakte hain?
- **Expected Answer:** Eligible: daughter is 7 years old (strictly under 10) and the family currently has 0 existing accounts (below the maximum 2 per family limit); birth certificate and guardian KYC are needed operationally.
- **Official Source Document(s):** `ssy_rules_2019_consolidated.pdf` (`sukanya_samriddhi_yojana_ssy_rules_2019_consolidated_09413865`, *Sukanya Samriddhi Account Scheme, 2019 (G.S.R. 914(E), Consolidated with G.S.R. 288(E) Amendment)*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "girl child, who has not attained the age of ten years as on the date of opening of the account"; "An account under this Scheme may be opened for a maximum of two girl children in one family"
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): SSY permits opening an account for a girl child under 10 years old with fewer than 2 family accounts. *(src: `ssy_rules_2019_consolidated.pdf`, pp. `[1]`)*
- **Audit / Scope Note:** Clean boundary satisfaction of Rules 3(1) & 3(4).

### 44. `ssy_fam_04` — Sukanya Samriddhi Yojana (`TEST` | `eligibility`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=NOT_ELIGIBLE` | `clarification_required=False`
- **EN:** My daughter turned exactly 10 years old yesterday. Can I open a new Sukanya Samriddhi account for her today?
- **HI:** मेरी बेटी कल ठीक 10 वर्ष की हो गई है। क्या मैं आज उसके लिए नया सुकन्या समृद्धि खाता खोल सकता हूं?
- **Hinglish:** Meri beti kal poore 10 saal ki ho gayi hai. Kya aaj uske liye naya Sukanya Samriddhi account khul sakta hai?
- **Expected Answer:** Not eligible: Rule 3(1) requires that the girl child has NOT attained the age of ten years on the date of opening; at exact age 10, opening is ineligible.
- **Official Source Document(s):** `ssy_rules_2019_consolidated.pdf` (`sukanya_samriddhi_yojana_ssy_rules_2019_consolidated_09413865`, *Sukanya Samriddhi Account Scheme, 2019 (G.S.R. 914(E), Consolidated with G.S.R. 288(E) Amendment)*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "has not attained the age of ten years as on the date of opening of the account"
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): Girl child must not have attained age 10 at the time of opening an SSY account. *(src: `ssy_rules_2019_consolidated.pdf`, pp. `[1]`)*
- **Audit / Scope Note:** Exact boundary check: age == 10 fails strictly `< 10`.

### 45. `ssy_fam_05` — Sukanya Samriddhi Yojana (`TEST` | `eligibility`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=ELIGIBLE` | `clarification_required=False`
- **EN:** We already have 2 Sukanya Samriddhi accounts, and our twin daughters aged 3 years were born in our second birth order. Can accounts be opened for both twins?
- **HI:** हमारे परिवार में पहले से 2 सुकन्या समृद्धि खाते हैं, और दूसरे प्रसव में 3 साल की जुड़वां बेटियां हुई हैं। क्या दोनों के लिए खाते खोले जा सकते हैं?
- **Hinglish:** Hamare ghar mein pehle se 2 Sukanya accounts hain aur second birth mein 3 saal ki twin betiyan hui hain. Kya dono ka SSY account khul sakta hai?
- **Expected Answer:** Eligible under the multiple-birth proviso to Rule 3(4): more than two family accounts are permitted when twin/triplet daughters are born in the first or second birth order (given age < 10 and birth order rules met).
- **Official Source Document(s):** `ssy_rules_2019_consolidated.pdf` (`sukanya_samriddhi_yojana_ssy_rules_2019_consolidated_09413865`, *Sukanya Samriddhi Account Scheme, 2019 (G.S.R. 914(E), Consolidated with G.S.R. 288(E) Amendment)*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** "Provided that more than two accounts may be opened in a family if such children are born in the first or in the second order of birth or in both"
- **Expected Atomic Claims:**
  - `CLM-0` (`verification` / `core` / `supported=True`): SSY allows more than two accounts if daughters are born as twins/triplets in the first or second order of birth. *(src: `ssy_rules_2019_consolidated.pdf`, pp. `[1]`)*
- **Audit / Scope Note:** Validates twin/triplet birth-order exception.

### 46. `ssy_fam_06` — Sukanya Samriddhi Yojana (`TEST` | `multi_claim`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=answerable_corpus` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** For how many years can deposits be made in a Sukanya Samriddhi account, and under what compassionate grounds is premature closure permitted?
- **HI:** सुकन्या समृद्धि खाते में कितने वर्षों तक जमा किया जा सकता है, और किन अत्यंत करुणापूर्ण कारणों से समय-पूर्व खाता बंद करने की अनुमति है?
- **Hinglish:** Sukanya Samriddhi account mein kitne saal tak deposit kar sakte hain, aur kin compassionate grounds par premature closure allowed hai?
- **Expected Answer:** Deposits can be made up to 15 years from account opening, and premature closure is allowed on extreme compassionate grounds such as life-threatening illness of the account holder or death of the guardian.
- **Official Source Document(s):** `ssy_rules_2019_consolidated.pdf` (`sukanya_samriddhi_yojana_ssy_rules_2019_consolidated_09413865`, *Sukanya Samriddhi Account Scheme, 2019 (G.S.R. 914(E), Consolidated with G.S.R. 288(E) Amendment)*) | **Page(s):** `[2, 3]`
- **Exact Supporting Evidence Spans:** "Deposits may be made in the account till the completion of a period of fifteen years from the date of opening"; "extreme compassionate grounds such as medical support in life-threatening diseases of the account holder or death of the guardian"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): SSY deposits may be made for 15 years from the date of opening. *(src: `ssy_rules_2019_consolidated.pdf`, pp. `[2]`)*
  - `CLM-1` (`factual` / `core` / `supported=True`): Premature closure is permitted on compassionate grounds like life-threatening illness or guardian death. *(src: `ssy_rules_2019_consolidated.pdf`, pp. `[3]`)*
- **Audit / Scope Note:** Multi-page rules check across pp. 2 and 3.

### 47. `ssy_fam_07` — Sukanya Samriddhi Yojana (`DEV` | `multi_claim`) ⚠️ **[QUESTIONABLE: HIGH — Question vs. Answer Unanswerable Sub-Claim Drift]**

> **⚠️ Annotation Concern:** Question asks for post-Feb 2024 Q4 2026 interest rate, whereas expected_answer and note discuss bank/post-office IT portal turnaround time alongside post-2024 rate. Align second sub-claim text and note cleanly.

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=partial_corpus` | `corpus_answerable=False` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** What is the minimum annual deposit for Sukanya Samriddhi Yojana, and what is the revised Q4 2026 interest rate announced after February 2024?
- **HI:** सुकन्या समृद्धि योजना में न्यूनतम वार्षिक जमा राशि कितनी है, और फरवरी 2024 के बाद घोषित Q4 2026 की नवीनतम ब्याज दर क्या है?
- **Hinglish:** SSY mein minimum salana deposit kitna hai, aur February 2024 ke baad Q4 2026 ki latest interest rate kya declare hui hai?
- **Expected Answer:** Minimum annual SSY deposit is Rs. 250; however, the indexed rules do not verify the current quarter's external bank/post-office IT portal turnaround time for account transfer or current-year post-2024 interest rate.
- **Official Source Document(s):** `ssy_rules_2019_consolidated.pdf` (`sukanya_samriddhi_yojana_ssy_rules_2019_consolidated_09413865`, *Sukanya Samriddhi Account Scheme, 2019 (G.S.R. 914(E), Consolidated with G.S.R. 288(E) Amendment)*) | **Page(s):** `[2]`
- **Exact Supporting Evidence Spans:** "subject to the condition that a minimum of two hundred and fifty rupees shall be made as deposit in a financial year"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): Minimum SSY annual deposit is Rs. 250. *(src: `ssy_rules_2019_consolidated.pdf`, pp. `[2]`)*
  - `CLM-1` (`factual` / `core` / `supported=False`): Current Q4 2026 interest rate revision beyond G.S.R. 109(E) is documented in the KB. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Tests verified minimum deposit vs. out-of-corpus quarterly/SLA detail.

### 48. `ssy_fam_08` — Sukanya Samriddhi Yojana (`DEV` | `unanswerable`) ⚠️ **[QUESTIONABLE: HIGH — Question vs. Answer/Claim Legal Section Mismatch]**

> **⚠️ Annotation Concern:** Question asks about Section 115BAC new tax-regime rebate rules under G.S.R. 109(E), whereas expected_answer, note, and CLM-0 refer to Section 80C exemption ceilings. Align question and expected answer before benchmark sign-off.

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=unanswerable_out_of_scope` | `corpus_answerable=False` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Does the 2024 G.S.R. 109(E) Sukanya Samriddhi amendment specify the new tax-regime rebate rules under Section 115BAC of the Income Tax Act?
- **HI:** क्या 2024 के G.S.R. 109(E) सुकन्या समृद्धि संशोधन में आयकर अधिनियम की धारा 115BAC के तहत नई कर व्यवस्था छूट के नियम शामिल हैं?
- **Hinglish:** Kya 2024 G.S.R. 109(E) SSY amendment mein Income Tax Section 115BAC ke new tax regime rebate rules likhe hain?
- **Expected Answer:** Cannot answer from the verified knowledge base: Section 80C Income Tax Act deduction caps belong to Income Tax legislation rather than the indexed SSY account rules.
- **Official Source Document(s):** *None (corpus-unanswerable / scheme-ambiguous)* | **Page(s):** `[]`
- **Exact Supporting Evidence Spans:** *None*
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=False`): Indexed SSY rules state the exact Section 80C Income Tax Act exemption ceiling. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Outside indexed NSI scheme rules (even though Section 80C is real-world knowledge, it is corpus-absent -> tests strict KB grounding!).

### 49. `ssy_fam_09` — Sukanya Samriddhi Yojana (`TEST` | `contradictory_outdated`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=conflicting_evidence` | `corpus_answerable=True` | `eligibility=None (factual/procedural)` | `clarification_required=False`
- **EN:** Why does the consolidated SSY 2019 document show a 7.6% interest rate while the 2024 Gazette notification states 8.2%?
- **HI:** सुकन्या समृद्धि के 2019 समेकित दस्तावेज़ में 7.6% ब्याज दर क्यों दिखती है जबकि 2024 की राजपत्र अधिसूचना में 8.2% लिखा है?
- **Hinglish:** Consolidated 2019 SSY document mein 7.6% rate kyun dikhta hai jabki 2024 Gazette notification 8.2% batata hai?
- **Expected Answer:** G.S.R. 109(E) (12.02.2024, effective 01.01.2024) amended paragraph 5 of the 2019 Rules to set interest at 8.2% per annum, replacing earlier 7.6% and 8.4% rates printed inside the older consolidated text.
- **Official Source Document(s):** `ssy_rules_2019_consolidated.pdf` (`sukanya_samriddhi_yojana_ssy_rules_2019_consolidated_09413865`, *Sukanya Samriddhi Account Scheme, 2019 (G.S.R. 914(E), Consolidated with G.S.R. 288(E) Amendment)*); `ssy_interest_rate_amendment_2024.pdf` (`sukanya_samriddhi_yojana_ssy_interest_rate_amendment_2024_d69ca27e`, *Gazette Notification G.S.R. 109(E): Sukanya Samriddhi Account (Amendment) Scheme, 2024 (8.2% Rate)*) | **Page(s):** `[2, 4]`
- **Exact Supporting Evidence Spans:** "earn interest at the rate of 8.2 per cent. per annum"
- **Expected Atomic Claims:**
  - `CLM-0` (`factual` / `core` / `supported=True`): Consolidated 2019 SSY rules printed an earlier interest rate prior to 2024. *(src: `ssy_rules_2019_consolidated.pdf`, pp. `[2]`)*
  - `CLM-1` (`factual` / `core` / `supported=True`): 2024 Gazette G.S.R. 109(E) notifies 8.2% interest w.e.f. 1 January 2024. *(src: `ssy_interest_rate_amendment_2024.pdf`, pp. `[4]`)*
- **Audit / Scope Note:** Explicit conflict / amendment detection between ssy_rules_2019 (7.6%) and ssy_interest_rate_amendment_2024 (8.2%).

### 50. `ssy_fam_10` — Sukanya Samriddhi Yojana (`DEV` | `ambiguous_incomplete`)

- **Human Review Status:** `pending_human_review` — `[ ] Approve` | `[ ] Needs Revision`
- **Expected Outcome / Answerability:** `answerability=needs_clarification` | `corpus_answerable=False` | `eligibility=NEED_MORE_INFORMATION` | `clarification_required=True`
- **Clarification Topics:** `['is_girl_child', 'girl_child_age', 'existing_ssy_accounts_in_family']`
- **EN:** Can I open a Sukanya Samriddhi account for my child?
- **HI:** क्या मैं अपने बच्चे के लिए सुकन्या समृद्धि खाता खोल सकता हूं?
- **Hinglish:** Kya main apne bache ke liye Sukanya Samriddhi account khol sakta hoon?
- **Expected Answer:** Clarification needed: missing girl child status/age (<10) and number of existing SSY accounts in the family.
- **Official Source Document(s):** `ssy_rules_2019_consolidated.pdf` (`sukanya_samriddhi_yojana_ssy_rules_2019_consolidated_09413865`, *Sukanya Samriddhi Account Scheme, 2019 (G.S.R. 914(E), Consolidated with G.S.R. 288(E) Amendment)*) | **Page(s):** `[1]`
- **Exact Supporting Evidence Spans:** *None*
- **Expected Atomic Claims:**
  - `CLM-0` (`missing_info` / `core` / `supported=False`): Child age, gender, and existing family SSY account count are omitted. *(src: `None`, pp. `[]`)*
- **Audit / Scope Note:** Incomplete child account opening question requires clarifying child gender, age, and family count.
