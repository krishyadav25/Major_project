"""Integration tests wiring real HybridRetriever with ReasoningPipeline.

Combines real BM25Retriever, real ChromaDenseRetriever (in-memory EphemeralClient),
FakeDeterministicEmbedder, and HTTP MockTransport-backed OllamaClient across
end-to-end multilingual, targeted re-retrieval, conflict, and failure flows.
"""

import json
import uuid

import httpx
from app.ingestion.models import ChunkMetadata, TextChunk
from app.reasoning import (
    UNRESOLVED_PMAY_SCHEME,
    ClaimStatus,
    OllamaClient,
    OverallSufficiency,
    ReasoningPipeline,
    ReasoningResult,
    canonicalize_scheme_name,
)
from app.retrieval.dense import ChromaDenseRetriever
from app.retrieval.embeddings import FakeDeterministicEmbedder
from app.retrieval.pipeline import HybridRetriever
from app.retrieval.sparse import BM25Retriever


def _make_text_chunk(
    chunk_id: str,
    doc_id: str,
    filename: str,
    page_number: int,
    chunk_index: int,
    text: str,
    scheme_name: str,
) -> TextChunk:
    return TextChunk(
        text=text,
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            doc_id=doc_id,
            filename=filename,
            page_number=page_number,
            chunk_index=chunk_index,
            char_count=len(text),
            scheme_name=scheme_name,
        ),
    )


def _build_real_hybrid_retriever(chunks: list[TextChunk]) -> HybridRetriever:
    collection = f"integration_reasoning_{uuid.uuid4().hex[:10]}"
    dense = ChromaDenseRetriever(
        embedder=FakeDeterministicEmbedder(dimension=64),
        collection_name=collection,
    )
    sparse = BM25Retriever()
    retriever = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)
    retriever.index_chunks(chunks)
    return retriever


def test_real_hybrid_retriever_multiclaim_hinglish_end_to_end():
    chunks = [
        _make_text_chunk(
            chunk_id="synth_farm::chunk::0000",
            doc_id="synth_farm",
            filename="synth_farm_guidelines.pdf",
            page_number=2,
            chunk_index=0,
            text=(
                "Synthetic Farm Support Yojana grants ₹6,000 per year directly to "
                "smallholders cultivating up to 2 hectares of land."
            ),
            scheme_name="Farm-Support",
        ),
        _make_text_chunk(
            chunk_id="synth_farm::chunk::0001",
            doc_id="synth_farm",
            filename="synth_farm_guidelines.pdf",
            page_number=5,
            chunk_index=1,
            text=(
                "Applicants paying income tax in the preceding assessment year are "
                "excluded from Synthetic Farm Support Yojana."
            ),
            scheme_name="Farm-Support",
        ),
    ]
    retriever = _build_real_hybrid_retriever(chunks)

    def _http_dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        system = body.get("system", "").lower()
        prompt = body.get("prompt", "")

        if "claim decomposition" in system:
            payload = {
                "language": "hinglish",
                "claims": [
                    {
                        "claim_type": "factual",
                        "importance": "core",
                        "text": "Synthetic Farm Support grants ₹6,000 per year.",
                        "original_text": "Synthetic Farm Support yojana me ₹6,000 saal ke milte hain.",
                        "search_query": "Farm Support grants ₹6,000 per year",
                        "scheme_name": "Farm-Support",
                        "source_phrase": "kitne paise milte hain",
                    },
                    {
                        "claim_type": "verification",
                        "importance": "core",
                        "text": "Beneficiary cultivable land must not exceed 2 hectares.",
                        "original_text": "Zameen 2 hectare tak honi chahiye.",
                        "search_query": "cultivating up to 2 hectares of land",
                        "scheme_name": "Farm-Support",
                        "source_phrase": "eligible",
                    },
                    {
                        "claim_type": "missing_info",
                        "importance": "core",
                        "text": "Applicant landholding size and tax status are not stated.",
                        "original_text": "Aavedak ki zameen aur tax status nahi bataya gaya hai.",
                        "search_query": None,
                        "scheme_name": "Farm-Support",
                        "source_phrase": "mai eligible hu",
                    },
                ],
            }
        elif "evidence verification" in system:
            claim_text = (
                prompt.split("<<<CLAIM_TEXT>>>")[1].split("<<<END_CLAIM_TEXT>>>")[0].strip()
            )
            passage = (
                prompt.split("<<<UNTRUSTED_DOCUMENT_PASSAGE>>>")[1]
                .split("<<<END_UNTRUSTED_DOCUMENT_PASSAGE>>>")[0]
                .strip()
            )
            if "₹6,000" in claim_text and "grants ₹6,000 per year" in passage:
                payload = {
                    "label": "supports",
                    "confidence": 0.95,
                    "cited_span": "grants ₹6,000 per year",
                    "reasoning": "Passage directly specifies ₹6,000 annual support.",
                }
            elif "2 hectares" in claim_text and "cultivating up to 2 hectares of land" in passage:
                payload = {
                    "label": "supports",
                    "confidence": 0.91,
                    "cited_span": "cultivating up to 2 hectares of land",
                    "reasoning": "Passage specifies the 2 hectare cultivable land limit.",
                }
            else:
                payload = {
                    "label": "neutral",
                    "confidence": 0.75,
                    "cited_span": "",
                    "reasoning": "Passage addresses another rule.",
                }
        else:
            payload = {"reformulated_query": "Synthetic Farm Support financial benefit"}

        return httpx.Response(
            200,
            json={"model": "qwen2.5:7b-instruct", "response": json.dumps(payload), "done": True},
        )

    with OllamaClient(transport=httpx.MockTransport(_http_dispatch)) as ollama:
        pipeline = ReasoningPipeline(
            hybrid_retriever=retriever,
            llm_client=ollama,
            top_k=2,
        )
        result = pipeline.reason(
            "Farm-Support yojana me kitne paise milte hain aur kya mai eligible hu?"
        )

    assert isinstance(result, ReasoningResult)
    assert result.language == "hinglish"
    assert result.gate_decision.overall == OverallSufficiency.SUFFICIENT
    assert result.gate_decision.covered_count == 2
    assert result.total_retrieval_rounds == 1
    assert result.total_retrieval_calls == 2  # MISSING_INFO never triggered retrieval
    assert len(result.missing_info_claims) == 1
    assert result.unverified_claims == []
    assert result.all_citations == ["[Farm-Support] synth_farm_guidelines.pdf (Page 2)"]
    assert result.validation_passed is True


def test_real_hybrid_retriever_targeted_reretrieval_and_conflict():
    chunks = [
        _make_text_chunk(
            chunk_id="housing_a::chunk::0000",
            doc_id="housing_a",
            filename="housing_circular_2022.pdf",
            page_number=1,
            chunk_index=0,
            text="Construction grant amount is ₹1,20,000 per year for approved houses.",
            scheme_name="Housing-Aid",
        ),
        _make_text_chunk(
            chunk_id="housing_b::chunk::0000",
            doc_id="housing_b",
            filename="housing_circular_2025.pdf",
            page_number=3,
            chunk_index=0,
            text="Construction grant amount is ₹1,50,000 per year for approved houses.",
            scheme_name="Housing-Aid",
        ),
        _make_text_chunk(
            chunk_id="housing_portal_1::chunk::0000",
            doc_id="housing_portal_1",
            filename="housing_portal_faq.pdf",
            page_number=2,
            chunk_index=0,
            text="Online application portal website helpdesk operates Monday through Friday.",
            scheme_name="Housing-Aid",
        ),
        _make_text_chunk(
            chunk_id="housing_portal_2::chunk::0000",
            doc_id="housing_portal_2",
            filename="housing_portal_guide.pdf",
            page_number=6,
            chunk_index=0,
            text="Portal login website helpdesk assistance handles digital portal tickets.",
            scheme_name="Housing-Aid",
        ),
        _make_text_chunk(
            chunk_id="housing_age::chunk::0000",
            doc_id="housing_age",
            filename="housing_eligibility.pdf",
            page_number=4,
            chunk_index=0,
            text="Minimum applicant registration age requirement is 18 years.",
            scheme_name="Housing-Aid",
        ),
    ]
    retriever = _build_real_hybrid_retriever(chunks)

    def _http_dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        system = body.get("system", "").lower()
        prompt = body.get("prompt", "")

        if "claim decomposition" in system:
            payload = {
                "language": "en",
                "claims": [
                    {
                        "claim_type": "factual",
                        "importance": "core",
                        "text": "Housing Aid provides construction financial grant.",
                        "original_text": "Housing Aid provides construction financial grant.",
                        "search_query": "Construction grant amount per year approved houses",
                        "scheme_name": "Housing-Aid",
                        "source_phrase": "financial grant",
                    },
                    {
                        "claim_type": "verification",
                        "importance": "core",
                        "text": "Minimum beneficiary age is 18 years.",
                        "original_text": "Minimum beneficiary age is 18 years.",
                        "search_query": "Online portal website helpdesk",
                        "scheme_name": "Housing-Aid",
                        "source_phrase": "age limit",
                    },
                ],
            }
        elif "reformulation" in system:
            payload = {
                "reformulated_query": "Minimum applicant registration age requirement 18 years"
            }
        else:
            claim_text = (
                prompt.split("<<<CLAIM_TEXT>>>")[1].split("<<<END_CLAIM_TEXT>>>")[0].strip()
            )
            passage = (
                prompt.split("<<<UNTRUSTED_DOCUMENT_PASSAGE>>>")[1]
                .split("<<<END_UNTRUSTED_DOCUMENT_PASSAGE>>>")[0]
                .strip()
            )
            if "financial grant" in claim_text and "₹1,20,000" in passage:
                payload = {
                    "label": "supports",
                    "confidence": 0.9,
                    "cited_span": "Construction grant amount is ₹1,20,000 per year",
                    "reasoning": "States ₹1,20,000 grant.",
                }
            elif "financial grant" in claim_text and "₹1,50,000" in passage:
                payload = {
                    "label": "supports",
                    "confidence": 0.9,
                    "cited_span": "Construction grant amount is ₹1,50,000 per year",
                    "reasoning": "States ₹1,50,000 grant.",
                }
            elif "18 years" in claim_text and "18 years" in passage:
                payload = {
                    "label": "supports",
                    "confidence": 0.93,
                    "cited_span": "Minimum applicant registration age requirement is 18 years.",
                    "reasoning": "Directly confirms age requirement.",
                }
            else:
                payload = {
                    "label": "neutral",
                    "confidence": 0.65,
                    "cited_span": "",
                    "reasoning": "Does not confirm the target claim.",
                }

        return httpx.Response(
            200,
            json={"model": "qwen2.5:7b-instruct", "response": json.dumps(payload), "done": True},
        )

    with OllamaClient(transport=httpx.MockTransport(_http_dispatch)) as ollama:
        pipeline = ReasoningPipeline(
            hybrid_retriever=retriever,
            llm_client=ollama,
            top_k=2,
        )
        result = pipeline.reason("What is the Housing-Aid financial grant and age limit?")

    assert result.total_retrieval_rounds == 2
    assert result.gate_decision.per_claim[0].status == ClaimStatus.CONFLICT
    assert result.gate_decision.per_claim[1].status == ClaimStatus.COVERED
    assert result.gate_decision.overall == OverallSufficiency.CONFLICT
    assert len(result.conflicts) == 1
    assert "[Housing-Aid] housing_circular_2022.pdf (Page 1)" in result.all_citations
    assert "[Housing-Aid] housing_circular_2025.pdf (Page 3)" in result.all_citations
    assert "[Housing-Aid] housing_eligibility.pdf (Page 4)" in result.all_citations


def test_real_hybrid_retriever_graceful_abstention_on_ollama_http_503():
    chunks = [
        _make_text_chunk(
            chunk_id="s::chunk::0000",
            doc_id="s",
            filename="s.pdf",
            page_number=1,
            chunk_index=0,
            text="Sample passage.",
            scheme_name="Scheme-S",
        )
    ]
    retriever = _build_real_hybrid_retriever(chunks)

    def _down_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    with OllamaClient(transport=httpx.MockTransport(_down_handler)) as ollama:
        pipeline = ReasoningPipeline(hybrid_retriever=retriever, llm_client=ollama)
        result = pipeline.reason("What is Scheme-S?")

    assert result.gate_decision.overall == OverallSufficiency.INSUFFICIENT
    assert result.total_retrieval_rounds == 0
    assert result.total_retrieval_calls == 0
    assert result.validation_passed is False


def test_real_hybrid_retriever_scheme_aliases_end_to_end():
    """Verify real HybridRetriever filters accurately across canonical aliases of 5 schemes."""
    chunks = [
        _make_text_chunk(
            chunk_id="kisan::chunk::0000",
            doc_id="kisan",
            filename="kisan_synth.pdf",
            page_number=1,
            chunk_index=0,
            text="Synthetic Test Scheme Kisan grants ₹6,000 yearly installment payout.",
            scheme_name="PM-Kisan",
        ),
        _make_text_chunk(
            chunk_id="pmjay::chunk::0000",
            doc_id="pmjay",
            filename="pmjay_synth.pdf",
            page_number=1,
            chunk_index=0,
            text="Synthetic Test Health Cover provides ₹5,00,000 yearly family hospitalization aid.",
            scheme_name="Ayushman Bharat",
        ),
        _make_text_chunk(
            chunk_id="mudra::chunk::0000",
            doc_id="mudra",
            filename="mudra_synth.pdf",
            page_number=1,
            chunk_index=0,
            text="Synthetic Test Microenterprise Loan grants collateral-free small credit.",
            scheme_name="PM Mudra Yojana",
        ),
        _make_text_chunk(
            chunk_id="pmayg::chunk::0000",
            doc_id="pmayg",
            filename="pmayg_synth.pdf",
            page_number=1,
            chunk_index=0,
            text="Synthetic Test Housing Support provides ₹1,20,000 rural house construction grant.",
            scheme_name="PMAY-G",
        ),
        _make_text_chunk(
            chunk_id="ssy::chunk::0000",
            doc_id="ssy",
            filename="ssy_synth.pdf",
            page_number=1,
            chunk_index=0,
            text="Synthetic Test Girl Child Savings Account offers sovereign tax-exempt return.",
            scheme_name="Sukanya Samriddhi Yojana",
        ),
    ]
    retriever = _build_real_hybrid_retriever(chunks)

    def _alias_dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        system = body.get("system", "").lower()
        prompt = body.get("prompt", "")
        if "claim decomposition" in system:
            payload = {
                "language": "en",
                "claims": [
                    {
                        "claim_type": "factual",
                        "importance": "core",
                        "text": "Kisan synthetic payout is ₹6,000 yearly.",
                        "original_text": "Kisan synthetic payout is ₹6,000 yearly.",
                        "search_query": "yearly installment payout ₹6,000",
                        "scheme_name": "Pradhan Mantri Kisan Samman Nidhi",
                        "source_phrase": "Pradhan Mantri Kisan Samman Nidhi",
                    },
                    {
                        "claim_type": "factual",
                        "importance": "core",
                        "text": "Health cover is ₹5,00,000 yearly.",
                        "original_text": "Health cover is ₹5,00,000 yearly.",
                        "search_query": "family hospitalization aid ₹5,00,000",
                        "scheme_name": "AB PM-JAY",
                        "source_phrase": "AB PM-JAY",
                    },
                ],
            }
        elif "evidence verification" in system:
            passage = (
                prompt.split("<<<UNTRUSTED_DOCUMENT_PASSAGE>>>")[1]
                .split("<<<END_UNTRUSTED_DOCUMENT_PASSAGE>>>")[0]
                .strip()
            )
            if "₹6,000" in passage:
                payload = {
                    "label": "supports",
                    "confidence": 0.94,
                    "cited_span": "grants ₹6,000 yearly installment payout",
                    "reasoning": "Matches Kisan payout passage.",
                }
            elif "₹5,00,000" in passage:
                payload = {
                    "label": "supports",
                    "confidence": 0.93,
                    "cited_span": "provides ₹5,00,000 yearly family hospitalization aid",
                    "reasoning": "Matches health cover passage.",
                }
            else:
                payload = {
                    "label": "neutral",
                    "confidence": 0.5,
                    "cited_span": "",
                    "reasoning": "Other passage.",
                }
        else:
            payload = {"reformulated_query": "yearly installment payout"}

        return httpx.Response(
            200,
            json={"model": "qwen2.5:7b-instruct", "response": json.dumps(payload), "done": True},
        )

    with OllamaClient(transport=httpx.MockTransport(_alias_dispatch)) as ollama:
        pipeline = ReasoningPipeline(hybrid_retriever=retriever, llm_client=ollama, top_k=2)
        result = pipeline.reason(
            "What benefits do Pradhan Mantri Kisan Samman Nidhi and AB PM-JAY offer?"
        )

    assert result.gate_decision.overall == OverallSufficiency.SUFFICIENT
    # Aliases preserved on Claim objects while HybridRetriever matched canonical chunks:
    assert result.decomposition.claims[0].scheme_name == "Pradhan Mantri Kisan Samman Nidhi"
    assert result.decomposition.claims[1].scheme_name == "AB PM-JAY"
    assert result.all_citations == [
        "[Ayushman Bharat] pmjay_synth.pdf (Page 1)",
        "[PM-Kisan] kisan_synth.pdf (Page 1)",
    ]


def test_real_hybrid_retriever_pmay_rural_urban_and_ambiguous():
    """Verify real HybridRetriever isolates PMAY-G vs PMAY-U and keeps generic PMAY unfiltered."""
    chunks = [
        _make_text_chunk(
            chunk_id="pmayg::chunk::0000",
            doc_id="pmayg",
            filename="pmayg_synth.pdf",
            page_number=1,
            chunk_index=0,
            text="Synthetic PMAY-G rural housing aid grants ₹1,20,000 for rural pucca homes.",
            scheme_name="PMAY-G",
        ),
        _make_text_chunk(
            chunk_id="pmayu::chunk::0000",
            doc_id="pmayu",
            filename="pmayu_synth.pdf",
            page_number=1,
            chunk_index=0,
            text="Synthetic PMAY-U urban housing mission provides EWS/LIG urban interest subsidy.",
            scheme_name="PMAY-U",
        ),
    ]
    retriever = _build_real_hybrid_retriever(chunks)

    def _pmay_dispatch(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        system = body.get("system", "").lower()
        prompt = body.get("prompt", "")
        if "claim decomposition" in system:
            if "gramin" in prompt.lower():
                claims = [
                    {
                        "claim_type": "factual",
                        "importance": "core",
                        "text": "PMAY-G rural housing aid grants ₹1,20,000.",
                        "original_text": "PMAY-G rural housing aid grants ₹1,20,000.",
                        "search_query": "housing aid rural pucca homes ₹1,20,000",
                        "scheme_name": "PM Awas Yojana Gramin",
                        "source_phrase": "PM Awas Yojana Gramin",
                    }
                ]
            elif "urban" in prompt.lower():
                claims = [
                    {
                        "claim_type": "factual",
                        "importance": "core",
                        "text": "PMAY-U urban mission offers urban interest subsidy.",
                        "original_text": "PMAY-U urban mission offers urban interest subsidy.",
                        "search_query": "urban housing interest subsidy EWS",
                        "scheme_name": "PMAY-Urban",
                        "source_phrase": "PMAY-Urban",
                    }
                ]
            else:
                claims = [
                    {
                        "claim_type": "factual",
                        "importance": "core",
                        "text": "PM Awas Yojana provides housing subsidy support.",
                        "original_text": "PM Awas Yojana provides housing subsidy support.",
                        "search_query": "housing aid subsidy",
                        "scheme_name": "PM Awas Yojana",
                        "source_phrase": "PM Awas Yojana",
                    }
                ]
            payload: dict[str, object] = {"language": "en", "claims": claims}
        elif "evidence verification" in system:
            passage = (
                prompt.split("<<<UNTRUSTED_DOCUMENT_PASSAGE>>>")[1]
                .split("<<<END_UNTRUSTED_DOCUMENT_PASSAGE>>>")[0]
                .strip()
            )
            claim_text = (
                prompt.split("<<<CLAIM_TEXT>>>")[1].split("<<<END_CLAIM_TEXT>>>")[0].strip()
            )
            if "rural" in claim_text.lower() and "₹1,20,000" in passage:
                payload = {
                    "label": "supports",
                    "confidence": 0.95,
                    "cited_span": "grants ₹1,20,000 for rural pucca homes",
                    "reasoning": "Confirms PMAY-G amount.",
                }
            elif "urban" in claim_text.lower() and "interest subsidy" in passage:
                payload = {
                    "label": "supports",
                    "confidence": 0.94,
                    "cited_span": "provides EWS/LIG urban interest subsidy",
                    "reasoning": "Confirms PMAY-U subsidy.",
                }
            else:
                payload = {
                    "label": "neutral",
                    "confidence": 0.6,
                    "cited_span": "",
                    "reasoning": "Rural vs urban specification required before concluding.",
                }
        else:
            payload = {"reformulated_query": "housing aid subsidy rural urban"}

        return httpx.Response(
            200,
            json={"model": "qwen2.5:7b-instruct", "response": json.dumps(payload), "done": True},
        )

    with OllamaClient(transport=httpx.MockTransport(_pmay_dispatch)) as ollama:
        pipeline = ReasoningPipeline(hybrid_retriever=retriever, llm_client=ollama, top_k=2)

        res_rural = pipeline.reason("What is the PM Awas Yojana Gramin assistance?")
        assert res_rural.gate_decision.overall == OverallSufficiency.SUFFICIENT
        assert res_rural.all_citations == ["[PMAY-G] pmayg_synth.pdf (Page 1)"]
        assert list(res_rural.chunk_store.keys()) == ["pmayg::chunk::0000"]

        res_urban = pipeline.reason("What is the PMAY-Urban subsidy?")
        assert res_urban.gate_decision.overall == OverallSufficiency.SUFFICIENT
        assert res_urban.all_citations == ["[PMAY-U] pmayu_synth.pdf (Page 1)"]
        assert list(res_urban.chunk_store.keys()) == ["pmayu::chunk::0000"]

        res_generic = pipeline.reason("What does PM Awas Yojana provide?")
        assert res_generic.decomposition.claims[0].scheme_name == "PM Awas Yojana"
        assert (
            canonicalize_scheme_name(res_generic.decomposition.claims[0].scheme_name)
            == UNRESOLVED_PMAY_SCHEME
        )
        # Generic query stayed unfiltered and retrieved both rural & urban chunks without guessing!
        assert set(res_generic.chunk_store.keys()) == {"pmayg::chunk::0000", "pmayu::chunk::0000"}
        assert res_generic.total_retrieval_rounds == 2
