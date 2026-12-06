"""Backend runtime lifecycle, concurrency limiting, and orchestration service."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from app.core.config import Settings, get_settings
from app.core.schemes import UNRESOLVED_PMAY_SCHEME
from app.dialogue import ConversationOrchestrator, DialogueManager, SessionStore
from app.eligibility import DeterministicEligibilityEngine, load_eligibility_catalog
from app.generation import (
    ChatResponse,
    GroundedAnswerGenerator,
    build_chat_response,
)
from app.ingestion.manifest import CorpusManifest, load_corpus_manifest
from app.reasoning import OllamaClient, OllamaClientError, ReasoningPipeline
from app.retrieval.dense import ChromaDenseRetriever
from app.retrieval.embeddings import BGEEmbedder
from app.retrieval.pipeline import HybridRetriever
from app.retrieval.sparse import BM25Retriever
from app.understanding import QueryIntent, QueryUnderstander

logger = logging.getLogger(__name__)


class KnowledgeBaseUnavailableError(RuntimeError):
    """Raised when persistent ChromaDB/BM25 indexes are unavailable for retrieval."""


class InferenceOverloadError(RuntimeError):
    """Raised when max concurrent inference capacity times out."""


class BackendRuntime:
    """Manages shared singletons, lazy KB loading, concurrency guards, and cleanup."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        orchestrator: ConversationOrchestrator | None = None,
        generator: GroundedAnswerGenerator | None = None,
        manifest: CorpusManifest | None = None,
        reasoning_ollama_client: OllamaClient | None = None,
        generation_ollama_client: OllamaClient | None = None,
        ollama_probe: Callable[[], bool] | None = None,
        eager_load_kb: bool = False,
        disable_kb_autoload: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.eager_load_kb = eager_load_kb
        self.disable_kb_autoload = disable_kb_autoload
        self._ollama_probe = ollama_probe

        manifest_path = Path(self.settings.corpus_manifest_path)
        if manifest is not None:
            self.manifest: CorpusManifest | None = manifest
        elif manifest_path.is_file():
            self.manifest = load_corpus_manifest(manifest_path)
        else:
            self.manifest = None

        self.session_store = SessionStore(ttl_seconds=self.settings.session_ttl_seconds)
        self.dialogue_manager = DialogueManager(
            session_store=self.session_store,
            ttl_seconds=self.settings.session_ttl_seconds,
        )
        self.eligibility_engine = DeterministicEligibilityEngine()
        self.understander = QueryUnderstander()

        self._reasoning_client = reasoning_ollama_client
        self._generation_client = generation_ollama_client
        self._hybrid_retriever: HybridRetriever | None = None
        self._embedder: BGEEmbedder | None = None
        self._kb_init_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._semaphores_by_loop: dict[int, asyncio.Semaphore] = {}

        self.active_inferences = 0
        self.peak_concurrent_inferences = 0

        if orchestrator is not None:
            self.orchestrator = orchestrator
            self.session_store = orchestrator.dialogue_manager.store
            self.dialogue_manager = orchestrator.dialogue_manager
        else:
            self.orchestrator = ConversationOrchestrator(
                understander=self.understander,
                dialogue_manager=self.dialogue_manager,
                eligibility_engine=self.eligibility_engine,
                reasoning_pipeline=None,
            )

        if generator is not None:
            self.generator = generator
        else:
            if self._generation_client is None and not disable_kb_autoload:
                self._generation_client = OllamaClient(
                    model_name=self.settings.generation_model,
                    base_url=self.settings.ollama_base_url,
                    timeout_seconds=self.settings.ollama_timeout_seconds,
                    temperature=0.0,
                    num_ctx=self.settings.ollama_num_ctx,
                    num_predict=self.settings.ollama_num_predict,
                )
            self.generator = GroundedAnswerGenerator(
                llm_client=self._generation_client,
                manifest=self.manifest,
                prompt_version=self.settings.generation_prompt_version,
            )

        self.catalog = load_eligibility_catalog()

    def kb_files_present(self) -> bool:
        """Check whether persisted ChromaDB sqlite + BM25 JSON files exist cleanly."""
        chroma_dir = Path(self.settings.chroma_persist_dir)
        bm25_file = Path(self.settings.bm25_index_path)
        chroma_sqlite = chroma_dir / "chroma.sqlite3"
        return chroma_dir.is_dir() and chroma_sqlite.is_file() and bm25_file.is_file()

    def startup(self) -> None:
        """Startup hook: optionally pre-warm persisted indexes when ``eager_load_kb`` is set."""
        if self.eager_load_kb and not self.disable_kb_autoload and self.kb_files_present():
            self.ensure_reasoning_pipeline()

    def shutdown(self) -> None:
        """Release HTTP clients cleanly during ASGI lifespan shutdown."""
        if self._reasoning_client is not None:
            self._reasoning_client.close()
        if (
            self._generation_client is not None
            and self._generation_client is not self._reasoning_client
        ):
            self._generation_client.close()
        self._semaphores_by_loop.clear()

    def ensure_reasoning_pipeline(self) -> ReasoningPipeline:
        """Lazy-load persistent ChromaDB, BM25, BGE-M3, and ReasoningPipeline once cleanly."""
        if self.orchestrator.reasoning_pipeline is not None:
            return self.orchestrator.reasoning_pipeline

        if self.disable_kb_autoload or not self.kb_files_present():
            raise KnowledgeBaseUnavailableError(
                "Official government knowledge base indexes are not initialized; "
                "run 'python scripts/build_knowledge_base.py --stage index'."
            )

        with self._kb_init_lock:
            if self.orchestrator.reasoning_pipeline is not None:
                return self.orchestrator.reasoning_pipeline

            chroma_dir = Path(self.settings.chroma_persist_dir)
            bm25_path = Path(self.settings.bm25_index_path)

            if self._embedder is None:
                self._embedder = BGEEmbedder(
                    model_name=self.settings.embedding_model,
                    device=self.settings.embedding_device,
                )
            dense = ChromaDenseRetriever(
                embedder=self._embedder,
                persist_directory=chroma_dir,
                collection_name=self.settings.chroma_collection_name,
            )
            sparse = BM25Retriever.from_json(bm25_path)
            self._hybrid_retriever = HybridRetriever(
                dense_retriever=dense,
                sparse_retriever=sparse,
            )
            if self._reasoning_client is None:
                self._reasoning_client = OllamaClient(
                    model_name=self.settings.reasoning_model,
                    base_url=self.settings.ollama_base_url,
                    timeout_seconds=self.settings.ollama_timeout_seconds,
                    temperature=0.0,
                    num_ctx=self.settings.ollama_num_ctx,
                    num_predict=self.settings.ollama_num_predict,
                )

            pipeline = ReasoningPipeline(
                hybrid_retriever=self._hybrid_retriever,
                llm_client=self._reasoning_client,
                confidence_threshold=self.settings.evidence_confidence_threshold,
                top_k=self.settings.retrieval_top_k,
                decomposition_prompt_version=self.settings.decomposition_prompt_version,
                verification_prompt_version=self.settings.verification_prompt_version,
            )
            self.orchestrator.reasoning_pipeline = pipeline
            logger.info(
                "Loaded persistent KB indexes (chroma=%s, bm25=%s, model=%s)",
                chroma_dir,
                bm25_path,
                self.settings.reasoning_model,
            )
            return pipeline

    def check_ollama_reachable(self, timeout_s: float = 1.5) -> bool:
        """Perform a fast, non-blocking check against Ollama /api/tags."""
        if self._ollama_probe is not None:
            return bool(self._ollama_probe())
        try:
            resp = httpx.get(
                f"{self.settings.ollama_base_url.rstrip('/')}/api/tags",
                timeout=timeout_s,
            )
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def _get_loop_semaphore(self) -> asyncio.Semaphore:
        loop_id = id(asyncio.get_running_loop())
        sem = self._semaphores_by_loop.get(loop_id)
        if sem is None:
            sem = asyncio.Semaphore(self.settings.max_concurrent_inferences)
            self._semaphores_by_loop[loop_id] = sem
        return sem

    def _process_chat_sync(self, question: str, session_id: str | None) -> ChatResponse:
        started = time.perf_counter()
        upstream_warnings: list[str] = []

        # Quick understanding pre-check to see if KB retrieval is applicable
        existing = self.session_store.get_session(session_id) if session_id else None
        has_clarif = bool(existing and existing.pending_clarifications)
        fallback_scheme = existing.active_scheme if existing else None
        pre = self.understander.understand(
            question,
            fallback_scheme=fallback_scheme,
            has_active_clarification=has_clarif,
        )

        # Ensure KB reasoning pipeline when the turn targets a supported scheme query
        needs_kb = (
            bool(pre.primary_scheme)
            and pre.primary_scheme != UNRESOLVED_PMAY_SCHEME
            and pre.primary_scheme not in pre.unsupported_schemes
            and pre.intent != QueryIntent.UNSUPPORTED_OR_AMBIGUOUS
        )
        run_reasoning = True
        if needs_kb and self.orchestrator.reasoning_pipeline is None:
            self.ensure_reasoning_pipeline()

        try:
            turn = self.orchestrator.handle_turn(
                question,
                session_id=session_id,
                run_reasoning=run_reasoning,
            )
        except OllamaClientError as exc:
            logger.warning(
                "ReasoningPipeline Ollama failure (%s); degrading cleanly.",
                type(exc).__name__,
            )
            upstream_warnings.append(
                "Reasoning model unavailable; continuing with verified eligibility rules and conservative sufficiency gating."
            )
            turn = self.orchestrator.handle_turn(
                question,
                session_id=session_id,
                run_reasoning=False,
            )

        answer = self.generator.generate(turn, upstream_warnings=upstream_warnings)
        total_ms = (time.perf_counter() - started) * 1000.0
        return build_chat_response(turn, answer, processing_latency_ms=total_ms)

    async def process_chat(self, question: str, session_id: str | None) -> ChatResponse:
        """Process chat request off the asyncio event loop under strict concurrency bounds."""
        sem = self._get_loop_semaphore()
        try:
            await asyncio.wait_for(
                sem.acquire(),
                timeout=self.settings.inference_queue_timeout_seconds,
            )
        except TimeoutError as exc:
            raise InferenceOverloadError(
                "Backend inference capacity is busy; please retry shortly."
            ) from exc

        with self._state_lock:
            self.active_inferences += 1
            self.peak_concurrent_inferences = max(
                self.peak_concurrent_inferences,
                self.active_inferences,
            )
        try:
            return await asyncio.to_thread(self._process_chat_sync, question, session_id)
        finally:
            with self._state_lock:
                self.active_inferences -= 1
            sem.release()

    def diagnostic_snapshot(self) -> dict[str, Any]:
        """Return safe runtime readiness status details."""
        kb_present = self.kb_files_present() or (self.orchestrator.reasoning_pipeline is not None)
        kb_loaded = self.orchestrator.reasoning_pipeline is not None
        ollama_ok = self.check_ollama_reachable()
        details: list[str] = []
        if not kb_present:
            details.append("Persistent ChromaDB/BM25 knowledge base not found at configured paths.")
        if not ollama_ok:
            details.append(
                "Ollama server not reachable; technical fallback mode active for LLM calls."
            )
        return {
            "status": "ready" if kb_present else "degraded",
            "ready": kb_present,
            "knowledge_base_ready": kb_present,
            "knowledge_base_loaded": kb_loaded,
            "ollama_reachable": ollama_ok,
            "reasoning_model": self.settings.reasoning_model,
            "generation_model": self.settings.generation_model,
            "embedding_model": self.settings.embedding_model,
            "max_concurrent_inferences": self.settings.max_concurrent_inferences,
            "active_inferences": self.active_inferences,
            "details": details,
        }
