import logging
from dataclasses import dataclass

import psycopg

from kilnworks.adapters.cost import LedgerCostRecorder
from kilnworks.adapters.embedders.fake import FakeEmbedder
from kilnworks.adapters.embedders.ollama import OllamaEmbedder
from kilnworks.adapters.embedders.openai import OpenAIEmbedder
from kilnworks.adapters.llm.anthropic import AnthropicChat
from kilnworks.adapters.llm.fake import FakeLLM
from kilnworks.adapters.llm.ollama import OllamaChat
from kilnworks.adapters.llm.openai import OpenAIChat
from kilnworks.adapters.media.fake import FakeTranscriber, FakeVisionExtractor
from kilnworks.adapters.media.transcribe_local import LocalWhisper
from kilnworks.adapters.media.transcribe_openai import OpenAIWhisper
from kilnworks.adapters.media.vision_anthropic import AnthropicVision
from kilnworks.adapters.media.vision_ollama import OllamaVision
from kilnworks.adapters.media.vision_openai import OpenAIVision
from kilnworks.adapters.pg_datasets import PgDatasetStore
from kilnworks.adapters.pgvector_store import PgVectorStore
from kilnworks.adapters.strategies.chunked import ChunkStrategy
from kilnworks.adapters.strategies.contextual import ContextualStrategy
from kilnworks.adapters.strategies.fake import FakeBlankStrategy, FakeEchoStrategy
from kilnworks.adapters.strategies.hybrid import HybridStrategy
from kilnworks.core.chunking import HeadingAwareChunker
from kilnworks.core.connectors import ConnectorRegistry
from kilnworks.core.ingestion import IngestionService
from kilnworks.core.ports import LLMProvider, MediaExtractor, Transcriber, VisionExtractor
from kilnworks.core.query import (
    NO_ANSWER_TEXT,
    SYSTEM_PROMPT,
    QueryService,
    effective_system_prompt,
)
from kilnworks.core.strategies import RagStrategy, StrategyManager, StrategyRegistry
from kilnworks.costmeter import PgCostLedger
from kilnworks.costmeter.prices import PriceTable, load_price_table
from kilnworks.db.connection import connect
from kilnworks.evals.compare import Comparator
from kilnworks.evals.judge import Judge, LLMJudge, SubstringJudge
from kilnworks.settings import Settings

logger = logging.getLogger(__name__)


@dataclass
class Services:
    ingestion: IngestionService
    query: QueryService
    media: MediaExtractor
    connectors: ConnectorRegistry
    store: PgVectorStore
    datasets: PgDatasetStore
    strategies: StrategyRegistry
    manager: StrategyManager
    cost: LedgerCostRecorder
    llm: LLMProvider


MAX_EMBEDDING_DIMENSIONS = 2000
MIN_EMBEDDING_DIMENSIONS = 1


def embedding_dimensions_message(dimensions: int) -> str:
    """Actionable error for a `KILNWORKS_EMBEDDING_DIMENSIONS` value outside the range
    pgvector HNSW indexes support (covers both the floor and the ceiling). Shared by
    `validate_provider_settings` and the CLI's `init-db` pre-validation so both surfaces
    report the identical message."""
    if dimensions < MIN_EMBEDDING_DIMENSIONS:
        return (
            f"KILNWORKS_EMBEDDING_DIMENSIONS is {dimensions}, but "
            "it must be a positive integer"
        )
    return (
        f"KILNWORKS_EMBEDDING_DIMENSIONS is {dimensions}, but "
        f"pgvector HNSW indexes support at most {MAX_EMBEDDING_DIMENSIONS} dimensions; lower "
        "KILNWORKS_EMBEDDING_DIMENSIONS or use your embedding model's truncation "
        "option (e.g. OpenAI's `dimensions` parameter) to fit within the limit"
    )


def embedding_dimensions_out_of_range(dimensions: int) -> bool:
    return dimensions < MIN_EMBEDDING_DIMENSIONS or dimensions > MAX_EMBEDDING_DIMENSIONS


def validate_provider_settings(settings: Settings) -> None:
    if embedding_dimensions_out_of_range(settings.embedding_dimensions):
        raise ValueError(embedding_dimensions_message(settings.embedding_dimensions))
    if bool(settings.oidc_issuer) != bool(settings.oidc_client_id):
        raise ValueError(
            "KILNWORKS_OIDC_ISSUER and KILNWORKS_OIDC_CLIENT_ID must be set together"
        )
    if bool(settings.judge_provider) != bool(settings.judge_model):
        raise ValueError(
            "KILNWORKS_JUDGE_PROVIDER and KILNWORKS_JUDGE_MODEL must be set together"
        )
    if settings.fake_providers:
        return
    if settings.judge_provider and settings.judge_provider not in (
        "openai",
        "anthropic",
        "ollama",
    ):
        raise ValueError(f"unknown judge provider: {settings.judge_provider!r}")
    if settings.embedding_provider not in ("openai", "ollama"):
        raise ValueError(f"unknown embedding provider: {settings.embedding_provider!r}")
    if settings.chat_provider not in ("openai", "anthropic", "ollama"):
        raise ValueError(f"unknown chat provider: {settings.chat_provider!r}")
    if settings.vision_provider not in ("none", "openai", "anthropic", "ollama"):
        raise ValueError(f"unknown vision provider: {settings.vision_provider!r}")
    if settings.transcription_provider not in ("none", "openai", "local"):
        raise ValueError(
            f"unknown transcription provider: {settings.transcription_provider!r}"
        )
    uses_openai = (
        settings.chat_provider == "openai"
        or settings.judge_provider == "openai"
        or settings.embedding_provider == "openai"
        or settings.vision_provider == "openai"
        or settings.transcription_provider == "openai"
    )
    if uses_openai and not settings.openai_api_key:
        raise ValueError(
            "KILNWORKS_OPENAI_API_KEY is not set; set it or use KILNWORKS_FAKE_PROVIDERS=true"
        )
    uses_anthropic = (
        settings.chat_provider == "anthropic"
        or settings.judge_provider == "anthropic"
        or settings.vision_provider == "anthropic"
    )
    if uses_anthropic and not settings.anthropic_api_key:
        raise ValueError(
            "KILNWORKS_ANTHROPIC_API_KEY is not set; set it or use KILNWORKS_FAKE_PROVIDERS=true"
        )


def build_services(settings: Settings) -> Services:
    validate_provider_settings(settings)
    conn = connect(settings.database_url)
    return build_services_with_conn(settings, conn)


def prepare_database(conn, expected_dimensions: int | None = None) -> None:
    try:
        conn.execute("SELECT 1 FROM documents LIMIT 1")
    except psycopg.errors.UndefinedTable as exc:
        raise ValueError(
            "Database schema missing. Run: uv run kilnworks init-db"
        ) from exc
    PgCostLedger(conn).ensure_schema()
    if expected_dimensions is not None:
        row = conn.execute(
            """SELECT atttypmod FROM pg_attribute
               WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"""
        ).fetchone()
        actual_dimensions = row[0] if row else None
        if actual_dimensions != expected_dimensions:
            raise ValueError(
                f"chunks.embedding is dimension {actual_dimensions}, but "
                f"{expected_dimensions} was configured; re-run `kilnworks init-db` "
                "(and re-ingest) after changing embedding settings"
            )


def build_services_with_conn(settings: Settings, conn) -> Services:
    prepare_database(conn, expected_dimensions=settings.embedding_dimensions)
    return build_services_prepared(settings, conn)


def _build_embedder(settings: Settings):
    if settings.fake_providers:
        return FakeEmbedder(dimension=settings.embedding_dimensions)
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(
            api_key=settings.openai_api_key,
            model=settings.embedding_model,
            dimension=settings.embedding_dimensions,
        )
    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embedding_model,
            dimension=settings.embedding_dimensions,
            timeout=settings.ollama_timeout_seconds,
        )
    raise ValueError(f"unknown embedding provider: {settings.embedding_provider!r}")


def _build_llm(settings: Settings, provider: str | None = None, model: str | None = None):
    """Build a chat LLM. With no arguments: the configured chat provider and model. A
    judge passes its own provider and model; API keys and base URLs are shared."""
    if settings.fake_providers:
        return FakeLLM()
    provider = provider or settings.chat_provider
    if provider == "openai":
        return OpenAIChat(api_key=settings.openai_api_key, model=model or settings.chat_model)
    if provider == "anthropic":
        return AnthropicChat(
            api_key=settings.anthropic_api_key,
            model=model or settings.anthropic_model,
            max_tokens=settings.anthropic_max_tokens,
        )
    if provider == "ollama":
        return OllamaChat(
            base_url=settings.ollama_base_url,
            model=model or settings.ollama_chat_model,
            num_ctx=settings.ollama_num_ctx,
            timeout=settings.ollama_timeout_seconds,
        )
    raise ValueError(f"unknown chat provider: {provider!r}")


def _chat_model_name(settings: Settings) -> str:
    """The configured chat model of the active chat provider."""
    if settings.fake_providers:
        return "fake"
    return {
        "openai": settings.chat_model,
        "anthropic": settings.anthropic_model,
        "ollama": settings.ollama_chat_model,
    }[settings.chat_provider]


def _build_vision(settings: Settings) -> VisionExtractor | None:
    if settings.vision_provider == "none":
        return None
    # KILNWORKS_VISION_MODEL is the single shared model knob across all three
    # providers (there's no per-provider vision_model split the way chat has
    # chat_model/anthropic_model/ollama_chat_model); it defaults to an OpenAI
    # model, so operators picking anthropic/ollama for vision should also set
    # KILNWORKS_VISION_MODEL to a model that provider actually serves.
    if settings.vision_provider == "openai":
        return OpenAIVision(api_key=settings.openai_api_key, model=settings.vision_model)
    if settings.vision_provider == "anthropic":
        return AnthropicVision(api_key=settings.anthropic_api_key, model=settings.vision_model)
    if settings.vision_provider == "ollama":
        return OllamaVision(
            base_url=settings.ollama_base_url,
            model=settings.vision_model,
            timeout=settings.ollama_timeout_seconds,
        )
    raise ValueError(f"unknown vision provider: {settings.vision_provider!r}")


def _build_transcription(settings: Settings) -> Transcriber | None:
    if settings.transcription_provider == "none":
        return None
    if settings.transcription_provider == "openai":
        return OpenAIWhisper(
            api_key=settings.openai_api_key, model=settings.transcription_model
        )
    if settings.transcription_provider == "local":
        # Existence check only (see LocalWhisper._get_model for the real lazy import
        # + model construction) — surfaces a clear, actionable error at wiring time
        # rather than an ImportError traceback the first time a file gets ingested.
        try:
            import faster_whisper  # noqa: F401
        except ImportError as exc:
            raise ValueError(
                "KILNWORKS_TRANSCRIPTION_PROVIDER=local requires the faster-whisper "
                "package; install it with `pip install kilnworks[local-whisper]` (or "
                "`uv sync --extra local-whisper`), or set KILNWORKS_TRANSCRIPTION_PROVIDER "
                "to openai/none instead"
            ) from exc
        return LocalWhisper(model_size=settings.local_whisper_model)
    raise ValueError(
        f"unknown transcription provider: {settings.transcription_provider!r}"
    )


def build_media_extractor(settings: Settings) -> MediaExtractor:
    if settings.fake_providers:
        # The fakes stub only the vision/transcription *API* calls. Video ingestion
        # still runs the uploaded .mp4/.mov through the real ffmpeg binary (in
        # parse_file's _extract_media) to extract an audio track before the fake
        # transcriber sees it — so under KILNWORKS_FAKE_PROVIDERS video needs both
        # ffmpeg installed and a genuinely decodable file. Fakes make images and audio
        # fully self-contained; video alone still needs ffmpeg. (Text and tables never
        # call a provider at all, so they need neither a key nor the fakes.)
        return MediaExtractor(
            vision=FakeVisionExtractor(),
            transcription=FakeTranscriber(),
            max_bytes=settings.max_media_bytes,
        )
    return MediaExtractor(
        vision=_build_vision(settings),
        transcription=_build_transcription(settings),
        max_bytes=settings.max_media_bytes,
    )


def build_judge(settings: Settings):
    """Build the LLM used to judge answer faithfulness for `kilnworks eval`."""
    if settings.fake_providers:
        return FakeLLM(reply="YES — the context fully supports the answer. [1]")
    if settings.judge_provider:
        return _build_llm(settings, settings.judge_provider, settings.judge_model)
    return _build_llm(settings)


def build_compare_judge(settings: Settings) -> Judge:
    """The judge for strategy comparisons: offline substring matching under fake
    providers, else an LLM (the chat model unless a judge model is configured)."""
    if settings.fake_providers:
        return SubstringJudge()
    return LLMJudge(build_judge(settings), self_judged=not settings.judge_provider)


def build_price_table(settings: Settings) -> PriceTable:
    free = ["fake", "fake-embedder"]
    if settings.chat_provider == "ollama":
        free.append(settings.ollama_chat_model)
    if settings.embedding_provider == "ollama":
        free.append(settings.ollama_embedding_model)
    if settings.judge_provider == "ollama":
        free.append(settings.judge_model)
    if settings.vision_provider == "ollama":
        free.append(settings.vision_model)
    return load_price_table(settings.model_prices, free_models=free)


def build_connector_registry(settings: Settings) -> ConnectorRegistry:
    """Build the configured `ConnectorRegistry`, or an empty one if unconfigured.

    When `settings.connectors_config` is unset this returns an empty registry without
    importing `mcp`/`mcp_stdio` — the base/offline install path must stay mcp-free (the
    only `mcp` import anywhere is inside the configured branch below). A missing file,
    malformed JSON, or a bad entry must never crash startup: it's logged and treated as
    an empty registry instead.
    """
    if not settings.connectors_config:
        return ConnectorRegistry([])

    try:
        from kilnworks.adapters.connectors.mcp_stdio import MCPStdioConnector

        def factory(entry):
            return MCPStdioConnector(
                name=entry["name"],
                command=entry["command"],
                env=entry.get("env", {}),
                search_limit=entry.get("search_limit", 5),
                search_tool=entry.get("search_tool", "search"),
                query_arg=entry.get("query_arg", "query"),
                limit_arg=entry.get("limit_arg", "limit"),
                extra_args=entry.get("extra_args"),
                timeout=settings.connector_timeout,
            )

        return ConnectorRegistry.from_config(
            settings.connectors_config, factory, connector_timeout=settings.connector_timeout
        )
    except Exception:
        logger.warning(
            "failed to load connectors config %r; starting with an empty connector "
            "registry", settings.connectors_config, exc_info=True,
        )
        return ConnectorRegistry([])


def build_services_prepared(settings: Settings, conn) -> Services:
    validate_provider_settings(settings)
    store = PgVectorStore(conn)
    ledger = PgCostLedger(conn)
    cost = LedgerCostRecorder(ledger)
    embedder = _build_embedder(settings)
    llm = _build_llm(settings)
    media = build_media_extractor(settings)
    registry = build_connector_registry(settings)
    datasets = PgDatasetStore(conn)
    chunk_args = dict(
        store=store,
        chunker=HeadingAwareChunker(),
        embedder=embedder,
        llm=llm,
        system_prompt=effective_system_prompt(
            settings.system_prompt or SYSTEM_PROMPT, settings.answer_language
        ),
        no_answer_text=settings.no_answer_text or NO_ANSWER_TEXT,
        chat_model=_chat_model_name(settings),
    )
    vector = ChunkStrategy(**chunk_args)
    hybrid = HybridStrategy(**chunk_args)
    contextual = ContextualStrategy(**chunk_args)
    registered: list[RagStrategy] = [vector, hybrid, contextual]
    if settings.fake_providers:
        registered += [FakeEchoStrategy(datasets), FakeBlankStrategy()]
    strategies = StrategyRegistry(registered)
    return Services(
        ingestion=IngestionService(
            store=store, datasets=datasets, strategies=strategies, cost=cost,
            max_index_tokens_per_document=settings.max_index_tokens_per_document,
        ),
        query=QueryService(
            datasets, strategies, llm, cost=cost,
            connector_registry=registry,
            connector_timeout=settings.connector_timeout,
            connector_result_limit=settings.connector_result_limit,
            connector_context_cap=settings.connector_context_cap,
            system_prompt=settings.system_prompt or None,
            no_answer_text=settings.no_answer_text or None,
            answer_language=settings.answer_language or None,
        ),
        media=media,
        connectors=registry,
        store=store,
        datasets=datasets,
        strategies=strategies,
        manager=StrategyManager(strategies, datasets),
        cost=cost,
        llm=llm,
    )


def build_comparator(settings: Settings, services: Services) -> Comparator:
    return Comparator(
        services.manager,
        services.strategies,
        services.datasets,
        build_compare_judge(settings),
        build_price_table(settings),
        cost=services.cost,
    )
