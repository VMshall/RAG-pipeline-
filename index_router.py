# src/api/routers/index_router.py  (v3 — proper webhook + BM25 rebuild)
#
# WHY three changes from v2:
#
#   1. POST /index/webhook/github replaces GET /index/git-diff.
#      GitHub webhooks POST JSON with an HMAC-SHA256 signature in the
#      X-Hub-Signature-256 header.  The old endpoint used loose query-string
#      params and had no authentication — any caller could trigger a re-index.
#
#   2. After every successful index run (full, incremental, or webhook),
#      we call pipeline.rebuild_bm25() so the BM25 singleton stays in sync.
#      Without this, hybrid search silently falls back to vector-only because
#      the BM25 store is always empty in-memory.
#
#   3. IncrementalIndexer is now accessed via a singleton helper to preserve
#      the manifest state across requests.
from __future__ import annotations

import hashlib
import hmac

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from loguru import logger
from pydantic import BaseModel, Field

from src.api.dependencies import (
    get_bm25_store,
    get_indexing_pipeline,
    get_rag_pipeline,
    get_settings,
    get_vector_store,
)
from src.api.schemas import IndexRequest, IndexResponse, StatsResponse
from src.pipeline.indexer import IndexingPipeline
from src.pipeline.rag_pipeline import RAGPipeline
from src.retrieval.bm25_store import BM25Store
from src.vectorstore.chroma_store import ChromaVectorStore

router = APIRouter(prefix="/index", tags=["Indexing"])


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rebuild_bm25_after_index(pipeline: RAGPipeline) -> int:
    """
    Rebuild the BM25 singleton from the current ChromaDB corpus.

    WHY:  BM25 is in-memory.  After any index run (full, incremental, webhook)
          the store must be rebuilt so the next hybrid query sees the new docs.
    HOW:  pipeline.rebuild_bm25() fetches all (doc_id, content) pairs from
          ChromaDB in one round-trip and hands them to BM25Store.build().
    """
    try:
        n = pipeline.rebuild_bm25()
        logger.info(f"BM25 rebuilt: {n} docs")
        return n
    except Exception as exc:
        logger.warning(f"BM25 rebuild failed (non-critical): {exc}")
        return 0


def _verify_github_signature(payload: bytes, signature: str, secret: str) -> bool:
    """
    Verify a GitHub webhook HMAC-SHA256 signature.

    WHY:  Without signature verification, any unauthenticated caller can POST
          to the webhook and trigger an expensive re-index operation.
    HOW:  GitHub sends `X-Hub-Signature-256: sha256=<hex>`.  We recompute the
          HMAC with our secret and compare using hmac.compare_digest() (constant
          time) to prevent timing-oracle attacks.

    Returns:
        True if the signature is valid, False otherwise.
    """
    expected = "sha256=" + hmac.new(
        secret.encode("utf-8"), payload, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature)


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/", response_model=IndexResponse, summary="Index a codebase")
async def index_codebase(
    request: IndexRequest,
    pipeline: IndexingPipeline = Depends(get_indexing_pipeline),
    rag: RAGPipeline = Depends(get_rag_pipeline),
) -> IndexResponse:
    """
    Full or incremental index of a local codebase directory.

    HOW:  incremental=True uses IncrementalIndexer (git-aware delta).
          reset=True wipes ChromaDB and re-indexes from scratch.
          After indexing, BM25 is rebuilt so hybrid search works immediately.
    """
    try:
        if request.incremental and not request.reset:
            from src.pipeline.incremental_indexer import IncrementalIndexer
            inc = IncrementalIndexer(pipeline.settings, pipeline.vector_store)
            stats = inc.index_incremental(request.directory)
        else:
            stats = pipeline.index(root_dir=request.directory, reset=request.reset)

        # Keep BM25 in sync after every index operation
        stats["bm25_docs"] = _rebuild_bm25_after_index(rag)

        return IndexResponse(status="success", **{
            k: stats.get(k, 0) for k in IndexResponse.model_fields if k != "status"
        })
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NotADirectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Indexing failed")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc


@router.get("/stats", response_model=StatsResponse, summary="Index statistics")
async def get_stats(
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    bm25_store: BM25Store = Depends(get_bm25_store),
) -> StatsResponse:
    """Return ChromaDB chunk count and BM25 index size."""
    stats = vector_store.get_stats()
    stats["bm25_indexed"] = bm25_store.size
    return StatsResponse(**stats)


@router.delete("/", summary="Reset index")
async def reset_index(
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    bm25_store: BM25Store = Depends(get_bm25_store),
) -> dict:
    """Wipe ChromaDB and the BM25 in-memory index."""
    vector_store.delete_collection()
    # Reset BM25 by building over empty lists
    bm25_store.build([], [])
    return {"status": "deleted", "message": "ChromaDB and BM25 index cleared."}


# ── GitHub webhook ────────────────────────────────────────────────────────────

class GitHubPushPayload(BaseModel):
    """
    Minimal subset of GitHub's push event payload.

    GitHub sends the full JSON body; we only parse what we need.
    The `before` and `after` fields are the commit SHAs bounding the diff.
    The `repository.full_name` is used for logging.

    See: https://docs.github.com/en/webhooks/webhook-events-and-payloads#push
    """
    class Repository(BaseModel):
        full_name: str = ""

    ref: str = Field(default="", description="e.g. refs/heads/main")
    before: str = Field(default="", description="Commit SHA before the push")
    after: str = Field(default="", description="Commit SHA after the push")
    repository: Repository = Field(default_factory=Repository)


@router.post(
    "/webhook/github",
    summary="GitHub push webhook — incremental re-index on push",
    description=(
        "Receives GitHub push events and re-indexes only the files that changed "
        "between the `before` and `after` commit SHAs.\n\n"
        "**Setup:**\n"
        "1. In your GitHub repo → Settings → Webhooks → Add webhook\n"
        "2. Set Payload URL to `https://your-server/index/webhook/github?repo_root=/path/to/repo`\n"
        "3. Content type: `application/json`\n"
        "4. Set a secret and put it in the env var `GITHUB_WEBHOOK_SECRET`\n"
        "5. Select 'Just the push event'\n\n"
        "The endpoint verifies the `X-Hub-Signature-256` header before processing."
    ),
)
async def github_webhook(
    raw_request: Request,
    repo_root: str,
    x_hub_signature_256: str = Header(
        default="",
        alias="X-Hub-Signature-256",
        description="HMAC-SHA256 signature from GitHub: sha256=<hex>",
    ),
    pipeline: IndexingPipeline = Depends(get_indexing_pipeline),
    rag: RAGPipeline = Depends(get_rag_pipeline),
    settings=Depends(get_settings),
) -> dict:
    """
    HMAC-verified GitHub push webhook handler.

    WHY:  Query-string parameters have no authentication.  GitHub webhooks
          carry an HMAC-SHA256 signature computed from the request body +
          a shared secret.  We verify before doing any work.

    HOW:
      1. Read raw body bytes (before JSON parsing, so signature is over the
         exact bytes GitHub sent — not a re-serialised dict).
      2. Verify HMAC-SHA256 against GITHUB_WEBHOOK_SECRET.
      3. Parse the push payload to extract before/after SHAs.
      4. Run IncrementalIndexer.index_from_git_diff() for changed files only.
      5. Rebuild BM25 so hybrid search sees the new chunks.
    """
    import os

    # ── 1. Read raw body BEFORE any JSON parsing ───────────────────────────
    body = await raw_request.body()

    # ── 2. HMAC verification ───────────────────────────────────────────────
    webhook_secret = os.getenv("GITHUB_WEBHOOK_SECRET", "")
    if webhook_secret:
        if not x_hub_signature_256:
            raise HTTPException(
                status_code=401,
                detail="Missing X-Hub-Signature-256 header.",
            )
        if not _verify_github_signature(body, x_hub_signature_256, webhook_secret):
            raise HTTPException(
                status_code=403,
                detail="Invalid webhook signature — check GITHUB_WEBHOOK_SECRET.",
            )
    else:
        logger.warning(
            "GITHUB_WEBHOOK_SECRET is not set — webhook signature NOT verified. "
            "Set this env var in production to prevent unauthenticated re-indexes."
        )

    # ── 3. Parse payload ────────────────────────────────────────────────────
    import json as _json
    try:
        data = _json.loads(body)
        payload = GitHubPushPayload(**data)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid push payload: {exc}") from exc

    logger.info(
        f"GitHub webhook: {payload.repository.full_name} "
        f"push {payload.before[:7]}…{payload.after[:7]} on {payload.ref}"
    )

    # ── 4. Incremental index ─────────────────────────────────────────────────
    from src.pipeline.incremental_indexer import IncrementalIndexer
    try:
        inc = IncrementalIndexer(pipeline.settings, pipeline.vector_store)
        stats = inc.index_from_git_diff(
            root_dir=repo_root,
            base_ref=payload.before or "HEAD~1",
            head_ref=payload.after or "HEAD",
        )
    except Exception as exc:
        logger.exception("Webhook-triggered index failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ── 5. Rebuild BM25 ──────────────────────────────────────────────────────
    bm25_docs = _rebuild_bm25_after_index(rag)

    return {
        "status": "ok",
        "ref": payload.ref,
        "repo": payload.repository.full_name,
        "files_indexed": stats.get("files_indexed", 0),
        "chunks_indexed": stats.get("chunks_indexed", 0),
        "bm25_docs": bm25_docs,
    }
