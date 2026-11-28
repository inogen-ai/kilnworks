from collections.abc import Sequence
from uuid import UUID, uuid4

import psycopg
from pgvector import Vector
from psycopg.types.json import Jsonb

from kilnworks.core.strategies import DEFAULT_DATASET_ID
from kilnworks.core.models import (
    DOC_STATUS_FAILED,
    DOC_STATUS_READY,
    Chunk,
    Document,
    RetrievedChunk,
)

_SELECT_COLUMNS = """
SELECT c.id, c.document_id, c.ordinal, c.text, c.heading_path, c.acl_tags, c.page,
       d.source_uri, d.title,
"""

_FILTERS = f"""
FROM chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.acl_tags && %(principals)s::text[]
  AND d.status = '{DOC_STATUS_READY}'
  AND d.dataset_id = %(dataset_id)s
  AND c.strategy = %(strategy)s
"""

_SOURCE_FILTER = "  AND c.document_id = ANY(%(source_ids)s)\n"

_VECTOR_SCORE = "       1 - (c.embedding <=> %(embedding)s) AS score"
_VECTOR_ORDER = "ORDER BY c.embedding <=> %(embedding)s\nLIMIT %(limit)s\n"
# The HNSW index cannot serve an ORDER BY on an expression, so this forces an exact scan.
_EXACT_VECTOR_ORDER = "ORDER BY (c.embedding <=> %(embedding)s) + 0\nLIMIT %(limit)s\n"

_TSQUERY = "replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery"
_KEYWORD_SCORE = f"       ts_rank_cd(c.tsv, {_TSQUERY}) AS score"
_KEYWORD_MATCH = f"  AND c.tsv @@ {_TSQUERY}\n"
_KEYWORD_ORDER = f"ORDER BY ts_rank_cd(c.tsv, {_TSQUERY}) DESC\nLIMIT %(limit)s\n"


def _to_retrieved(rows) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            id=row[0],
            document_id=row[1],
            ordinal=row[2],
            text=row[3],
            heading_path=row[4],
            acl_tags=row[5],
            page=row[6],
            source_uri=row[7],
            title=row[8],
            score=row[9],
        )
        for row in rows
    ]


class PgVectorStore:
    """DocumentStore + VectorIndex backed by Postgres/pgvector."""

    def __init__(self, conn: psycopg.Connection):
        self._conn = conn

    def upsert_document(self, doc: Document, dataset_id: UUID = DEFAULT_DATASET_ID) -> UUID:
        row = self._conn.execute(
            """INSERT INTO documents
                   (id, dataset_id, source_uri, title, acl_tags, metadata, content, original_path)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (dataset_id, source_uri) DO UPDATE
                   SET title = EXCLUDED.title, acl_tags = EXCLUDED.acl_tags,
                       metadata = EXCLUDED.metadata, content = EXCLUDED.content,
                       original_path = EXCLUDED.original_path,
                       status = 'pending', error = NULL
               RETURNING id""",
            (
                doc.id,
                dataset_id,
                doc.source_uri,
                doc.title,
                doc.acl_tags,
                Jsonb(doc.metadata),
                doc.text,
                doc.original_path,
            ),
        ).fetchone()
        return row[0]

    def merge_document_metadata(self, document_id: UUID, extra: dict[str, object]) -> None:
        self._conn.execute(
            "UPDATE documents SET metadata = metadata || %s WHERE id = %s",
            (Jsonb(extra), document_id),
        )

    def mark_document(self, document_id: UUID, status: str, error: str | None = None) -> None:
        self._conn.execute(
            "UPDATE documents SET status = %s, error = %s WHERE id = %s",
            (status, error, document_id),
        )

    def transaction(self):
        return self._conn.transaction()

    def record_ingest_failure(
        self, source_uri: str, error: str, dataset_id: UUID = DEFAULT_DATASET_ID
    ) -> None:
        segment = source_uri.rsplit("/", 1)[-1]
        title = segment.rsplit(".", 1)[0] if "." in segment else segment
        self._conn.execute(
            f"""INSERT INTO documents (id, dataset_id, source_uri, title, status, error)
                VALUES (%(id)s, %(dataset_id)s, %(uri)s, %(title)s,
                        '{DOC_STATUS_FAILED}', %(error)s)
                ON CONFLICT (dataset_id, source_uri) DO UPDATE
                    SET error = EXCLUDED.error,
                        status = CASE WHEN documents.status = '{DOC_STATUS_READY}'
                                      THEN documents.status ELSE '{DOC_STATUS_FAILED}' END""",
            {
                "id": uuid4(),
                "dataset_id": dataset_id,
                "uri": source_uri,
                "title": title,
                "error": error,
            },
        )

    def delete_document(self, document_id: UUID, principals: Sequence[str]) -> bool:
        with self._conn.cursor() as cur:
            cur.execute(
                "DELETE FROM documents WHERE id = %s AND acl_tags && %s::text[]",
                (document_id, list(principals)),
            )
            return cur.rowcount > 0

    def delete_document_chunks(self, document_id: UUID) -> None:
        self._conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))

    def delete_chunks(
        self, dataset_id: UUID, strategy: str, document_ids: Sequence[UUID] | None = None
    ) -> None:
        sql = """DELETE FROM chunks c USING documents d
                 WHERE d.id = c.document_id AND d.dataset_id = %(dataset_id)s
                   AND c.strategy = %(strategy)s"""
        params: dict[str, object] = {"dataset_id": dataset_id, "strategy": strategy}
        if document_ids is not None:
            sql += " AND c.document_id = ANY(%(ids)s)"
            params["ids"] = list(document_ids)
        self._conn.execute(sql, params)

    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        strategy: str = "vector",
        contexts: Sequence[str] | None = None,
    ) -> None:
        if contexts is None:
            contexts = [""] * len(chunks)
        with self._conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks
                       (id, document_id, ordinal, text, heading_path, acl_tags, page,
                        embedding, strategy, context)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                [
                    (
                        chunk.id,
                        chunk.document_id,
                        chunk.ordinal,
                        chunk.text,
                        chunk.heading_path,
                        chunk.acl_tags,
                        chunk.page,
                        Vector(list(embedding)),
                        strategy,
                        context,
                    )
                    for chunk, embedding, context in zip(chunks, embeddings, contexts, strict=True)
                ],
            )

    def _run(self, score: str, match: str, order: str, params: dict, source_ids):
        sql = _SELECT_COLUMNS + score + _FILTERS + match
        if source_ids is not None:
            sql += _SOURCE_FILTER
            params["source_ids"] = list(source_ids)
        return _to_retrieved(self._conn.execute(sql + order, params).fetchall())

    def search(
        self,
        embedding: Sequence[float],
        principals: Sequence[str],
        limit: int = 8,
        source_ids: Sequence[UUID] | None = None,
        dataset_id: UUID = DEFAULT_DATASET_ID,
        strategy: str = "vector",
    ) -> list[RetrievedChunk]:
        params = {
            "embedding": Vector(list(embedding)),
            "principals": list(principals),
            "limit": limit,
            "dataset_id": dataset_id,
            "strategy": strategy,
        }
        rows = self._run(_VECTOR_SCORE, "", _VECTOR_ORDER, params, source_ids)
        if len(rows) < limit:
            # The approximate index picks its candidates across every dataset, strategy and
            # access tag before the filters apply, so a short list may be missing rows.
            rows = self._run(_VECTOR_SCORE, "", _EXACT_VECTOR_ORDER, params, source_ids)
        return rows

    def keyword_search(
        self,
        query: str,
        principals: Sequence[str],
        limit: int = 8,
        source_ids: Sequence[UUID] | None = None,
        dataset_id: UUID = DEFAULT_DATASET_ID,
        strategy: str = "hybrid",
    ) -> list[RetrievedChunk]:
        params = {
            "q": query,
            "principals": list(principals),
            "limit": limit,
            "dataset_id": dataset_id,
            "strategy": strategy,
        }
        return self._run(_KEYWORD_SCORE, _KEYWORD_MATCH, _KEYWORD_ORDER, params, source_ids)
