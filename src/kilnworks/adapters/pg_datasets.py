# `from __future__ import annotations` is load-bearing here: this module defines a class
# with a method named `list`, which shadows the builtin inside the class body, so a later
# `-> list[...]` annotation fails at import on Python 3.12/3.13 unless annotations are lazy.
from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from uuid import UUID, uuid4

import psycopg

from kilnworks.core.errors import UnknownDataset
from kilnworks.core.models import DOC_STATUS_READY
from kilnworks.core.strategies import DATASET_NAME_RE, Dataset, SourceItem

_COLUMNS = "id, name, active_strategy, maintained_strategies"


def _dataset(row) -> Dataset:
    return Dataset(
        id=row[0], name=row[1], active_strategy=row[2], maintained_strategies=list(row[3])
    )


def _lock_key(dataset_id: UUID) -> int:
    """A stable signed 64-bit advisory-lock key for one dataset."""
    digest = hashlib.blake2b(b"kilnworks-dataset:" + dataset_id.bytes, digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


class PgDatasetStore:
    """DatasetStore backed by Postgres."""

    def __init__(self, conn: psycopg.Connection):
        self._conn = conn

    def create(self, name: str) -> Dataset:
        if not DATASET_NAME_RE.match(name):
            raise ValueError(f"invalid dataset name {name!r}")
        row = self._conn.execute(
            f"""INSERT INTO datasets (id, name) VALUES (%s, %s)
                ON CONFLICT (name) DO NOTHING RETURNING {_COLUMNS}""",
            (uuid4(), name),
        ).fetchone()
        if row is None:
            raise ValueError(f"dataset {name!r} already exists")
        return _dataset(row)

    def get(self, name: str) -> Dataset:
        row = self._conn.execute(
            f"SELECT {_COLUMNS} FROM datasets WHERE name = %s", (name,)
        ).fetchone()
        if row is None:
            raise UnknownDataset(f"unknown dataset {name!r}")
        return _dataset(row)

    def list(self) -> list[Dataset]:
        rows = self._conn.execute(f"SELECT {_COLUMNS} FROM datasets ORDER BY name").fetchall()
        return [_dataset(row) for row in rows]

    def set_strategies(self, dataset_id: UUID, active: str, maintained: Sequence[str]) -> None:
        self._conn.execute(
            "UPDATE datasets SET active_strategy = %s, maintained_strategies = %s WHERE id = %s",
            (active, list(maintained), dataset_id),
        )

    def items(self, dataset_id: UUID) -> list[SourceItem]:
        rows = self._conn.execute(
            f"""SELECT id, source_uri, title, content, acl_tags, original_path
                FROM documents
                WHERE dataset_id = %s AND status = '{DOC_STATUS_READY}' AND content IS NOT NULL
                ORDER BY title, source_uri""",
            (dataset_id,),
        ).fetchall()
        return [
            SourceItem(
                document_id=r[0],
                source_uri=r[1],
                title=r[2],
                text=r[3],
                acl_tags=list(r[4]),
                original_path=r[5],
            )
            for r in rows
        ]

    def missing_content(self, dataset_id: UUID) -> int:
        return self._conn.execute(
            f"""SELECT count(*) FROM documents
                WHERE dataset_id = %s AND status = '{DOC_STATUS_READY}' AND content IS NULL""",
            (dataset_id,),
        ).fetchone()[0]

    def count_documents(self, dataset_id: UUID) -> int:
        return self._conn.execute(
            "SELECT count(*) FROM documents WHERE dataset_id = %s", (dataset_id,)
        ).fetchone()[0]

    def acl_signatures(self, dataset_id: UUID) -> set[tuple[str, ...]]:
        rows = self._conn.execute(
            f"""SELECT DISTINCT ARRAY(SELECT DISTINCT t FROM unnest(acl_tags) t ORDER BY t)
                FROM documents WHERE dataset_id = %s AND status = '{DOC_STATUS_READY}'""",
            (dataset_id,),
        ).fetchall()
        return {tuple(r[0]) for r in rows}

    @contextmanager
    def lock(self, dataset_id: UUID) -> Iterator[None]:
        """Hold a transaction-scoped advisory lock on the dataset for the block. Inside an
        open transaction on this connection the block is a savepoint and the lock lasts
        until that outer transaction ends."""
        with self._conn.transaction():
            self._conn.execute("SELECT pg_advisory_xact_lock(%s)", (_lock_key(dataset_id),))
            yield
