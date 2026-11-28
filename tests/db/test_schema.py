def test_init_db_is_idempotent_and_creates_tables(conn):
    from kilnworks.db.connection import init_db

    init_db(conn)  # second run must not raise
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        ).fetchall()
    }
    assert {"documents", "chunks"} <= tables


def test_chunks_embedding_column_is_vector_1536(conn):
    row = conn.execute(
        """SELECT atttypmod FROM pg_attribute
           WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"""
    ).fetchone()
    assert row[0] == 1536


def test_chunks_has_nullable_page_column(conn):
    row = conn.execute(
        """SELECT is_nullable FROM information_schema.columns
           WHERE table_name = 'chunks' AND column_name = 'page'"""
    ).fetchone()
    assert row is not None  # column exists
    assert row[0] == "YES"  # nullable


def _chunks_embedding_typmod(conn):
    return conn.execute(
        """SELECT atttypmod FROM pg_attribute
           WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"""
    ).fetchone()[0]


def test_init_db_with_custom_dimensions(pg_url):
    import psycopg

    from kilnworks.db.connection import connect, init_db
    from kilnworks.db.schema import schema_sql

    admin = connect(pg_url)
    try:
        admin.execute("CREATE DATABASE dims768")
    except psycopg.errors.DuplicateDatabase:
        pass
    admin.close()
    conn = connect(pg_url.rsplit("/", 1)[0] + "/dims768")
    try:
        init_db(conn, dimensions=768)
        assert _chunks_embedding_typmod(conn) == 768
    finally:
        # `init_db` uses CREATE TABLE IF NOT EXISTS, so it won't widen an existing
        # 768-dim column back to the suite default (1536) on its own. Drop and
        # recreate the table here so this shared testcontainer database isn't left
        # at a non-default dimension for anything that reuses it later.
        conn.execute("DROP TABLE IF EXISTS chunks")
        conn.execute(schema_sql(1536))
        restored_typmod = _chunks_embedding_typmod(conn)
        conn.close()
    assert restored_typmod == 1536


DEFAULT_ID = "00000000-0000-0000-0000-000000000001"
_ZERO_VEC = "[" + ",".join(["0"] * 1536) + "]"


def test_default_dataset_exists(conn):
    row = conn.execute(
        "SELECT id::text, active_strategy, maintained_strategies "
        "FROM datasets WHERE name = 'default'"
    ).fetchone()
    assert row == (DEFAULT_ID, "vector", ["vector"])


def test_same_source_uri_allowed_in_two_datasets(conn):
    import psycopg
    import pytest
    from uuid import uuid4

    other = uuid4()
    conn.execute("INSERT INTO datasets (id, name) VALUES (%s, 'other')", (other,))
    conn.execute(
        "INSERT INTO documents (id, source_uri, title) VALUES (%s, 'file:///a.md', 'a')",
        (uuid4(),),
    )
    conn.execute(
        "INSERT INTO documents (id, source_uri, title, dataset_id) "
        "VALUES (%s, 'file:///a.md', 'a', %s)",
        (uuid4(), other),
    )
    with pytest.raises(psycopg.errors.UniqueViolation):
        conn.execute(
            "INSERT INTO documents (id, source_uri, title) VALUES (%s, 'file:///a.md', 'a')",
            (uuid4(),),
        )


def test_upgrade_from_old_schema_moves_documents_to_default(pg_url):
    from uuid import uuid4

    import psycopg
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    from kilnworks.db.connection import connect, init_db

    dbname = f"kilnworks_upgrade_{uuid4().hex[:8]}"
    admin = psycopg.connect(pg_url, autocommit=True)
    admin.execute(f'CREATE DATABASE "{dbname}"')
    try:
        info = conninfo_to_dict(pg_url)
        info["dbname"] = dbname
        old = connect(make_conninfo(**info))
        try:
            old.execute(
                """
                CREATE TABLE documents (
                    id UUID PRIMARY KEY,
                    source_uri TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    error TEXT,
                    acl_tags TEXT[] NOT NULL DEFAULT '{public}',
                    metadata JSONB NOT NULL DEFAULT '{}',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );
                CREATE TABLE chunks (
                    id UUID PRIMARY KEY,
                    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    ordinal INT NOT NULL,
                    text TEXT NOT NULL,
                    heading_path TEXT[] NOT NULL DEFAULT '{}',
                    acl_tags TEXT[] NOT NULL DEFAULT '{public}',
                    page INTEGER,
                    embedding vector(1536) NOT NULL
                );
                """
            )
            doc_id, chunk_id = uuid4(), uuid4()
            old.execute(
                "INSERT INTO documents (id, source_uri, title) "
                "VALUES (%s, 'file:///old.md', 'old')",
                (doc_id,),
            )
            old.execute(
                "INSERT INTO chunks (id, document_id, ordinal, text, embedding) "
                "VALUES (%s, %s, 0, 'hello', %s::vector)",
                (chunk_id, doc_id, _ZERO_VEC),
            )

            init_db(old)
            init_db(old)  # re-running on the upgraded schema must not raise

            row = old.execute(
                "SELECT dataset_id::text, content, original_path FROM documents WHERE id = %s",
                (doc_id,),
            ).fetchone()
            assert row == (DEFAULT_ID, None, None)
            chunk = old.execute(
                "SELECT strategy, context FROM chunks WHERE id = %s", (chunk_id,)
            ).fetchone()
            assert chunk == ("vector", "")
        finally:
            old.close()
    finally:
        admin.execute(f'DROP DATABASE IF EXISTS "{dbname}" WITH (FORCE)')
        admin.close()


def test_chunk_tsv_covers_context_and_text(conn):
    from uuid import uuid4

    doc_id = uuid4()
    conn.execute(
        "INSERT INTO documents (id, source_uri, title) VALUES (%s, 'file:///t.md', 't')",
        (doc_id,),
    )
    conn.execute(
        "INSERT INTO chunks (id, document_id, ordinal, text, context, embedding) "
        "VALUES (%s, %s, 0, 'fires at cone 10', 'celadon glaze', %s::vector)",
        (uuid4(), doc_id, _ZERO_VEC),
    )
    row = conn.execute(
        "SELECT tsv @@ to_tsquery('english', 'celadon & cone') FROM chunks WHERE document_id = %s",
        (doc_id,),
    ).fetchone()
    assert row[0] is True
