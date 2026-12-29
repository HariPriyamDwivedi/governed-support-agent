"""Postgres: conversations, paused refunds, who owns them, and vector search.

The Postgres tests need a real server and are skipped without one:
    SUPPORT_AGENT_TEST_POSTGRES=postgresql://postgres:test@127.0.0.1:55432/postgres
CI always runs them. Each test gets its own schema, removed afterwards.
"""

import json
import os
import re
import uuid

import pytest
from fastapi.testclient import TestClient

from support_agent import graph, postgres as database, sessions
from support_agent.agent import SupportAgent
from support_agent.api import create_app
from support_agent.embeddings import HashingEmbeddings
from support_agent.store import Store
from support_agent.vector_store import PostgresVectorRetriever, VectorRetriever
from tests.test_api import SECRET, auth

SERVER = os.environ.get("SUPPORT_AGENT_TEST_POSTGRES")
needs_postgres = pytest.mark.skipif(not SERVER, reason="SUPPORT_AGENT_TEST_POSTGRES is not set")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPPORT_AGENT_OFFLINE", "1")
    monkeypatch.setenv("SUPPORT_AGENT_DB", str(tmp_path / "runtime.sqlite"))
    monkeypatch.setenv("SUPPORT_AGENT_CHECKPOINTS", str(tmp_path / "checkpoints.sqlite"))
    monkeypatch.setenv("SUPPORT_AGENT_AUDIT", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("SUPPORT_AGENT_TRACE", str(tmp_path / "traces.jsonl"))
    monkeypatch.delenv("SUPPORT_AGENT_POSTGRES", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    yield
    database.close()


@pytest.fixture
def postgres(monkeypatch):
    import psycopg

    schema = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(SERVER, autocommit=True) as db:
        db.execute(f"CREATE SCHEMA {schema}")
    url = f"{SERVER}{'&' if '?' in SERVER else '?'}options=-csearch_path%3D{schema},public"
    monkeypatch.setenv("SUPPORT_AGENT_POSTGRES", url)
    monkeypatch.setattr(graph, "_vector", None)  # built again, in this database
    yield url
    database.close()
    with psycopg.connect(SERVER, autocommit=True) as db:
        db.execute(f"DROP SCHEMA {schema} CASCADE")


def service() -> TestClient:
    """What a fresh start of the service builds."""
    database.close()
    return TestClient(create_app(SupportAgent(checkpointer=sessions.open_checkpointer()), SECRET))


def test_without_postgres_sessions_stay_in_sqlite(tmp_path):
    assert isinstance(sessions.open_threads(), Store)
    SupportAgent(checkpointer=sessions.open_checkpointer()).ask("How long does express shipping take?", "CUST-001", "s1")
    assert (tmp_path / "checkpoints.sqlite").exists()


@needs_postgres
def test_a_paused_refund_and_its_owner_survive_a_restart(postgres, tmp_path):
    body = {"question": "I want a refund of 8000 rupees for ORD-10004"}
    thread = service().post("/chat", json=body, headers=auth("CUST-004")).json()["thread_id"]

    restarted = service()
    url = f"/chat/{thread}"
    assert restarted.get(url, headers=auth("CUST-004")).json()["status"] == "needs_approval"
    assert restarted.get(url, headers=auth("CUST-001")).status_code == 404  # someone else's
    decided = restarted.post(
        f"/approvals/{thread}", json={"decision": "approve"}, headers=auth("mgr-asha", "approver")
    )
    assert decided.json()["refund_request_id"] == "RFD-0001"
    assert not (tmp_path / "checkpoints.sqlite").exists()


@needs_postgres
def test_personal_data_does_not_reach_postgres(postgres):
    import psycopg

    service().post(
        "/chat", json={"question": "Call me on 9876543210, how long does express shipping take?"},
        headers=auth("CUST-001"),
    )
    with psycopg.connect(postgres) as db:
        for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes", "threads"):
            for (row,) in db.execute(f"SELECT t::text FROM {table} t"):
                assert "9876543210" not in row and b"9876543210".hex() not in row


def index_used(db, query: str, *values) -> set[str]:
    plan = "\n".join(r[0] for r in db.execute("EXPLAIN " + query, values))
    assert "Seq Scan" not in plan, plan
    return set(re.findall(r"(?:using|on) (\w+(?:_pkey|_idx))", plan))


@needs_postgres
def test_every_session_query_uses_an_index(postgres):
    """With 20,000 conversations, no lookup reads a whole table."""
    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver

    sessions.open_checkpointer(), sessions.open_threads()
    with psycopg.connect(postgres, autocommit=True) as db:
        db.execute("INSERT INTO threads SELECT md5(n::text), 'CUST-001' FROM generate_series(1, 20000) n")
        db.execute("""INSERT INTO checkpoints (thread_id, checkpoint_id, checkpoint)
            SELECT md5(n::text), s::text, '{"channel_versions": {"question": "1"}}'
            FROM generate_series(1, 20000) n, generate_series(1, 5) s""")
        db.execute("""INSERT INTO checkpoint_blobs (thread_id, channel, version, type, blob)
            SELECT md5(n::text), 'c' || s, '1', 'x', '' FROM generate_series(1, 20000) n, generate_series(1, 5) s""")
        db.execute("""INSERT INTO checkpoint_writes (thread_id, checkpoint_id, task_id, idx, channel, blob)
            SELECT md5(n::text), s::text, 't', 0, 'c', '' FROM generate_series(1, 20000) n, generate_series(1, 5) s""")
        db.execute("ANALYZE threads, checkpoints, checkpoint_blobs, checkpoint_writes")
        thread = db.execute("SELECT md5('77')").fetchone()[0]

        assert index_used(db, sessions.OWNER_SQL, thread) == {"threads_pkey"}
        latest = PostgresSaver.SELECT_SQL + "WHERE thread_id = %s AND checkpoint_ns = %s ORDER BY checkpoint_id DESC LIMIT 1"
        used = index_used(db, latest, thread, "")
        assert {"checkpoints_pkey", "checkpoint_writes_pkey"} <= used
        # Postgres may pick either: a conversation has few rows, so both are quick.
        assert used & {"checkpoint_blobs_thread_id_idx", "checkpoint_blobs_pkey"}


@needs_postgres
def test_vector_search_in_postgres_matches_the_built_in_one(postgres):
    built_in = VectorRetriever(graph.KB_DIR, HashingEmbeddings())
    PostgresVectorRetriever(graph.KB_DIR, HashingEmbeddings())
    again = PostgresVectorRetriever(graph.KB_DIR, HashingEmbeddings())  # reuses the table, adds nothing twice
    for query in ("How long does express shipping take?", "Can I return opened biscuits?", "Gold member benefits"):
        ours, theirs = again.search(query), built_in.search(query)
        assert [c.score for c in ours] == [c.score for c in theirs]
        # Chunks that tie for last place may come in either order.
        last = ours[-1].score
        assert [c for c in ours if c.score > last] == [c for c in theirs if c.score > last]
    assert all(c.score == 0 for c in again.search("???"))  # no words, so nothing is alike


@needs_postgres
def test_changed_documents_get_a_new_table_and_the_old_one_goes(postgres, tmp_path):
    import psycopg

    PostgresVectorRetriever(graph.KB_DIR, HashingEmbeddings())
    (tmp_path / "new.md").write_text("Umbrellas are sold in July.")
    found = PostgresVectorRetriever(tmp_path, HashingEmbeddings()).search("umbrellas in July")
    assert [c.source for c in found] == ["new.md"]
    with psycopg.connect(postgres) as db:
        tables = db.execute("SELECT count(*) FROM pg_tables WHERE schemaname = current_schema() AND tablename LIKE 'kb\\_%'")
        assert tables.fetchone()[0] == 1


@needs_postgres
def test_vector_search_uses_its_index_once_there_are_many_documents(postgres):
    import psycopg

    store = PostgresVectorRetriever(graph.KB_DIR, HashingEmbeddings())
    with psycopg.connect(postgres, autocommit=True) as db:
        db.execute(f"""INSERT INTO {store.table} (source, body, embedding)
            SELECT 'x.md', n::text, ARRAY(SELECT random() + n * 0 FROM generate_series(1, 512))::vector
            FROM generate_series(1, 3000) n""")
        db.execute(f"ANALYZE {store.table}")
        query = str(HashingEmbeddings().embed_query("express shipping"))
        assert index_used(db, store.search_sql, query, query, 3) == {f"{store.table}_embedding_idx"}


@needs_postgres
def test_the_web_apps_chats_files_and_cases_work_in_postgres(postgres, monkeypatch, tmp_path):
    from tests.test_portal import photo

    monkeypatch.setenv("SUPPORT_AGENT_FILES", str(tmp_path / "uploads"))
    app, kabir, asha = service(), auth("CUST-004"), auth("mgr-asha", "approver")

    def ask(question):
        file_id = app.post("/files", content=photo(), headers=kabir).json()["file_id"]
        return app.post("/chat", json={"question": question, "files": [file_id]}, headers=kabir).json(), file_id

    refund, _ = ask("I want a refund of 8000 rupees for ORD-10004")
    ticket, file_id = ask("The bedsheet from ORD-10008 arrived damaged")
    waiting = {c["kind"]: c for c in app.get("/cases", headers=asha).json()}
    assert waiting["refund"]["amount"] == 8000 and waiting["ticket"]["ref"] == ticket["ticket_id"]
    assert app.get(f"/files/{file_id}", headers=asha).status_code == 200

    app.post(f"/approvals/{refund['thread_id']}", json={"decision": "approve"}, headers=asha)
    url = f"/cases/{waiting['ticket']['case_id']}/reply"
    assert [app.post(url, json={"message": "Sorted."}, headers=asha).status_code for _ in range(2)] == [200, 409]

    restarted = service()
    assert restarted.get("/cases", headers=asha).json() == []
    assert {c["status"] for c in restarted.get("/cases?status=closed", headers=asha).json()} == {"approved", "answered"}
    chats = restarted.get("/conversations", headers=kabir).json()
    assert [c["waiting"] for c in chats] == [False, False]
    said = restarted.get(f"/chat/{ticket['thread_id']}/messages", headers=kabir).json()
    assert [m["role"] for m in said] == ["customer", "agent", "staff"] and said[0]["files"][0]["file_id"] == file_id
