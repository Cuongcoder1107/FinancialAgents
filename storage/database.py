"""Initialize and connect to the MySQL session artifact store."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
PROJECT_DIR = Path(__file__).resolve().parents[1]


def _load_dotenv() -> None:
    dotenv_path = PROJECT_DIR / ".env"
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def mysql_config() -> dict[str, Any]:
    """Return MySQL connection settings from environment variables."""

    _load_dotenv()
    database = os.getenv("MYSQL_DATABASE") or os.getenv("MYSQL_DB")
    user = os.getenv("MYSQL_USER")
    if not database:
        raise RuntimeError("MYSQL_DATABASE is not configured.")
    if not user:
        raise RuntimeError("MYSQL_USER is not configured.")
    return {
        "host": os.getenv("MYSQL_HOST", "127.0.0.1").strip(),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
        "database": database.strip(),
        "user": user.strip(),
        "password": os.getenv("MYSQL_PASSWORD", ""),
        "charset": os.getenv("MYSQL_CHARSET", "utf8mb4").strip(),
        "use_unicode": True,
        "autocommit": False,
    }


def storage_label() -> str:
    config = mysql_config()
    return f"mysql://{config['host']}:{config['port']}/{config['database']}"


DEFAULT_DATABASE_PATH = storage_label()


SCHEMA_SQL = [
    """
    CREATE TABLE IF NOT EXISTS sessions (
        session_id VARCHAR(80) PRIMARY KEY,
        thread_id VARCHAR(160) NOT NULL UNIQUE,
        user_question TEXT NOT NULL,
        status ENUM('created', 'running', 'completed', 'blocked', 'failed', 'cancelled')
            NOT NULL DEFAULT 'created',
        final_answer TEXT,
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3)
            ON UPDATE CURRENT_TIMESTAMP(3)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS agent_runs (
        run_id VARCHAR(80) PRIMARY KEY,
        session_id VARCHAR(80) NOT NULL,
        agent_name VARCHAR(80) NOT NULL,
        round_no INT NOT NULL DEFAULT 0,
        status ENUM('running', 'completed', 'failed', 'skipped') NOT NULL DEFAULT 'running',
        input_json JSON NOT NULL,
        output_json JSON NULL,
        error_json JSON NULL,
        started_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        finished_at DATETIME(3) NULL,
        CONSTRAINT chk_agent_runs_round_no CHECK (round_no >= 0),
        CONSTRAINT fk_agent_runs_session
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS evidence (
        evidence_id VARCHAR(80) PRIMARY KEY,
        session_id VARCHAR(80) NOT NULL,
        retrieval_run_id VARCHAR(80) NOT NULL,
        document_id VARCHAR(128),
        chunk_id VARCHAR(160) NOT NULL,
        source TEXT,
        company_code VARCHAR(32),
        company_name TEXT,
        report_year INT,
        reporting_period VARCHAR(32),
        report_type VARCHAR(32),
        chunk_type VARCHAR(32) NOT NULL,
        raw_text LONGTEXT NOT NULL,
        table_description TEXT,
        table_unit VARCHAR(128),
        section_title TEXT,
        subsection_title TEXT,
        page_start INT,
        page_end INT,
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        CONSTRAINT chk_evidence_report_year
            CHECK (report_year IS NULL OR report_year BETWEEN 1900 AND 2100),
        CONSTRAINT fk_evidence_session
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            ON DELETE CASCADE,
        CONSTRAINT fk_evidence_retrieval_run
            FOREIGN KEY (retrieval_run_id) REFERENCES agent_runs(run_id)
            ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS expansion_outputs (
        output_id VARCHAR(80) PRIMARY KEY,
        session_id VARCHAR(80) NOT NULL,
        agent_run_id VARCHAR(80) NOT NULL,
        entity_index INT NULL,
        output_type ENUM('entity', 'plan') NOT NULL,
        status ENUM('pending', 'processing', 'completed', 'failed', 'skipped')
            NOT NULL DEFAULT 'pending',
        output_json JSON NOT NULL,
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        CONSTRAINT chk_expansion_outputs_entity_index
            CHECK (entity_index IS NULL OR entity_index >= 0),
        CONSTRAINT fk_expansion_outputs_session
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            ON DELETE CASCADE,
        CONSTRAINT fk_expansion_outputs_agent_run
            FOREIGN KEY (agent_run_id) REFERENCES agent_runs(run_id)
            ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS retrieval_hits (
        hit_id VARCHAR(80) PRIMARY KEY,
        session_id VARCHAR(80) NOT NULL,
        retrieval_run_id VARCHAR(80) NOT NULL,
        evidence_id VARCHAR(80) NOT NULL,
        entity_json JSON NOT NULL,
        vector_score DOUBLE,
        vector_rank INT,
        keyword_score INT NOT NULL DEFAULT 0,
        keyword_rank INT,
        rrf_score DOUBLE NOT NULL,
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        CONSTRAINT fk_retrieval_hits_session
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            ON DELETE CASCADE,
        CONSTRAINT fk_retrieval_hits_run
            FOREIGN KEY (retrieval_run_id) REFERENCES agent_runs(run_id)
            ON DELETE CASCADE,
        CONSTRAINT fk_retrieval_hits_evidence
            FOREIGN KEY (evidence_id) REFERENCES evidence(evidence_id)
            ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS calculations (
        calculation_id VARCHAR(80) PRIMARY KEY,
        session_id VARCHAR(80) NOT NULL,
        solving_run_id VARCHAR(80) NOT NULL,
        metric VARCHAR(160) NOT NULL,
        formula TEXT NOT NULL,
        inputs_json JSON NOT NULL,
        result_value VARCHAR(160),
        result_unit VARCHAR(80),
        status ENUM('calculated', 'needs_data', 'error') NOT NULL,
        missing_fields_json JSON NOT NULL,
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        CONSTRAINT fk_calculations_session
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            ON DELETE CASCADE,
        CONSTRAINT fk_calculations_solving_run
            FOREIGN KEY (solving_run_id) REFERENCES agent_runs(run_id)
            ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS calculation_evidence (
        calculation_id VARCHAR(80) NOT NULL,
        evidence_id VARCHAR(80) NOT NULL,
        field_name VARCHAR(160) NOT NULL,
        PRIMARY KEY (calculation_id, evidence_id, field_name),
        CONSTRAINT fk_calculation_evidence_calculation
            FOREIGN KEY (calculation_id) REFERENCES calculations(calculation_id)
            ON DELETE CASCADE,
        CONSTRAINT fk_calculation_evidence_evidence
            FOREIGN KEY (evidence_id) REFERENCES evidence(evidence_id)
            ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS tool_calls (
        tool_call_id VARCHAR(80) PRIMARY KEY,
        session_id VARCHAR(80) NOT NULL,
        run_id VARCHAR(80) NOT NULL,
        tool_name VARCHAR(160) NOT NULL,
        arguments_json JSON NOT NULL,
        result_json JSON NULL,
        status ENUM('running', 'succeeded', 'failed') NOT NULL,
        error_json JSON NULL,
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        finished_at DATETIME(3) NULL,
        CONSTRAINT fk_tool_calls_session
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            ON DELETE CASCADE,
        CONSTRAINT fk_tool_calls_run
            FOREIGN KEY (run_id) REFERENCES agent_runs(run_id)
            ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS reviews (
        review_id VARCHAR(80) PRIMARY KEY,
        session_id VARCHAR(80) NOT NULL,
        review_run_id VARCHAR(80) NOT NULL,
        verdict ENUM('accept', 'revise', 'blocked') NOT NULL,
        summary TEXT NOT NULL,
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        CONSTRAINT fk_reviews_session
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            ON DELETE CASCADE,
        CONSTRAINT fk_reviews_run
            FOREIGN KEY (review_run_id) REFERENCES agent_runs(run_id)
            ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS review_findings (
        finding_id VARCHAR(80) PRIMARY KEY,
        review_id VARCHAR(80) NOT NULL,
        category VARCHAR(160) NOT NULL,
        severity ENUM('blocking', 'warning') NOT NULL,
        description TEXT NOT NULL,
        action VARCHAR(160) NOT NULL,
        finding_json JSON NOT NULL,
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        CONSTRAINT fk_review_findings_review
            FOREIGN KEY (review_id) REFERENCES reviews(review_id)
            ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS feedback_memories (
        memory_id VARCHAR(80) PRIMARY KEY,
        session_id VARCHAR(80),
        source_finding_id VARCHAR(80),
        scope ENUM('session', 'global') NOT NULL,
        status ENUM('candidate', 'approved', 'rejected', 'superseded')
            NOT NULL DEFAULT 'candidate',
        version INT NOT NULL DEFAULT 1,
        content_json JSON NOT NULL,
        approved_at DATETIME(3),
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        CONSTRAINT chk_feedback_version CHECK (version > 0),
        CONSTRAINT chk_feedback_global_session CHECK (scope != 'global' OR session_id IS NULL),
        CONSTRAINT fk_feedback_session
            FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            ON DELETE CASCADE,
        CONSTRAINT fk_feedback_finding
            FOREIGN KEY (source_finding_id) REFERENCES review_findings(finding_id)
            ON DELETE SET NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci
    """,
]

INDEX_SQL = [
    "CREATE INDEX idx_agent_runs_session_agent_round ON agent_runs(session_id, agent_name, round_no)",
    "CREATE INDEX idx_expansion_outputs_session_type ON expansion_outputs(session_id, output_type)",
    "CREATE INDEX idx_expansion_outputs_session_entity_status ON expansion_outputs(session_id, entity_index, status)",
    "CREATE INDEX idx_expansion_outputs_run_type ON expansion_outputs(agent_run_id, output_type)",
    "CREATE INDEX idx_evidence_session_run ON evidence(session_id, retrieval_run_id)",
    "CREATE INDEX idx_evidence_session_chunk ON evidence(session_id, chunk_id)",
    "CREATE INDEX idx_retrieval_hits_session_run_score ON retrieval_hits(session_id, retrieval_run_id, rrf_score DESC)",
    "CREATE INDEX idx_calculations_session_metric_created ON calculations(session_id, metric, created_at)",
    "CREATE INDEX idx_tool_calls_session_run ON tool_calls(session_id, run_id)",
    "CREATE INDEX idx_reviews_session_verdict_created ON reviews(session_id, verdict, created_at)",
    "CREATE INDEX idx_review_findings_review_severity ON review_findings(review_id, severity)",
    "CREATE INDEX idx_feedback_memories_scope_status_created ON feedback_memories(scope, status, created_at)",
]

DROP_INDEX_SQL = [
    ("expansion_outputs", "idx_expansion_outputs_thread_type"),
]

DROP_COLUMN_SQL = [
    ("expansion_outputs", "thread_id"),
    ("expansion_outputs", "updated_at"),
    ("calculations", "formula_version"),
]

ADD_COLUMN_SQL = [
    (
        "expansion_outputs",
        "entity_index",
        "ALTER TABLE expansion_outputs ADD COLUMN entity_index INT NULL AFTER agent_run_id",
    ),
    (
        "expansion_outputs",
        "status",
        """
        ALTER TABLE expansion_outputs
            ADD COLUMN status ENUM('pending', 'processing', 'completed', 'failed', 'skipped')
            NOT NULL DEFAULT 'pending'
            AFTER output_type
        """,
    ),
]

MODIFY_COLUMN_SQL = [
    "DELETE FROM expansion_outputs WHERE output_type = 'final'",
    """
    ALTER TABLE expansion_outputs
        MODIFY COLUMN output_type ENUM('entity', 'plan') NOT NULL
    """,
    """
    ALTER TABLE expansion_outputs
        MODIFY COLUMN status ENUM('pending', 'processing', 'completed', 'failed', 'skipped')
        NOT NULL DEFAULT 'pending'
    """,
]

REQUIRED_TABLES = {
    "sessions",
    "agent_runs",
    "expansion_outputs",
    "evidence",
    "retrieval_hits",
    "calculations",
    "calculation_evidence",
    "tool_calls",
    "reviews",
    "review_findings",
    "feedback_memories",
}


def connect_database(db_path: str | Path | None = None) -> Any:
    """Open a MySQL connection; callers own and must close it."""

    try:
        import mysql.connector
    except ImportError as error:
        raise RuntimeError(
            "Missing dependency: install mysql-connector-python in the project .venv."
        ) from error

    return mysql.connector.connect(**mysql_config())


def _index_exists(cursor: Any, index_name: str) -> bool:
    cursor.execute(
        """
        SELECT 1
          FROM information_schema.statistics
         WHERE table_schema = DATABASE()
           AND index_name = %s
         LIMIT 1
        """,
        (index_name,),
    )
    return cursor.fetchone() is not None


def _column_exists(cursor: Any, table_name: str, column_name: str) -> bool:
    cursor.execute(
        """
        SELECT 1
          FROM information_schema.columns
         WHERE table_schema = DATABASE()
           AND table_name = %s
           AND column_name = %s
         LIMIT 1
        """,
        (table_name, column_name),
    )
    return cursor.fetchone() is not None


def _apply_slim_schema_migrations(cursor: Any) -> None:
    """Keep the mutable development schema aligned with the current base design."""

    for table_name, index_name in DROP_INDEX_SQL:
        if _index_exists(cursor, index_name):
            cursor.execute(f"DROP INDEX {index_name} ON {table_name}")
    for table_name, column_name in DROP_COLUMN_SQL:
        if _column_exists(cursor, table_name, column_name):
            cursor.execute(f"ALTER TABLE {table_name} DROP COLUMN {column_name}")
    for table_name, column_name, statement in ADD_COLUMN_SQL:
        if not _column_exists(cursor, table_name, column_name):
            cursor.execute(statement)
    if _column_exists(cursor, "expansion_outputs", "status"):
        for statement in MODIFY_COLUMN_SQL:
            cursor.execute(statement)


def initialize_database(db_path: str | Path | None = None) -> str:
    """Create the MySQL application schema idempotently and return a storage label."""

    connection = connect_database()
    try:
        cursor = connection.cursor()
        try:
            for statement in SCHEMA_SQL:
                cursor.execute(statement)
            _apply_slim_schema_migrations(cursor)
            for statement in INDEX_SQL:
                index_name = statement.split()[2]
                if not _index_exists(cursor, index_name):
                    cursor.execute(statement)
            existing_tables = set()
            cursor.execute(
                """
                SELECT table_name
                  FROM information_schema.tables
                 WHERE table_schema = DATABASE()
                """
            )
            for row in cursor.fetchall():
                existing_tables.add(row[0])
            missing_tables = REQUIRED_TABLES - existing_tables
            if missing_tables:
                raise RuntimeError(f"Database is missing required tables: {sorted(missing_tables)}")
            connection.commit()
        finally:
            cursor.close()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return storage_label()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    label = initialize_database()
    print(f"Initialized MySQL database: {label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
