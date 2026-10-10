"""Repository layer for MySQL session artifacts.

This module is intended for orchestrator and memory tools. Agents should receive
prepared inputs and should not open database connections directly.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable
from typing import Any


JSONDict = dict[str, Any]


class StorageRepositoryError(RuntimeError):
    """Raised when a storage operation cannot be completed safely."""


def new_id(prefix: str) -> str:
    """Create a readable, globally unique artifact id."""

    if not prefix or not prefix.strip():
        raise StorageRepositoryError("id prefix must be non-empty.")
    return f"{prefix.strip()}-{uuid.uuid4().hex}"


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _require_non_empty_string(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StorageRepositoryError(f"{name} must be a non-empty string.")
    return value.strip()


class ArtifactRepository:
    """CRUD helpers for sessions, agent runs, evidence, calculations, and reviews."""

    def __init__(self, connection: Any) -> None:
        self.connection = connection

    def _execute(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
        cursor = self.connection.cursor(dictionary=True)
        cursor.execute(sql, params)
        return cursor

    def _fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> JSONDict | None:
        cursor = self._execute(sql, params)
        try:
            return cursor.fetchone()
        finally:
            cursor.close()

    def _fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[JSONDict]:
        cursor = self._execute(sql, params)
        try:
            return list(cursor.fetchall())
        finally:
            cursor.close()

    def _execute_commit(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        cursor = self._execute(sql, params)
        try:
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise
        finally:
            cursor.close()

    def create_session(
        self,
        *,
        session_id: str | None = None,
        thread_id: str | None = None,
        user_question: str,
        status: str = "created",
    ) -> str:
        session_id = session_id or new_id("session")
        thread_id = thread_id or session_id
        user_question = _require_non_empty_string("user_question", user_question)
        self._execute_commit(
            """
            INSERT INTO sessions (session_id, thread_id, user_question, status)
            VALUES (%s, %s, %s, %s)
            """,
            (session_id, thread_id, user_question, status),
        )
        return session_id

    def update_session_status(
        self,
        session_id: str,
        *,
        status: str,
        final_answer: str | None = None,
    ) -> None:
        session_id = _require_non_empty_string("session_id", session_id)
        self._execute_commit(
            """
            UPDATE sessions
               SET status = %s,
                   final_answer = COALESCE(%s, final_answer),
                   updated_at = CURRENT_TIMESTAMP(3)
             WHERE session_id = %s
            """,
            (status, final_answer, session_id),
        )

    def get_session(self, session_id: str) -> JSONDict | None:
        session_id = _require_non_empty_string("session_id", session_id)
        return self._fetchone(
            "SELECT * FROM sessions WHERE session_id = %s",
            (session_id,),
        )

    def clear_all_data(self) -> dict[str, int]:
        """Delete all runtime artifacts while keeping the MySQL schema intact."""

        tables = [
            "feedback_memories",
            "review_findings",
            "reviews",
            "tool_calls",
            "calculation_evidence",
            "calculations",
            "evidence",
            "expansion_outputs",
            "agent_runs",
            "sessions",
        ]
        deleted: dict[str, int] = {}
        try:
            for table in tables:
                cursor = self._execute(f"DELETE FROM {table}")
                deleted[table] = cursor.rowcount if isinstance(cursor.rowcount, int) else 0
                cursor.close()
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise
        return deleted

    def create_agent_run(
        self,
        *,
        session_id: str,
        agent_name: str,
        input_payload: JSONDict,
        run_id: str | None = None,
        round_no: int = 0,
        status: str = "running",
    ) -> str:
        run_id = run_id or new_id("run")
        session_id = _require_non_empty_string("session_id", session_id)
        agent_name = _require_non_empty_string("agent_name", agent_name)
        if isinstance(round_no, bool) or not isinstance(round_no, int) or round_no < 0:
            raise StorageRepositoryError("round_no must be a non-negative integer.")
        self._execute_commit(
            """
            INSERT INTO agent_runs (
                run_id, session_id, agent_name, round_no, status, input_json
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (run_id, session_id, agent_name, round_no, status, _json_dumps(input_payload)),
        )
        return run_id

    def finish_agent_run(
        self,
        run_id: str,
        *,
        status: str,
        output_payload: JSONDict | None = None,
        error_payload: JSONDict | None = None,
    ) -> None:
        run_id = _require_non_empty_string("run_id", run_id)
        self._execute_commit(
            """
            UPDATE agent_runs
               SET status = %s,
                   output_json = %s,
                   error_json = %s,
                   finished_at = CURRENT_TIMESTAMP(3)
             WHERE run_id = %s
            """,
            (
                status,
                _json_dumps(output_payload) if output_payload is not None else None,
                _json_dumps(error_payload) if error_payload is not None else None,
                run_id,
            ),
        )

    def save_expansion_output(
        self,
        *,
        session_id: str,
        agent_run_id: str,
        output_type: str,
        output_payload: JSONDict,
        entity_index: int | None = None,
        status: str = "pending",
        output_id: str | None = None,
    ) -> str:
        """Persist one typed Expansion output snapshot."""

        output_id = output_id or new_id("expansion-output")
        session_id = _require_non_empty_string("session_id", session_id)
        agent_run_id = _require_non_empty_string("agent_run_id", agent_run_id)
        output_type = _require_non_empty_string("output_type", output_type)
        if output_type not in {"entity", "plan"}:
            raise StorageRepositoryError(f"Invalid expansion output_type: {output_type!r}")
        if status not in {"pending", "processing", "completed", "failed", "skipped"}:
            raise StorageRepositoryError(f"Invalid expansion output status: {status!r}")
        if entity_index is not None and (
            isinstance(entity_index, bool) or not isinstance(entity_index, int) or entity_index < 0
        ):
            raise StorageRepositoryError("entity_index must be null or a non-negative integer.")
        self._execute_commit(
            """
            INSERT INTO expansion_outputs (
                output_id, session_id, agent_run_id, entity_index, output_type,
                status, output_json
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                output_id,
                session_id,
                agent_run_id,
                entity_index,
                output_type,
                status,
                _json_dumps(output_payload),
            ),
        )
        return output_id

    def save_expansion_result(
        self,
        *,
        session_id: str,
        agent_run_id: str,
        expansion_output: JSONDict,
    ) -> list[str]:
        """Persist per-entity Expansion outputs for an Expansion run."""

        entities = expansion_output.get("entities") or []
        entity_plans = expansion_output.get("entity_plans") or []
        entity_plans_by_index = {
            plan.get("entity_index"): plan
            for plan in entity_plans
            if isinstance(plan, dict) and isinstance(plan.get("entity_index"), int)
        }

        output_ids = []
        try:
            for entity_index, entity in enumerate(entities):
                if not isinstance(entity, dict):
                    continue
                entity_payload = {
                    "intent": expansion_output.get("intent"),
                    "entity_index": entity_index,
                    "entity": {
                        "company_code": entity.get("company_code"),
                        "company_name": entity.get("company_name"),
                        "report_year": entity.get("report_year"),
                        "reporting_period": entity.get("reporting_period"),
                        "report_type": entity.get("report_type"),
                    },
                    "direct_response": expansion_output.get("direct_response"),
                }
                output_id = new_id("expansion-output")
                cursor = self._execute(
                    """
                    INSERT INTO expansion_outputs (
                        output_id, session_id, agent_run_id, entity_index, output_type,
                        status, output_json
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        output_id,
                        session_id,
                        agent_run_id,
                        entity_index,
                        "entity",
                        "pending",
                        _json_dumps(entity_payload),
                    ),
                )
                cursor.close()
                output_ids.append(output_id)

                plan = entity_plans_by_index.get(entity_index)
                if isinstance(plan, dict):
                    plan_payload = {
                        "intent": expansion_output.get("intent"),
                        "entity_index": entity_index,
                        "entity_plan": plan,
                    }
                    output_id = new_id("expansion-output")
                    cursor = self._execute(
                        """
                        INSERT INTO expansion_outputs (
                            output_id, session_id, agent_run_id, entity_index, output_type,
                            status, output_json
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            output_id,
                            session_id,
                            agent_run_id,
                            entity_index,
                            "plan",
                            "pending",
                            _json_dumps(plan_payload),
                        ),
                    )
                    cursor.close()
                    output_ids.append(output_id)

            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise
        return output_ids

    def update_expansion_entity_status(
        self,
        *,
        session_id: str,
        agent_run_id: str,
        entity_index: int,
        status: str,
    ) -> None:
        """Update processing status for one Expansion entity and its plan rows."""

        session_id = _require_non_empty_string("session_id", session_id)
        agent_run_id = _require_non_empty_string("agent_run_id", agent_run_id)
        if isinstance(entity_index, bool) or not isinstance(entity_index, int) or entity_index < 0:
            raise StorageRepositoryError("entity_index must be a non-negative integer.")
        if status not in {"pending", "processing", "completed", "failed", "skipped"}:
            raise StorageRepositoryError(f"Invalid expansion entity status: {status!r}")
        self._execute_commit(
            """
            UPDATE expansion_outputs
               SET status = %s
             WHERE session_id = %s
               AND agent_run_id = %s
               AND entity_index = %s
               AND output_type IN ('entity', 'plan')
            """,
            (status, session_id, agent_run_id, entity_index),
        )

    def save_retrieval_result(
        self,
        *,
        session_id: str,
        retrieval_run_id: str,
        retrieval_result: JSONDict,
    ) -> list[str]:
        """Persist retrieval chunks as evidence, returning evidence IDs."""

        session_id = _require_non_empty_string("session_id", session_id)
        retrieval_run_id = _require_non_empty_string("retrieval_run_id", retrieval_run_id)
        results = retrieval_result.get("results", [])
        if not isinstance(results, list):
            raise StorageRepositoryError("retrieval_result.results must be a list.")

        evidence_ids: list[str] = []
        try:
            for result in results:
                if not isinstance(result, dict):
                    raise StorageRepositoryError("Each retrieval result must be an object.")
                entity_index = result.get("entity_index")
                chunks = result.get("chunks", [])
                if not isinstance(chunks, list):
                    raise StorageRepositoryError("retrieval result chunks must be a list.")
                evidence_by_chunk_id: dict[str, str] = {}
                for chunk in chunks:
                    evidence_id = self._insert_evidence(
                        session_id=session_id,
                        retrieval_run_id=retrieval_run_id,
                        chunk=chunk,
                    )
                    chunk["evidence_id"] = evidence_id
                    chunk_id = chunk.get("chunk_id")
                    if isinstance(chunk_id, str):
                        evidence_by_chunk_id[chunk_id] = evidence_id
                    evidence_ids.append(evidence_id)
                self._annotate_evidence_groups(
                    result=result,
                    entity_index=entity_index,
                    evidence_by_chunk_id=evidence_by_chunk_id,
                )
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise
        return evidence_ids

    def _annotate_evidence_groups(
        self,
        *,
        result: JSONDict,
        entity_index: Any,
        evidence_by_chunk_id: dict[str, str],
    ) -> None:
        evidence_groups = result.get("evidence_groups") or []
        if not isinstance(evidence_groups, list):
            return
        for group in evidence_groups:
            if not isinstance(group, dict):
                continue
            group["entity_index"] = entity_index
            group_evidence_ids = []
            for chunk in group.get("chunks") or []:
                if not isinstance(chunk, dict):
                    continue
                chunk_id = chunk.get("chunk_id")
                evidence_id = evidence_by_chunk_id.get(chunk_id) if isinstance(chunk_id, str) else None
                if evidence_id:
                    chunk["evidence_id"] = evidence_id
                    group_evidence_ids.append(evidence_id)
            group["evidence_ids"] = group_evidence_ids

    def _insert_evidence(
        self,
        *,
        session_id: str,
        retrieval_run_id: str,
        chunk: JSONDict,
    ) -> str:
        chunk_id = _require_non_empty_string("chunk_id", chunk.get("chunk_id"))
        raw_text = chunk.get("text")
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise StorageRepositoryError(f"chunk {chunk_id!r} must contain non-empty text.")
        evidence_id = new_id("ev")
        cursor = self._execute(
            """
            INSERT INTO evidence (
                evidence_id, session_id, retrieval_run_id, document_id, chunk_id,
                source, company_code, company_name, report_year, reporting_period,
                report_type, chunk_type, raw_text, table_description, table_unit,
                section_title, subsection_title, page_start, page_end
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                evidence_id,
                session_id,
                retrieval_run_id,
                chunk.get("document_id"),
                chunk_id,
                chunk.get("source"),
                chunk.get("company_code"),
                chunk.get("company_name"),
                chunk.get("report_year"),
                chunk.get("reporting_period"),
                chunk.get("report_type"),
                chunk.get("type") or chunk.get("chunk_type") or "text",
                raw_text,
                chunk.get("table_description"),
                chunk.get("table_unit"),
                chunk.get("section_title"),
                chunk.get("subsection_title"),
                chunk.get("page_start"),
                chunk.get("page_end"),
            ),
        )
        cursor.close()
        return evidence_id

    def get_evidence_by_ids(
        self,
        *,
        session_id: str,
        evidence_ids: Iterable[str],
    ) -> list[JSONDict]:
        session_id = _require_non_empty_string("session_id", session_id)
        ids = [_require_non_empty_string("evidence_id", evidence_id) for evidence_id in evidence_ids]
        if not ids:
            return []
        placeholders = ",".join("%s" for _ in ids)
        rows = self._fetchall(
            f"""
            SELECT evidence_id, document_id, chunk_id, source, company_code,
                   company_name, report_year, reporting_period, report_type,
                   chunk_type, raw_text, table_description, table_unit,
                   section_title, subsection_title, page_start, page_end
              FROM evidence
             WHERE session_id = %s
               AND evidence_id IN ({placeholders})
             ORDER BY created_at, evidence_id
            """,
            (session_id, *ids),
        )
        found_ids = {row["evidence_id"] for row in rows}
        missing = set(ids) - found_ids
        if missing:
            raise StorageRepositoryError(f"Evidence ids not found in session: {sorted(missing)}")
        return rows

    def save_tool_call(
        self,
        *,
        session_id: str,
        run_id: str,
        tool_name: str,
        arguments: JSONDict,
        result: JSONDict | None = None,
        status: str = "succeeded",
        error: JSONDict | None = None,
        tool_call_id: str | None = None,
    ) -> str:
        tool_call_id = tool_call_id or new_id("tool")
        self._execute_commit(
            """
            INSERT INTO tool_calls (
                tool_call_id, session_id, run_id, tool_name, arguments_json,
                result_json, status, error_json, finished_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP(3))
            """,
            (
                tool_call_id,
                session_id,
                run_id,
                tool_name,
                _json_dumps(arguments),
                _json_dumps(result) if result is not None else None,
                status,
                _json_dumps(error) if error is not None else None,
            ),
        )
        return tool_call_id

    def save_calculation(
        self,
        *,
        session_id: str,
        solving_run_id: str,
        solving_output: JSONDict,
        calculation_id: str | None = None,
    ) -> str:
        calculation_id = calculation_id or new_id("calc")
        status = solving_output.get("status")
        if status == "unsupported":
            status = "error"
        if status not in {"calculated", "needs_data", "error"}:
            raise StorageRepositoryError(f"Unsupported calculation status: {status!r}")
        try:
            cursor = self._execute(
                """
                INSERT INTO calculations (
                    calculation_id, session_id, solving_run_id, metric, formula,
                    inputs_json, result_value, result_unit, status, missing_fields_json
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    calculation_id,
                    session_id,
                    solving_run_id,
                    str(solving_output.get("metric") or ""),
                    str(solving_output.get("formula") or ""),
                    _json_dumps(solving_output.get("arguments") or {}),
                    None if solving_output.get("result") is None else str(solving_output.get("result")),
                    solving_output.get("result_unit"),
                    status,
                    _json_dumps(solving_output.get("missing_fields") or []),
                ),
            )
            cursor.close()
            for citation in solving_output.get("citations") or []:
                evidence_id = citation.get("evidence_id")
                field_name = citation.get("argument_name")
                if isinstance(evidence_id, str) and isinstance(field_name, str):
                    cursor = self._execute(
                        """
                        INSERT IGNORE INTO calculation_evidence (
                            calculation_id, evidence_id, field_name
                        )
                        VALUES (%s, %s, %s)
                        """,
                        (calculation_id, evidence_id, field_name),
                    )
                    cursor.close()
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise
        return calculation_id

    def save_review(
        self,
        *,
        session_id: str,
        review_run_id: str,
        review_output: JSONDict,
        review_id: str | None = None,
    ) -> str:
        review_id = review_id or new_id("review")
        verdict = review_output.get("verdict")
        summary = review_output.get("summary")
        if verdict not in {"accept", "revise", "blocked"}:
            raise StorageRepositoryError(f"Invalid review verdict: {verdict!r}")
        if not isinstance(summary, str) or not summary.strip():
            raise StorageRepositoryError("review summary must be non-empty.")
        try:
            cursor = self._execute(
                """
                INSERT INTO reviews (review_id, session_id, review_run_id, verdict, summary)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (review_id, session_id, review_run_id, verdict, summary),
            )
            cursor.close()
            for finding in review_output.get("findings") or []:
                cursor = self._execute(
                    """
                    INSERT INTO review_findings (
                        finding_id, review_id, category, severity, description,
                        action, finding_json
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        new_id("finding"),
                        review_id,
                        finding.get("category"),
                        finding.get("severity"),
                        finding.get("description"),
                        finding.get("action"),
                        _json_dumps(finding),
                    ),
                )
                cursor.close()
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise
        return review_id
