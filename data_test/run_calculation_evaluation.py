"""Run and evaluate the QA pipeline, recording timings and Reviewer retries."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from langgraph_agents.integration.expansion_retrieval_solving import (
    build_expansion_retrieval_solving_graph,
)
from langgraph_agents.solving.run_log import solving_log_session
from data_test.llm_judge import JUDGE_VERSION, LLMJudge

DEFAULT_DATASET = Path(__file__).with_name("calculation_questions_100.json")
DEFAULT_OUTPUT = Path(__file__).with_name("calculation_evaluation_results.jsonl")
LOGGER = logging.getLogger("calculation_evaluation")

def evaluate_answer(
    *,
    evaluator: Any,
    question: str,
    system_answer: Any,
    gold_answer: dict[str, Any],
    rounding_decimals: int,
) -> dict[str, Any]:
    return evaluator.evaluate(
        question=question, system_answer=system_answer,
        gold_answer=gold_answer, rounding_decimals=rounding_decimals,
    )


def _load_dataset(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(dataset, dict) or not isinstance(dataset.get("items"), list):
        raise ValueError(f"Dataset must contain an items array: {path}")
    items = dataset["items"]
    if not items or any(
        not isinstance(item, dict)
        or not isinstance(item.get("id"), str)
        or not isinstance(item.get("question"), str)
        or not isinstance(item.get("answer"), dict)
        for item in items
    ):
        raise ValueError("Every dataset item must contain id, question, and answer.")
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("Dataset item IDs must be unique.")
    return dataset, items


def _load_completed_ids(output_path: Path, *, resume: bool) -> set[str]:
    if not output_path.exists():
        return set()
    completed: set[str] = set()
    with output_path.open("r", encoding="utf-8") as output_file:
        for line_number, line in enumerate(output_file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSONL at {output_path}:{line_number}: {error}"
                ) from error
            if (
                record.get("status") == "completed"
                and record.get("evaluation_status") == "completed"
            ):
                if record.get("llm_evaluation", {}).get("judge_version") != JUDGE_VERSION:
                    raise ValueError("Existing output uses another evaluation method; use a new output file.")
                if resume:
                    completed.add(record["id"])
    return completed


def _append_record(output_path: Path, record: dict[str, Any]) -> None:
    with output_path.open("a", encoding="utf-8", newline="\n") as output_file:
        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        output_file.flush()


def _print_summary(output_path: Path) -> None:
    latest_by_id: dict[str, dict[str, Any]] = {}
    with output_path.open("r", encoding="utf-8") as output_file:
        for line in output_file:
            if line.strip():
                record = json.loads(line)
                latest_by_id[record["id"]] = record

    completed = [
        record
        for record in latest_by_id.values()
        if record.get("status") == "completed"
        and record.get("evaluation_status") == "completed"
    ]
    failed = len(latest_by_id) - len(completed)
    correct = sum(record["llm_evaluation"]["correct"] for record in completed)
    accuracy = correct / len(completed) if completed else 0.0
    print(
        f"evaluated={len(completed)}, not_evaluated={failed}, "
        f"correct={correct}, accuracy={accuracy:.2%}"
    )


def run(args: argparse.Namespace) -> int:
    dataset, items = _load_dataset(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed_ids = _load_completed_ids(args.output, resume=args.resume)
    pending = [item for item in items if item["id"] not in completed_ids]
    if args.limit is not None:
        pending = pending[: args.limit]

    if not pending:
        print("No pending questions. Use --resume false or a different output file to rerun.")
        return 0

    graph = build_expansion_retrieval_solving_graph(
        max_review_rounds=args.max_review_rounds
    )
    evaluator = LLMJudge(max_tokens=args.evaluation_max_tokens)
    rounding_decimals = int(
        dataset.get("answer_policy", {}).get("rounding_decimals", 2)
    )

    LOGGER.info(
        "Running %s of %s questions; result file: %s",
        len(pending),
        len(items),
        args.output,
    )
    for index, item in enumerate(pending, 1):
        LOGGER.info("[%s/%s] %s %s", index, len(pending), item["id"], item["metric"])
        record: dict[str, Any] = {
            "id": item["id"],
            "company_code": item.get("company_code"),
            "report_year": item.get("report_year"),
            "metric": item.get("metric"),
            "question": item["question"],
            "gold_answer": item["answer"],
        }
        started = time.monotonic()
        try:
            with solving_log_session():
                result = graph.invoke({"question": item["question"]})["result"]
            system_answer = result.get("answer")
            record.update(
                {
                    "status": "completed",
                    "system_answer": system_answer,
                    "review_status": result.get("review_status"),
                    "final_answer_review_status": result.get(
                        "final_answer_review_status"
                    ),
                    "system_citations": result.get("citations", []),
                    "pipeline_result": result,
                    "review_rounds": len(result["review_history"]),
                    "retry_count": sum(
                        review["decision"] == "retry"
                        for review in result["review_history"]
                    ),
                }
            )
        except Exception as error:
            LOGGER.exception("Full workflow failed for %s", item["id"])
            record.update(
                {
                    "status": "failed",
                    "review_rounds": None,
                    "retry_count": None,
                    "workflow_error": {
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                }
            )
        finally:
            record["pipeline_seconds"] = round(time.monotonic() - started, 2)
        if record["status"] == "completed":
            evaluation_started = time.monotonic()
            try:
                record["llm_evaluation"] = evaluate_answer(
                    evaluator=evaluator,
                    question=item["question"],
                    system_answer=system_answer,
                    gold_answer=item["answer"],
                    rounding_decimals=rounding_decimals,
                )
                record["evaluation_status"] = "completed"
            except Exception as error:
                LOGGER.exception("LLM evaluation failed for %s", item["id"])
                record["evaluation_status"] = "failed"
                record["evaluation_error"] = {
                    "type": type(error).__name__,
                    "message": str(error),
                }
            finally:
                record["evaluation_seconds"] = round(
                    time.monotonic() - evaluation_started, 2
                )
        record["elapsed_seconds"] = round(time.monotonic() - started, 2)
        _append_record(args.output, record)

    print(f"Results appended to {args.output}")
    _print_summary(args.output)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run Expansion → Retrieval → Solving/Generation → Reviewer for each "
            "calculation question, then evaluate the numeric final answer."
        )
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-review-rounds",
        type=int,
        default=3,
        help="Maximum Reviewer rounds per entity (default: 3).",
    )
    parser.add_argument(
        "--evaluation-max-tokens",
        type=int,
        default=500,
        help="Maximum response tokens for each LLM evaluation (default: 500).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N pending questions, useful for a smoke test.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip IDs already present in the JSONL output (default: enabled).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable detailed logs from the graph and retrieval components.",
    )
    args = parser.parse_args()
    if not 1 <= args.max_review_rounds <= 5:
        parser.error("--max-review-rounds must be between 1 and 5.")
    if args.evaluation_max_tokens < 1:
        parser.error("--evaluation-max-tokens must be a positive integer.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer.")

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
