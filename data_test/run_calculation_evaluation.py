"""Run the full LangGraph QA pipeline and evaluate its numeric answers."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from langgraph_agents.integration.expansion_retrieval_solving import (
    build_expansion_retrieval_solving_graph,
)
from langgraph_agents.shared.chat_model import build_chat_model
from langgraph_agents.solving.run_log import solving_log_session

DEFAULT_DATASET = Path(__file__).with_name("calculation_questions_100.json")
DEFAULT_OUTPUT = Path(__file__).with_name("calculation_evaluation_results.jsonl")
LOGGER = logging.getLogger("calculation_evaluation")

EVALUATION_PROMPT = """
You extract the final numeric answer from a system's response to a financial
calculation question. Use the supplied gold answer only to identify the expected
unit; do not change or infer the system's result.

Return exactly one JSON object:
{
  "system_value": "decimal number using a dot, without thousands separators, or null",
  "system_unit": "the unit stated for that final value, or null",
  "reason": "brief explanation"
}

Rules:
- Extract only the final answer, not operands, intermediate values, or values
  mentioned while explaining the calculation.
- Preserve the value as stated; do not round, correct, convert, or copy the gold value.
- For percentages, return the numeric percentage (for example, 12.34 for 12.34%).
- For ratios expressed in times, return the ratio (for example, 1.25 for 1.25 lần).
- If there is no unambiguous final numeric answer, set system_value and system_unit
  to null.
""".strip()


def _parse_decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float, Decimal)):
        try:
            number = Decimal(str(value))
        except InvalidOperation:
            return None
        return number if number.is_finite() else None
    if not isinstance(value, str):
        return None

    text = value.strip().replace("\u00a0", "").replace(" ", "")
    if not text or text.lower() in {"null", "none", "n/a"}:
        return None
    if text.startswith("(") and text.endswith(")"):
        text = f"-{text[1:-1]}"
    if not re.fullmatch(r"[+-]?[\d.,]+", text):
        return None

    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        groups = text.lstrip("+-").split(",")
        if len(groups) > 1 and all(len(group) == 3 for group in groups[1:]):
            text = text.replace(",", "")
        else:
            text = text.replace(",", ".")
    elif "." in text:
        groups = text.lstrip("+-").split(".")
        if len(groups) > 1 and all(len(group) == 3 for group in groups[1:]):
            text = text.replace(".", "")

    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _clean_model_json(content: Any) -> dict[str, Any]:
    if isinstance(content, str):
        text = content.strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
        try:
            result = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"Evaluation model returned invalid JSON: {error}") from error
    elif isinstance(content, dict):
        result = content
    else:
        raise ValueError("Evaluation model returned an unsupported response type.")

    if (
        not isinstance(result, dict)
        or set(result) != {"system_value", "system_unit", "reason"}
        or not isinstance(result["reason"], str)
        or (
            result["system_value"] is not None
            and not isinstance(result["system_value"], (str, int, float))
        )
        or (
            result["system_unit"] is not None
            and not isinstance(result["system_unit"], str)
        )
    ):
        raise ValueError("Evaluation model returned an invalid response schema.")
    return result


def evaluate_answer(
    *,
    evaluator: Any,
    question: str,
    system_answer: Any,
    gold_answer: dict[str, Any],
    rounding_decimals: int,
) -> dict[str, Any]:
    """Ask the evaluator to extract the answer, then compare it exactly in Python."""

    request = {
        "question": question,
        "system_final_answer": system_answer,
        "gold_answer": gold_answer,
        "comparison_policy": (
            f"Round both numeric values to {rounding_decimals} decimal places "
            "using ROUND_HALF_UP. Exact equality after rounding is required; "
            "there is no tolerance."
        ),
    }
    response = evaluator.invoke(
        [
            SystemMessage(content=EVALUATION_PROMPT),
            HumanMessage(content=json.dumps(request, ensure_ascii=False, indent=2)),
        ]
    )
    extracted = _clean_model_json(response.content)
    system_value = _parse_decimal(extracted["system_value"])
    gold_value = _parse_decimal(gold_answer.get("value"))
    expected_unit = gold_answer.get("unit")
    system_unit = extracted["system_unit"]
    system_unit_matches = (
        isinstance(expected_unit, str)
        and isinstance(system_unit, str)
        and system_unit.strip().casefold() == expected_unit.strip().casefold()
    )

    if system_value is None or gold_value is None:
        correct = False
        normalized_system_value = None
    else:
        quantum = Decimal(1).scaleb(-rounding_decimals)
        normalized_system_value = system_value.quantize(
            quantum, rounding=ROUND_HALF_UP
        )
        normalized_gold_value = gold_value.quantize(
            quantum, rounding=ROUND_HALF_UP
        )
        correct = system_unit_matches and normalized_system_value == normalized_gold_value

    return {
        "correct": correct,
        "system_value": (
            str(normalized_system_value) if normalized_system_value is not None else None
        ),
        "system_unit": system_unit,
        "expected_value": str(gold_value) if gold_value is not None else None,
        "expected_unit": expected_unit,
        "rounding_decimals": rounding_decimals,
        "comparison": "exact_after_rounding",
        "unit_matches": system_unit_matches,
        "llm_reason": extracted["reason"],
    }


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
    if not resume or not output_path.exists():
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
    evaluator = build_chat_model(
        "evaluation",
        max_tokens=args.evaluation_max_tokens,
        json_mode=True,
    )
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
                }
            )
        except Exception as error:
            LOGGER.exception("Full workflow failed for %s", item["id"])
            record.update(
                {
                    "status": "failed",
                    "workflow_error": {
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                }
            )
        else:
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
        default=2,
        help="Maximum Reviewer rounds per question (default: 2).",
    )
    parser.add_argument(
        "--evaluation-max-tokens",
        type=int,
        default=300,
        help="Maximum response tokens for each LLM evaluation.",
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
