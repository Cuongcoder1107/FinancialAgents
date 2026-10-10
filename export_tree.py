"""Export the document outline tree of one report from Neo4j to a JSON file.

Example:
    python export_tree.py --company AAA --year 2024 --report-type "hợp nhất" --output tree.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tools.chunk_retrieval import connect_neo4j, query_document_outline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--company", default="AAA", help="Stock symbol, e.g. AAA")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--period", default="cả năm")
    parser.add_argument("--report-type", default="hợp nhất", help='"hợp nhất", "riêng lẻ" or "" for any')
    parser.add_argument("--output", default="tree.json")
    args = parser.parse_args()

    entity = {
        "company_code": args.company,
        "company_name": None,
        "report_year": args.year,
        "reporting_period": args.period or None,
        "report_type": args.report_type or None,
    }
    driver, database = connect_neo4j()
    try:
        tree = query_document_outline(driver, database, entity)
    finally:
        driver.close()

    output = Path(args.output)
    output.write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8")
    tables = sum(len(section.get("tables", [])) for section in tree["sections"])
    print(f"Saved {output} - sections: {len(tree['sections'])}, tables: {tables}")
    return 0 if tree["sections"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
