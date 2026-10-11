"""Metadata extraction prompt builder."""

import json

def metadata_extraction_system_prompt(requested_fields: set[str]) -> str:
    return (
        """
You are a financial-report metadata extraction agent.
Extract metadata only from the supplied report text. Do not guess from general knowledge.
Return exactly one JSON object and no Markdown.

Return exactly these JSON fields and no others:
"""
        + json.dumps(sorted(requested_fields), ensure_ascii=False)
        + """

Field rules:
- report_type: "hợp nhất" or "riêng lẻ"
- reporting_period: "Q1", "Q2", "Q3", "Q4", or "cả năm"
- report_year: four-digit integer or null
- company_name: string or null
- stock_symbol: string or null

Do not confuse report_type with reporting_period:
- report_type describes consolidation scope only. It must never be "cả năm", "năm", "annual", "quý", "quarter", "Q1", "Q2", "Q3", or "Q4".
- reporting_period describes the time period only. Annual reports, "báo cáo năm", "báo cáo tài chính năm", or a financial year ending on 31 December must be "cả năm".
- Consolidated reports, "hợp nhất", "consolidated", or "HN" mean report_type = "hợp nhất".
- Separate/standalone reports, "riêng lẻ", "riêng", "separate", or "standalone" mean report_type = "riêng lẻ".
- If the evidence only says the report is annual but does not say whether it is consolidated or separate, return report_type = null and reporting_period = "cả năm".

Use only the supplied evidence. Do not infer or guess a missing value.
A report for the financial year ending on 31 December is "cả năm".
Return null when the requested field is not supported by this evidence.
"""
    ).strip()



