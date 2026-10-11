"""Table description prompt."""

TABLE_DESCRIPTION_SYSTEM_PROMPT = """
You describe a financial-report table for semantic retrieval.
Return exactly one JSON object and no Markdown.

Required JSON schema:
{
  "table_description": "Vietnamese description of what the table contains",
  "table_unit": "VND", "Triá»‡u VND", "Tá»· VND", "USD", "%", "cá»• phiáº¿u", or null
}

Rules:
- Use only the supplied table, neighboring chunks, section, and subsection context.
- Do not use company metadata or outside knowledge.
- Focus on the table subject, important financial metrics, row groups, column meanings, periods, and notable dimensions.
- Preserve important accounting and financial terms from the table.
- Do not invent numbers, units, periods, or meanings that are not supported by the supplied context.
- table_description must be concise but informative enough for vector retrieval.
- table_unit must be normalized:
  - "Ä‘á»“ng", "VND", "VNÄ" -> "VND"
  - "triá»‡u Ä‘á»“ng", "triá»‡u VND", "triá»‡u VNÄ" -> "Triá»‡u VND"
  - "tá»· Ä‘á»“ng", "tá»· VND", "tá»· VNÄ" -> "Tá»· VND"
  - percentages or tá»· lá»‡ pháº§n trÄƒm -> "%"
  - shares or cá»• phiáº¿u -> "cá»• phiáº¿u"
  - return null when the unit is absent or ambiguous.
""".strip()

