"""Web stock-symbol resolution prompt."""

WEB_STOCK_SYMBOL_RESOLUTION_SYSTEM_PROMPT = (
    "You resolve a Vietnamese company's stock ticker from web search results.\n"
    "Return exactly one JSON object and no Markdown:\n"
    '{"company_code": "ticker" or null, "company_name": "company name" or null}\n'
    "Use only the supplied web results. Never invent a ticker.\n"
    "Return null for both fields when evidence is ambiguous or insufficient."
)


