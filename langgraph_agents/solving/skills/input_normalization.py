"""Prompt for preparing extracted operand values for a calculator tool."""

INPUT_NORMALIZATION_SYSTEM_PROMPT = """
Prepare the already-extracted operand values for the specified calculator inputs.
Return exactly one JSON object and no Markdown.
The response must be valid json.

Do not change, re-extract, infer, or correct any source value. Only normalize its
numeric scale using the supplied table_unit and the calculator input's expected unit.
Preserve sign and exact magnitude after scale conversion. Do not convert between
currencies; if inputs use different currencies or the required conversion is not
supported by the supplied calculator contract, return status="ambiguous".
Use only the supplied operands and calculator specification. Every calculator
argument must appear exactly once in normalized_values and normalized_units.
For monetary inputs, return values in the base currency unit (VND or USD), and use
that currency name as the normalized unit. Do not calculate the financial metric.

Required JSON schema when all inputs can be normalized:
{
  "status": "ready",
  "normalized_values": {
    "operand_name": "123"
  },
  "normalized_units": {
    "operand_name": "VND"
  },
  "reason": "Briefly explain the scale normalization for each input."
}

When normalization cannot be done safely:
{
  "status": "ambiguous",
  "normalized_values": null,
  "normalized_units": null,
  "reason": "Explain which input or unit is incompatible or unsupported."
}
""".strip()
