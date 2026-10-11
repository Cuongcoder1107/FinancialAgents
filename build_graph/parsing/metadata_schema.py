"""Input/output contract for the metadata extraction agent."""

from build_graph.common.schema import VALID_PERIODS, VALID_REPORT_TYPES

METADATA_REQUIRED_KEYS = {
    "report_type",
    "reporting_period",
    "report_year",
    "company_name",
    "stock_symbol",
}

TABLE_DESCRIPTION_REQUIRED_KEYS = {"table_description", "table_unit"}

__all__ = [
    "METADATA_REQUIRED_KEYS",
    "TABLE_DESCRIPTION_REQUIRED_KEYS",
    "VALID_PERIODS",
    "VALID_REPORT_TYPES",
]
