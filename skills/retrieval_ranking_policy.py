"""Retrieval ranking settings and evidence contract."""

DEFAULT_RRF_K = 60
DEFAULT_VECTOR_WEIGHT = 0.5
DEFAULT_KEYWORD_WEIGHT = 0.5

RETRIEVAL_POLICY = (
    "Apply company and report metadata filters before ranking chunks. "
    "Rank semantic-query and keyword results independently, fuse with weighted RRF, "
    "and preserve each atomic entity's results separately. Return raw chunk text; "
    "for table chunks, also return table_description and table_unit."
)
