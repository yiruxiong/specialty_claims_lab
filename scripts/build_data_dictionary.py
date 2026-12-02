"""Regenerate docs/data_dictionary.md from the canonical table contracts (single source of truth)."""

from pathlib import Path

from specialty_claims_lab.data.schemas import SCHEMAS

HEADER = """# Data dictionary

Generated from `specialty_claims_lab.data.schemas` by `scripts/build_data_dictionary.py`; do not edit by hand.
All tables are **synthetic**. Monetary amounts are GBP-equivalent; claim amounts are *our share*
unless the column name says `_100` (100% of the risk).

Columns listed are the *contracted* minimum: tables may carry additional columns (see the generator).
"""

if __name__ == "__main__":
    body = "\n\n".join(s.to_markdown() for s in SCHEMAS.values())
    Path("docs/data_dictionary.md").write_text(HEADER + "\n" + body + "\n")
    print("wrote docs/data_dictionary.md")
