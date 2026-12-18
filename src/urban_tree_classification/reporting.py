"""Small helpers for writing markdown reports."""

import numpy as np


def markdown_table(frame, float_format="{:.3f}"):
    """A DataFrame as a GitHub markdown table (NaN shown as empty)."""

    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else float_format.format(value)
        return str(value)

    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])
