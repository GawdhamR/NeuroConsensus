from __future__ import annotations

import csv
import io
import json
from typing import Iterable

DANGEROUS_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value) -> str:
    if value is None:
        return ""
    # Formula injection is a string-cell threat. Numeric negatives must remain numeric text.
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    text = str(value)
    if text.startswith(DANGEROUS_PREFIXES):
        return "'" + text
    return text


def rows_to_safe_csv(rows: Iterable[dict]) -> bytes:
    data = list(rows)
    if not data:
        return b""
    fields = list(data[0].keys())
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow({k: sanitize_csv_cell(row.get(k)) for k in fields})
    return out.getvalue().encode("utf-8")


def reproducible_html_report(summary: dict, limitations: list[str]) -> bytes:
    payload = json.dumps(summary, sort_keys=True, indent=2)
    limitations_html = "".join(f"<li>{sanitize_csv_cell(x)}</li>" for x in limitations)
    return f"""<!doctype html><meta charset='utf-8'><title>NeuroConsensus Research Report</title>
<h1>NeuroConsensus research report</h1><p><strong>Research use only — not diagnostic and not for surgical recommendations.</strong></p>
<pre>{payload}</pre><h2>Limitations</h2><ul>{limitations_html}</ul>""".encode("utf-8")
