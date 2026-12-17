"""
Generate the metadata stage QC report from the per-session summaries
(written by extract_metadata.py): a warning box listing every sidecar that
needs attention, then one table per session of what was added to each sidecar.
"""

# ruff: noqa: E402

import html
import json
from pathlib import Path

from lib import utils

log_file = snakemake.log[0] if snakemake.log else None
logger = utils.setup_logger(log_file)

STYLE = """
body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }
h1 { color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }
h2 { color: #34495e; border-bottom: 2px solid #95a5a6; padding-bottom: 5px;
     margin-top: 30px; }
.warning-box { background-color: #fdecea; border-left: 6px solid #e74c3c;
               padding: 15px; border-radius: 5px; margin: 10px 0; }
.ok-box { background-color: #eafaf1; border-left: 6px solid #27ae60;
          padding: 15px; border-radius: 5px; margin: 10px 0; }
table { border-collapse: collapse; width: 100%; background-color: white; }
th, td { border: 1px solid #ddd; padding: 6px 8px; text-align: left;
         font-size: 0.9em; vertical-align: top; }
th { background-color: #3498db; color: white; }
.warn { color: #e74c3c; font-weight: bold; }
.note { color: #7f8c8d; }
"""


def esc_list(items):
    return html.escape(", ".join(items))


def session_section(summary):
    name = f"sub-{summary['subject']} ses-{summary['session']}"
    entries = summary["sidecars"]
    rows = []
    for e in entries:
        if e["status"] != "updated" and not e["warnings"]:
            continue
        messages = [f"<div class='warn'>{html.escape(w)}</div>" for w in e["warnings"]]
        messages += [f"<div class='note'>{html.escape(n)}</div>" for n in e["notes"]]
        rows.append(
            f"<tr><td>{html.escape(e['file'])}</td><td>{e['series_number']}</td>"
            f"<td>{esc_list(e['fields'])}</td><td>{esc_list(e['files'])}</td>"
            f"<td>{''.join(messages)}</td></tr>"
        )
    n_other = sum(e["status"] != "updated" and not e["warnings"] for e in entries)
    body = f"<h2 id='{html.escape(name)}'>{html.escape(name)}</h2>"
    body += f"<p>DICOMs: {esc_list(Path(t).name for t in summary['tar_files'])}</p>"
    if rows:
        body += (
            "<table><tr><th>Sidecar</th><th>Series</th><th>Fields added</th>"
            "<th>Side files</th><th>Warnings / notes</th></tr>"
            + "".join(rows)
            + "</table>"
        )
    if n_other:
        body += (
            f"<p>{n_other} sidecar(s) not from Bruker enhanced DICOMs; "
            "left unchanged.</p>"
        )
    return body


def main():
    summaries = [json.loads(Path(f).read_text()) for f in snakemake.input.summaries]
    warnings = [
        f"<li>sub-{s['subject']} ses-{s['session']}: {html.escape(e['file'])}: "
        f"{html.escape(w)}</li>"
        for s in summaries
        for e in s["sidecars"]
        for w in e["warnings"]
    ]
    if warnings:
        box = (
            "<div class='warning-box'><b>Sidecars that need attention</b><ul>"
            + "".join(warnings)
            + "</ul></div>"
        )
    else:
        box = "<div class='ok-box'>No warnings.</div>"
    body = "<h1>Metadata stage QC</h1>" + box
    body += "".join(session_section(s) for s in summaries)
    Path(snakemake.output.html_report).write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>Metadata stage QC</title><style>{STYLE}</style></head>"
        f"<body>{body}</body></html>"
    )


main()
