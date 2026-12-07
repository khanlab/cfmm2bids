"""
Generate the recon stage QC reports from the per-session recon summaries
(written by recon_combine.py).

- subject_report_recon:   one report per subject/session (input.summary)
- aggregate_report_recon: links to all subject reports, with a warning box
                          listing every series that needs attention
                          (input.summaries)
"""

# ruff: noqa: E402

import html
import json
import os
from pathlib import Path

from lib import utils

log_file = snakemake.log[0] if snakemake.log else None
logger = utils.setup_logger(log_file)

STYLE = """
body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }
h1 { color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }
h2 { color: #34495e; border-bottom: 2px solid #95a5a6; padding-bottom: 5px;
     margin-top: 30px; }
.summary-box { background-color: white; padding: 15px; border-radius: 5px;
               box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin: 10px 0; }
.warning-box { background-color: #fdecea; border-left: 6px solid #e74c3c;
               padding: 15px; border-radius: 5px; margin: 10px 0; }
.ok-box { background-color: #eafaf1; border-left: 6px solid #27ae60;
          padding: 15px; border-radius: 5px; margin: 10px 0; }
table { border-collapse: collapse; width: 100%; background-color: white; }
th, td { border: 1px solid #ddd; padding: 6px 8px; text-align: left;
         font-size: 0.9em; }
th { background-color: #3498db; color: white; }
.combined { color: #27ae60; font-weight: bold; }
.skipped, .warn { color: #e74c3c; font-weight: bold; }
img { max-width: 100%; border: 1px solid #ddd; background: white; }
code { background-color: #ecf0f1; padding: 1px 4px; border-radius: 3px; }
"""


def series_warnings(entry, defaults_file):
    """Warnings (as html) for one series entry of a recon summary."""
    warnings = []
    status = entry.get("status")
    if status == "skipped":
        warnings.append(f"Not reconned: {html.escape(entry.get('reason', ''))}")
    elif not entry.get("quad_coil_listed"):
        coil = html.escape(entry["coil"])
        msg = (
            f"Coil <code>{coil}</code> ({entry['n_coils']} channels) is not in the "
            "list of quad coils, so it was combined with combinetype=2 "
            "(receiver sensitivities estimated from the data)."
        )
        if entry["n_coils"] == 2:
            msg += (
                f" If this coil is a quad coil, add <code>{coil}</code> exactly as "
                f"shown to <code>quad_coils</code> in <code>{defaults_file}</code> "
                "and re-run the recon stage. <strong>Only add it if it really is a "
                "quad coil.</strong>"
            )
        warnings.append(msg)
    warnings += [html.escape(w) for w in entry.get("warnings", [])]
    return warnings


def page(title, body):
    return (
        f"<!DOCTYPE html>\n<html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title><style>{STYLE}</style></head>"
        f"<body><h1>{html.escape(title)}</h1>{body}</body></html>\n"
    )


def series_table(summary, defaults_file):
    rows = []
    for e in summary["series"]:
        status = e.get("status", "")
        loops = " × ".join(
            f"{n} {s}" for n, s in zip(e["loops"], e["loop_sizes"], strict=False)
        )
        rows.append(
            "<tr>"
            f"<td>{html.escape(e['series'])}</td>"
            f"<td class='{status}'>{status}</td>"
            f"<td>{html.escape(e['coil'])}</td>"
            f"<td>{'yes' if e['quad_coil_listed'] else 'no'}</td>"
            f"<td>{e['n_coils']}</td>"
            f"<td>{e.get('combine_type', '')}</td>"
            f"<td>{e.get('acq_dim', '')}</td>"
            f"<td>{html.escape(loops)}</td>"
            f"<td>{'<br>'.join(series_warnings(e, defaults_file))}</td>"
            "</tr>"
        )
    return (
        "<table><tr><th>Series</th><th>Status</th><th>Coil</th><th>Quad coil</th>"
        "<th>Coils</th><th>combinetype</th><th>acqDim</th><th>Volume loops</th>"
        "<th>Warnings</th></tr>" + "".join(rows) + "</table>"
    )


def subject_report(summary_file, out_file, defaults_file):
    summary = json.loads(Path(summary_file).read_text())
    title = f"Recon QC: sub-{summary['subject']} ses-{summary['session']}"
    body = [
        "<div class='summary-box'>",
        f"<p><strong>Steps:</strong> {', '.join(summary['steps'])}</p>",
        "<p><strong>Quad coils:</strong> "
        + (", ".join(html.escape(c) for c in summary["quad_coils"]) or "none")
        + f" (from <code>{defaults_file}</code>)</p>",
        "<p>Only the series below with status <em>combined</em> are written to "
        "the recon derivatives. Series without separate coils are not listed.</p>",
        "</div>",
    ]
    if not summary["series"]:
        body.append("<div class='ok-box'>No series with separate coils.</div>")
    else:
        body += ["<h2>Series</h2>", series_table(summary, defaults_file)]
        for e in summary["series"]:
            if e.get("figure"):
                body += [
                    f"<h2>{html.escape(e['series'])}</h2>",
                    f"<img src='{html.escape(e['figure'])}' "
                    f"alt='QA figure for {html.escape(e['series'])}'>",
                ]
    Path(out_file).write_text(page(title, "\n".join(body)))
    logger.info(f"Wrote {out_file}")


def aggregate_report(summary_files, report_files, out_file, defaults_file):
    out_dir = Path(out_file).parent
    sessions, problems = [], []
    for summary_file, report_file in zip(summary_files, report_files, strict=True):
        summary = json.loads(Path(summary_file).read_text())
        label = f"sub-{summary['subject']} ses-{summary['session']}"
        link = os.path.relpath(report_file, out_dir)
        n_combined = sum(e.get("status") == "combined" for e in summary["series"])
        n_warn = 0
        for e in summary["series"]:
            for w in series_warnings(e, defaults_file):
                n_warn += 1
                problems.append(
                    f"<li><a href='{html.escape(link)}'>{html.escape(label)}</a> "
                    f"&mdash; {html.escape(e['series'])}: {w}</li>"
                )
        sessions.append(
            f"<tr><td><a href='{html.escape(link)}'>{html.escape(label)}</a></td>"
            f"<td>{len(summary['series'])}</td><td>{n_combined}</td>"
            f"<td class='{'warn' if n_warn else ''}'>{n_warn}</td></tr>"
        )

    if problems:
        box = (
            f"<div class='warning-box'><h2>&#9888; {len(problems)} warning(s)</h2>"
            "<ul>" + "".join(problems) + "</ul></div>"
        )
    else:
        box = "<div class='ok-box'>No warnings: all coils were known quad coils "
        box += "or combined without issues.</div>"
    body = (
        box
        + "<h2>Sessions</h2><table><tr><th>Session</th><th>Series with coils</th>"
        + "<th>Combined</th><th>Warnings</th></tr>"
        + "".join(sessions)
        + "</table>"
    )
    Path(out_file).write_text(page("Recon QC: aggregate report", body))
    logger.info(f"Wrote {out_file} ({len(problems)} warnings)")


defaults_file = snakemake.params.recon_defaults_file
if hasattr(snakemake.input, "summaries"):
    aggregate_report(
        list(snakemake.input.summaries),
        list(snakemake.input.subject_reports),
        snakemake.output.html_report,
        defaults_file,
    )
else:
    subject_report(snakemake.input.summary, snakemake.output.html_report, defaults_file)
