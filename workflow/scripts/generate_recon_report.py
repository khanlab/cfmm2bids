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
    elif not entry.get("birdcage_coil_listed"):
        coil = html.escape(entry["coil"])
        msg = (
            f"Coil <code>{coil}</code> ({entry['n_coils']} channels) is not in the "
            "list of birdcage coils, so it was combined with combinetype=2 "
            "(receiver sensitivities estimated from the data)."
        )
        if entry["n_coils"] == 2:
            msg += (
                f" If this coil is a birdcage coil, add <code>{coil}</code> exactly as "
                f"shown to <code>birdcage_coils</code> in <code>{defaults_file}</code> "
                "and re-run the recon stage. <strong>Only add it if it really is a "
                "birdcage coil.</strong>"
            )
        warnings.append(msg)
    warnings += [html.escape(w) for w in entry.get("warnings", [])]
    return warnings


def dsamp_warnings(entry):
    """Warnings (as html) for one double-sample entry of a recon summary."""
    warnings = []
    if entry.get("status") == "skipped":
        warnings.append(
            "Double samples not combined: " + html.escape(entry.get("reason", ""))
        )
    return warnings + [html.escape(w) for w in entry.get("warnings", [])]


def all_warnings(summary, defaults_file):
    """(series, warning html) for every warning of a recon summary."""
    return [
        (e["series"], w)
        for e in summary["series"]
        for w in series_warnings(e, defaults_file)
    ] + [
        (e["series"], w)
        for e in summary.get("dsamp_series", [])
        for w in dsamp_warnings(e)
    ]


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
            f"<td>{'yes' if e['birdcage_coil_listed'] else 'no'}</td>"
            f"<td>{e['n_coils']}</td>"
            f"<td>{e.get('combine_type', '')}</td>"
            f"<td>{e.get('acq_dim', '')}</td>"
            f"<td>{html.escape(loops)}</td>"
            f"<td>{'<br>'.join(series_warnings(e, defaults_file))}</td>"
            "</tr>"
        )
    return (
        "<table><tr><th>Series</th><th>Status</th><th>Coil</th><th>Birdcage coil</th>"
        "<th>Coils</th><th>combinetype</th><th>acqDim</th><th>Volume loops</th>"
        "<th>Warnings</th></tr>" + "".join(rows) + "</table>"
    )


def dsamp_table(summary):
    rows = []
    for e in summary["dsamp_series"]:
        status = e.get("status", "")
        loops = " × ".join(
            f"{n} {s}" for n, s in zip(e["loops"], e["loop_sizes"], strict=False)
        )
        sources = "<br>".join(
            f"{i}: {html.escape(Path(name).name)}"
            for i, name in zip(
                e["double_sample_indices"], e["double_samples"], strict=True
            )
        )
        rows.append(
            "<tr>"
            f"<td>{html.escape(e['series'])}</td>"
            f"<td class='{status}'>{status}</td>"
            f"<td>{e['source_series_number']}</td>"
            f"<td>{sources}</td>"
            f"<td>{e.get('combine_type', '')}</td>"
            f"<td>{e.get('acq_dim', '')}</td>"
            f"<td>{html.escape(loops)}</td>"
            f"<td>{'<br>'.join(dsamp_warnings(e))}</td>"
            "</tr>"
        )
    return (
        "<table><tr><th>Series (output)</th><th>Status</th>"
        "<th>SourceSeriesNumber</th><th>Double samples (DoubleSampleIndex: file)</th>"
        "<th>combinetype</th><th>acqDim</th><th>Volume loops</th>"
        "<th>Warnings</th></tr>" + "".join(rows) + "</table>"
    )


def figures(entries, label):
    body = []
    for e in entries:
        if e.get("figure"):
            title = f"{e['series']} ({label})"
            body += [
                f"<h2>{html.escape(title)}</h2>",
                f"<img src='{html.escape(e['figure'])}' "
                f"alt='QA figure for {html.escape(title)}'>",
            ]
    return body


def subject_report(summary_file, out_file, defaults_file):
    summary = json.loads(Path(summary_file).read_text())
    title = f"Recon QC: sub-{summary['subject']} ses-{summary['session']}"
    body = [
        "<div class='summary-box'>",
        f"<p><strong>Steps:</strong> {', '.join(summary['steps'])}</p>",
        "<p><strong>Birdcage coils:</strong> "
        + (", ".join(html.escape(c) for c in summary["birdcage_coils"]) or "none")
        + f" (from <code>{defaults_file}</code>)</p>",
        f"<p><strong>beta_val:</strong> {summary.get('beta_val', 30)}</p>",
        "<p>Only series with status <em>combined</em> are written to "
        "the recon derivatives. Series without separate coils or double samples "
        "are not listed.</p>",
        "</div>",
    ]
    dsamp_entries = summary.get("dsamp_series", [])
    if "coil_combine" in summary["steps"]:
        body.append("<h2>Coil combination</h2>")
        if not summary["series"]:
            body.append("<div class='ok-box'>No series with separate coils.</div>")
        else:
            body.append(series_table(summary, defaults_file))
    if "dsamp_combine" in summary["steps"]:
        body.append("<h2>Double-sample combination</h2>")
        if not dsamp_entries:
            body.append("<div class='ok-box'>No series with double samples.</div>")
        else:
            body.append(dsamp_table(summary))
    body += figures(summary["series"], "coils")
    body += figures(dsamp_entries, "double samples")
    Path(out_file).write_text(page(title, "\n".join(body)))
    logger.info(f"Wrote {out_file}")


def aggregate_report(summary_files, report_files, out_file, defaults_file):
    out_dir = Path(out_file).parent
    sessions, problems = [], []
    for summary_file, report_file in zip(summary_files, report_files, strict=True):
        summary = json.loads(Path(summary_file).read_text())
        label = f"sub-{summary['subject']} ses-{summary['session']}"
        link = os.path.relpath(report_file, out_dir)
        dsamp_entries = summary.get("dsamp_series", [])
        n_combined = sum(e.get("status") == "combined" for e in summary["series"])
        n_ds = sum(e.get("status") == "combined" for e in dsamp_entries)
        warnings = all_warnings(summary, defaults_file)
        for series, w in warnings:
            problems.append(
                f"<li><a href='{html.escape(link)}'>{html.escape(label)}</a> "
                f"&mdash; {html.escape(series)}: {w}</li>"
            )
        n_warn = len(warnings)
        sessions.append(
            f"<tr><td><a href='{html.escape(link)}'>{html.escape(label)}</a></td>"
            f"<td>{len(summary['series'])}</td><td>{n_combined}</td>"
            f"<td>{len(dsamp_entries)}</td><td>{n_ds}</td>"
            f"<td class='{'warn' if n_warn else ''}'>{n_warn}</td></tr>"
        )

    if problems:
        box = (
            f"<div class='warning-box'><h2>&#9888; {len(problems)} warning(s)</h2>"
            "<ul>" + "".join(problems) + "</ul></div>"
        )
    else:
        box = "<div class='ok-box'>No warnings: all coils were known birdcage coils "
        box += "and everything was combined without issues.</div>"
    body = (
        box
        + "<h2>Sessions</h2><table><tr><th>Session</th><th>Series with coils</th>"
        + "<th>Coils combined</th><th>Series with double samples</th>"
        + "<th>Double samples combined</th><th>Warnings</th></tr>"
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
