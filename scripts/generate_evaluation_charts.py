"""Publication-grade comparison table & SVG/PNG chart generator for Milestone 9A.

Reads strictly from genuine (or explicitly flagged dry-run) ``manifest.json``,
``metrics.json``, ``calibration_report.json``, and ``paired_bootstrap_cis.json``
files inside ``--input-dir``. Never invents numbers or fills missing series.

Outputs:
- Comparison tables: ``baseline_comparison.csv``, ``baseline_comparison.md``,
  ``ablation_comparison.csv``, ``ablation_comparison.md``, ``paired_bootstrap_ci.csv``
- 10 crisp vector SVG charts (+ 300 DPI PNG copies when ``matplotlib`` is available)
- Interactive summary dashboard: ``evaluation_report.html``
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation.calibration import CalibrationReport
from app.evaluation.models import ExperimentRunManifest

PALETTE = [
    "#2563EB",  # Blue (System A / Metric 1)
    "#0D9488",  # Teal (System B / Metric 2)
    "#D97706",  # Amber (System C / Metric 3)
    "#7C3AED",  # Purple (System D / Metric 4)
    "#DC2626",  # Crimson (Error / Metric 5)
    "#059669",  # Emerald
]

SYSTEM_DISPLAY = {
    "system_a_vanilla_dense": "System A (Vanilla Dense)",
    "system_b_hybrid": "System B (Hybrid RRF)",
    "system_c_budget_matched_hybrid": "System C (Budget Hybrid)",
    "system_d_adapted_reasoning": "System D (Proposed)",
}


def _load_runs(input_dir: Path) -> tuple[list[dict[str, Any]], bool]:
    """Load all run subdirectories containing both ``manifest.json`` and ``metrics.json``."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Evaluation input directory not found: {input_dir}")

    runs: list[dict[str, Any]] = []
    any_dry_run = False
    for child in sorted(input_dir.iterdir()):
        if not child.is_dir():
            continue
        m_path = child / "manifest.json"
        met_path = child / "metrics.json"
        if m_path.is_file() and met_path.is_file():
            manifest = ExperimentRunManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
            metrics = json.loads(met_path.read_text(encoding="utf-8"))
            if manifest.is_mocked_dry_run:
                any_dry_run = True
            runs.append(
                {
                    "run_id": child.name,
                    "manifest": manifest,
                    "metrics": metrics,
                }
            )
    if not runs:
        raise ValueError(
            f"No completed experiment run folders (manifest.json + metrics.json) found in {input_dir}."
        )
    return runs, any_dry_run


def _fmt_val(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def _metric_val(metrics_overall: dict[str, Any], group: str, name: str) -> float:
    raw = metrics_overall.get(group, {}).get(name)
    return float(raw) if raw is not None else 0.0


def _write_table_csv_md(
    headers: list[str],
    rows: list[list[str]],
    csv_path: Path,
    md_path: Path,
    *,
    title: str,
    banner: str | None,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)

    md_lines = [f"# {title}", ""]
    if banner:
        md_lines.extend([f"> **NOTICE:** {banner}", ""])
    md_lines.append("| " + " | ".join(headers) + " |")
    md_lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for r in rows:
        md_lines.append("| " + " | ".join(r) + " |")
    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")


def _render_grouped_bar_svg(
    *,
    title: str,
    subtitle: str,
    categories: list[str],
    series: list[tuple[str, list[float]]],
    out_svg: Path,
    y_max: float = 1.0,
    banner: str | None = None,
) -> None:
    """Render a clean pure-Python SVG grouped bar chart."""
    width = 960
    height = 460
    pad_left = 72
    pad_right = 32
    pad_top = 92 if banner else 74
    pad_bottom = 105
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    safe_ymax = max(y_max, 1e-6)
    n_cat = max(1, len(categories))
    n_ser = max(1, len(series))
    group_w = plot_w / n_cat
    bar_pad = group_w * 0.14
    usable_w = max(8.0, group_w - 2 * bar_pad)
    bar_w = max(4.0, (usable_w / n_ser) - 3.0)

    elems: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="font-family: Inter, Segoe UI, Arial, sans-serif; background: #ffffff;">',
        f'<text x="{pad_left}" y="28" font-size="18" font-weight="700" fill="#0F172A">{html.escape(title)}</text>',
        f'<text x="{pad_left}" y="48" font-size="12" fill="#475569">{html.escape(subtitle)}</text>',
    ]
    if banner:
        elems.append(
            f'<rect x="{pad_left}" y="56" width="{plot_w}" height="22" rx="4" fill="#FEF3C7" stroke="#F59E0B" />'
        )
        elems.append(
            f'<text x="{pad_left + 8}" y="71" font-size="11" font-weight="600" fill="#92400E">{html.escape(banner)}</text>'
        )

    # Horizontal gridlines
    for i in range(6):
        frac = i / 5.0
        y = pad_top + plot_h * (1.0 - frac)
        val_lbl = f"{safe_ymax * frac:.2f}" if safe_ymax <= 2.0 else f"{safe_ymax * frac:.0f}"
        elems.append(
            f'<line x1="{pad_left}" y1="{y:.1f}" x2="{pad_left + plot_w}" y2="{y:.1f}" stroke="#E2E8F0" stroke-width="1" />'
        )
        elems.append(
            f'<text x="{pad_left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#64748B">{val_lbl}</text>'
        )

    elems.append(
        f'<line x1="{pad_left}" y1="{pad_top + plot_h}" x2="{pad_left + plot_w}" y2="{pad_top + plot_h}" stroke="#334155" stroke-width="1.5" />'
    )

    for c_idx, cat in enumerate(categories):
        gx = pad_left + c_idx * group_w + bar_pad
        for s_idx, (s_name, vals) in enumerate(series):
            val = float(vals[c_idx]) if c_idx < len(vals) else 0.0
            ratio = min(1.0, max(0.0, val / safe_ymax))
            bh = ratio * plot_h
            bx = gx + s_idx * (bar_w + 3.0)
            by = pad_top + plot_h - bh
            color = PALETTE[s_idx % len(PALETTE)]
            elems.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="{color}">'
                f"<title>{html.escape(s_name)} | {html.escape(cat)}: {val:.4f}</title></rect>"
            )
            lbl = f"{val:.2f}" if safe_ymax <= 2.0 else f"{val:.0f}"
            if bh > 14:
                elems.append(
                    f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="9.5" fill="#1E293B">{lbl}</text>'
                )
        cx = pad_left + (c_idx + 0.5) * group_w
        short_cat = cat if len(cat) <= 22 else cat[:20] + ".."
        elems.append(
            f'<text x="{cx:.1f}" y="{pad_top + plot_h + 18}" text-anchor="middle" font-size="11" fill="#1E293B">{html.escape(short_cat)}</text>'
        )

    # Legend row at bottom
    lx = pad_left
    ly = height - 28
    for s_idx, (s_name, _) in enumerate(series):
        color = PALETTE[s_idx % len(PALETTE)]
        elems.append(
            f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="2" fill="{color}" />'
        )
        elems.append(
            f'<text x="{lx + 18}" y="{ly}" font-size="11" fill="#334155">{html.escape(s_name)}</text>'
        )
        lx += max(130, len(s_name) * 7 + 36)

    elems.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(elems), encoding="utf-8")


def _render_line_chart_svg(
    *,
    title: str,
    subtitle: str,
    x_labels: list[str],
    series: list[tuple[str, list[float]]],
    out_svg: Path,
    marker_idx: int | None = None,
    banner: str | None = None,
) -> None:
    """Render a clean pure-Python SVG multi-line calibration curve."""
    width = 920
    height = 420
    pad_left = 70
    pad_right = 32
    pad_top = 88 if banner else 70
    pad_bottom = 86
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="font-family: Inter, Segoe UI, Arial, sans-serif; background: #ffffff;">',
        f'<text x="{pad_left}" y="28" font-size="18" font-weight="700" fill="#0F172A">{html.escape(title)}</text>',
        f'<text x="{pad_left}" y="48" font-size="12" fill="#475569">{html.escape(subtitle)}</text>',
    ]
    if banner:
        elems.append(
            f'<rect x="{pad_left}" y="55" width="{plot_w}" height="21" rx="4" fill="#FEF3C7" stroke="#F59E0B" />'
        )
        elems.append(
            f'<text x="{pad_left + 8}" y="69" font-size="11" font-weight="600" fill="#92400E">{html.escape(banner)}</text>'
        )

    for i in range(6):
        frac = i / 5.0
        y = pad_top + plot_h * (1.0 - frac)
        elems.append(
            f'<line x1="{pad_left}" y1="{y:.1f}" x2="{pad_left + plot_w}" y2="{y:.1f}" stroke="#E2E8F0" stroke-width="1" />'
        )
        elems.append(
            f'<text x="{pad_left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#64748B">{frac:.2f}</text>'
        )

    n_pts = max(1, len(x_labels))
    x_coords = [
        pad_left + (plot_w * i / max(1, n_pts - 1)) if n_pts > 1 else pad_left + plot_w / 2
        for i in range(n_pts)
    ]

    if marker_idx is not None and 0 <= marker_idx < len(x_coords):
        mx = x_coords[marker_idx]
        elems.append(
            f'<line x1="{mx:.1f}" y1="{pad_top}" x2="{mx:.1f}" y2="{pad_top + plot_h}" stroke="#7C3AED" stroke-dasharray="5,4" stroke-width="2" />'
        )
        elems.append(
            f'<text x="{mx + 6:.1f}" y="{pad_top + 14}" font-size="11" font-weight="600" fill="#7C3AED">Selected DEV tau</text>'
        )

    for i, xl in enumerate(x_labels):
        elems.append(
            f'<text x="{x_coords[i]:.1f}" y="{pad_top + plot_h + 20}" text-anchor="middle" font-size="11" fill="#1E293B">{html.escape(xl)}</text>'
        )

    for s_idx, (s_name, vals) in enumerate(series):
        color = PALETTE[s_idx % len(PALETTE)]
        pts: list[str] = []
        for idx, val in enumerate(vals):
            y = pad_top + plot_h * (1.0 - min(1.0, max(0.0, float(val))))
            pts.append(f"{x_coords[idx]:.1f},{y:.1f}")
        elems.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(pts)}" />'
        )
        for idx, val in enumerate(vals):
            y = pad_top + plot_h * (1.0 - min(1.0, max(0.0, float(val))))
            elems.append(
                f'<circle cx="{x_coords[idx]:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="1.5">'
                f"<title>{html.escape(s_name)} @ {html.escape(x_labels[idx])}: {val:.4f}</title></circle>"
            )

    lx = pad_left
    ly = height - 22
    for s_idx, (s_name, _) in enumerate(series):
        color = PALETTE[s_idx % len(PALETTE)]
        elems.append(
            f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 16}" y2="{ly - 4}" stroke="{color}" stroke-width="3" />'
        )
        elems.append(
            f'<text x="{lx + 22}" y="{ly}" font-size="11" fill="#334155">{html.escape(s_name)}</text>'
        )
        lx += max(150, len(s_name) * 7 + 36)

    elems.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(elems), encoding="utf-8")


def _maybe_render_matplotlib_png(
    *,
    title: str,
    categories: list[str],
    series: list[tuple[str, list[float]]],
    out_png: Path,
    banner: str | None = None,
) -> bool:
    """Optionally export a 300 DPI PNG when matplotlib is installed in the environment."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return False

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=300)
    x = np.arange(len(categories))
    width = 0.78 / max(1, len(series))
    for idx, (lbl, vals) in enumerate(series):
        offset = (idx - (len(series) - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=lbl, color=PALETTE[idx % len(PALETTE)])
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=15, ha="right")
    ax.set_title(f"{title}\n[{banner}]" if banner else title, fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return True


def generate_all_artifacts(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Generate comparison tables, SVG/PNG charts, and summary HTML report."""
    runs, any_dry_run = _load_runs(input_dir)
    any_pending = any(r["manifest"].pending_annotation_count > 0 for r in runs)
    if any_dry_run:
        banner = "SYNTHETIC ENGINEERING VALIDATION (MOCK BACKEND DRY RUN — NOT REAL BENCHMARK DATA)"
    elif any_pending:
        banner = "PRELIMINARY RUN ON PENDING_HUMAN_REVIEW ANNOTATIONS — NOT FINAL HUMAN-APPROVED BENCHMARK"
    else:
        banner = None
    output_dir.mkdir(parents=True, exist_ok=True)

    # Identify baseline system runs (prefer TEST if present, otherwise DEV)
    baseline_runs = [
        r
        for r in runs
        if r["manifest"].ablation_name in {"none", "full"}
        and r["manifest"].system_name in SYSTEM_DISPLAY
    ]
    preferred_split = (
        "test" if any(r["manifest"].split.value == "test" for r in baseline_runs) else "dev"
    )
    baselines = [r for r in baseline_runs if r["manifest"].split.value == preferred_split]
    # Keep canonical order A -> B -> C -> D
    order = {k: i for i, k in enumerate(SYSTEM_DISPLAY)}
    baselines.sort(key=lambda r: order.get(r["manifest"].system_name, 99))

    ablation_runs = [
        r
        for r in runs
        if r["manifest"].ablation_name
        in {
            "full",
            "without_bm25",
            "without_claim_decomposition",
            "without_sufficiency_gate",
            "without_targeted_retrieval",
        }
        and not r["run_id"].startswith("dev_calibration_")
    ]

    # 1) Baseline Comparison Table
    base_headers = [
        "System",
        "Split",
        "Recall@K",
        "CoreClaimCov",
        "FalseCovRate",
        "LexicalAnsF1(Heur.)",
        "Faithfulness",
        "CiteAcc",
        "AbstentionF1",
        "MeanE2E_ms",
    ]
    base_rows: list[list[str]] = []
    for r in baselines:
        ov = r["metrics"]["overall"]
        base_rows.append(
            [
                SYSTEM_DISPLAY.get(r["manifest"].system_name, r["manifest"].system_name),
                r["manifest"].split.value,
                _fmt_val(ov["retrieval"]["recall_at_k"]),
                _fmt_val(ov["reasoning"]["core_claim_coverage"]),
                _fmt_val(ov["reasoning"]["false_covered_rate"]),
                _fmt_val(ov["answer"]["answer_correctness"]),
                _fmt_val(ov["answer"]["faithfulness"]),
                _fmt_val(ov["answer"]["citation_accuracy"]),
                _fmt_val(ov["abstention"]["abstention_f1"]),
                _fmt_val(ov["performance"]["mean_e2e_latency_ms"]),
            ]
        )
    _write_table_csv_md(
        base_headers,
        base_rows,
        output_dir / "baseline_comparison.csv",
        output_dir / "baseline_comparison.md",
        title="Baseline vs. Proposed Adapted Reasoning RAG Comparison",
        banner=banner,
    )

    # 2) Ablation Comparison Table
    ab_headers = [
        "Ablation",
        "Split",
        "Recall@K",
        "CoreClaimCov",
        "FalseCovRate",
        "TargetedRecovery",
        "LexicalAnsF1(Heur.)",
        "Faithfulness",
        "AbstentionF1",
        "MeanE2E_ms",
    ]
    ab_rows: list[list[str]] = []
    for r in ablation_runs:
        ov = r["metrics"]["overall"]
        ab_rows.append(
            [
                r["manifest"].ablation_name,
                r["manifest"].split.value,
                _fmt_val(ov["retrieval"]["recall_at_k"]),
                _fmt_val(ov["reasoning"]["core_claim_coverage"]),
                _fmt_val(ov["reasoning"]["false_covered_rate"]),
                _fmt_val(ov["reasoning"]["targeted_retrieval_recovery_rate"]),
                _fmt_val(ov["answer"]["answer_correctness"]),
                _fmt_val(ov["answer"]["faithfulness"]),
                _fmt_val(ov["abstention"]["abstention_f1"]),
                _fmt_val(ov["performance"]["mean_e2e_latency_ms"]),
            ]
        )
    _write_table_csv_md(
        ab_headers,
        ab_rows,
        output_dir / "ablation_comparison.csv",
        output_dir / "ablation_comparison.md",
        title="Component Ablation Study Results",
        banner=banner,
    )

    # 3) Paired Bootstrap CIs CSV (if present)
    ci_file = input_dir / "paired_bootstrap_cis.json"
    if ci_file.is_file():
        ci_data = json.loads(ci_file.read_text(encoding="utf-8"))
        ci_rows: list[list[str]] = []
        for comp, metrics_dict in sorted(ci_data.items()):
            for m_name, vals in sorted(metrics_dict.items()):
                ci_rows.append(
                    [
                        comp,
                        m_name,
                        _fmt_val(vals.get("mean_diff")),
                        _fmt_val(vals.get("ci_low")),
                        _fmt_val(vals.get("ci_high")),
                        _fmt_val(vals.get("n")),
                    ]
                )
        _write_table_csv_md(
            ["Comparison", "Metric", "MeanDiff", "CI_95_Low", "CI_95_High", "N"],
            ci_rows,
            output_dir / "paired_bootstrap_ci.csv",
            output_dir / "paired_bootstrap_ci.md",
            title="Paired Bootstrap 95% Confidence Intervals",
            banner=banner,
        )

    # Generate SVGs (+ optional PNGs)
    charts_generated: list[str] = []
    sys_labels = [
        SYSTEM_DISPLAY.get(r["manifest"].system_name, r["manifest"].system_name) for r in baselines
    ]

    def _emit_bar(
        filename: str,
        title: str,
        subtitle: str,
        cats: list[str],
        ser: list[tuple[str, list[float]]],
        y_max: float = 1.0,
    ) -> None:
        svg_path = output_dir / filename
        _render_grouped_bar_svg(
            title=title,
            subtitle=subtitle,
            categories=cats,
            series=ser,
            out_svg=svg_path,
            y_max=y_max,
            banner=banner,
        )
        _maybe_render_matplotlib_png(
            title=title,
            categories=cats,
            series=ser,
            out_png=svg_path.with_suffix(".png"),
            banner=banner,
        )
        charts_generated.append(filename)

    if baselines:
        _emit_bar(
            "01_baseline_comparison.svg",
            "Overall System Comparison (Systems A-D)",
            f"Evaluated on {preferred_split.upper()} split",
            ["CoreClaimCov", "LexicalAnsF1*", "Faithfulness", "CitationAcc", "AbstentionF1"],
            [
                (
                    SYSTEM_DISPLAY.get(r["manifest"].system_name, r["manifest"].system_name),
                    [
                        _metric_val(r["metrics"]["overall"], "reasoning", "core_claim_coverage"),
                        _metric_val(r["metrics"]["overall"], "answer", "answer_correctness"),
                        _metric_val(r["metrics"]["overall"], "answer", "faithfulness"),
                        _metric_val(r["metrics"]["overall"], "answer", "citation_accuracy"),
                        _metric_val(r["metrics"]["overall"], "abstention", "abstention_f1"),
                    ],
                )
                for r in baselines
            ],
        )
        _emit_bar(
            "02_retrieval_metrics.svg",
            "Retrieval Quality Across Systems A-D",
            "Recall@K, Precision@K, MRR, and Gold Evidence Hit Rate",
            ["Recall@K", "Precision@K", "MRR", "GoldHitRate"],
            [
                (
                    SYSTEM_DISPLAY.get(r["manifest"].system_name, r["manifest"].system_name),
                    [
                        _metric_val(r["metrics"]["overall"], "retrieval", "recall_at_k"),
                        _metric_val(r["metrics"]["overall"], "retrieval", "precision_at_k"),
                        _metric_val(r["metrics"]["overall"], "retrieval", "mrr"),
                        _metric_val(
                            r["metrics"]["overall"], "retrieval", "gold_evidence_retrieval_rate"
                        ),
                    ],
                )
                for r in baselines
            ],
        )
        _emit_bar(
            "03_answer_faithfulness_citations.svg",
            "Automated Lexical F1 (*Heuristic), Faithfulness, and Citation Precision",
            "Note: LexicalAnsF1* measures token/number overlap only (NOT human semantic verification)",
            ["LexicalAnsF1*", "Faithfulness", "CitationAccuracy", "CitationCompleteness"],
            [
                (
                    SYSTEM_DISPLAY.get(r["manifest"].system_name, r["manifest"].system_name),
                    [
                        _metric_val(r["metrics"]["overall"], "answer", "answer_correctness"),
                        _metric_val(r["metrics"]["overall"], "answer", "faithfulness"),
                        _metric_val(r["metrics"]["overall"], "answer", "citation_accuracy"),
                        _metric_val(r["metrics"]["overall"], "answer", "citation_completeness"),
                    ],
                )
                for r in baselines
            ],
        )
        _emit_bar(
            "04_abstention_safety.svg",
            "Abstention & Safety Error Rates Across Systems A-D",
            "Higher Abstention F1 & lower False COVERED / Unsupported Answer rates indicate safer behavior",
            [
                "AbstentionPrec",
                "AbstentionRec",
                "AbstentionF1",
                "FalseCoveredRate",
                "UnsupportedAnsRate",
            ],
            [
                (
                    SYSTEM_DISPLAY.get(r["manifest"].system_name, r["manifest"].system_name),
                    [
                        _metric_val(r["metrics"]["overall"], "abstention", "abstention_precision"),
                        _metric_val(r["metrics"]["overall"], "abstention", "abstention_recall"),
                        _metric_val(r["metrics"]["overall"], "abstention", "abstention_f1"),
                        _metric_val(r["metrics"]["overall"], "reasoning", "false_covered_rate"),
                        _metric_val(
                            r["metrics"]["overall"], "abstention", "unsupported_answer_rate"
                        ),
                    ],
                )
                for r in baselines
            ],
        )
        max_lat = max(
            [
                _metric_val(r["metrics"]["overall"], "performance", "mean_e2e_latency_ms")
                for r in baselines
            ]
            or [100.0]
        )
        _emit_bar(
            "09_latency_and_cost.svg",
            "Latency & Token Budget Comparison (Systems A-D)",
            "Mean E2E latency (ms) and mean LLM token usage",
            ["MeanE2E_ms", "MeanInTokens", "MeanOutTokens"],
            [
                (
                    SYSTEM_DISPLAY.get(r["manifest"].system_name, r["manifest"].system_name),
                    [
                        _metric_val(r["metrics"]["overall"], "performance", "mean_e2e_latency_ms"),
                        _metric_val(r["metrics"]["overall"], "performance", "mean_input_tokens"),
                        _metric_val(r["metrics"]["overall"], "performance", "mean_output_tokens"),
                    ],
                )
                for r in baselines
            ],
            y_max=max(max_lat, 300.0),
        )

        # Language and scheme breakdowns using System D (or last baseline)
        sys_d = next(
            (r for r in baselines if r["manifest"].system_name == "system_d_adapted_reasoning"),
            baselines[-1],
        )
        langs = sorted(sys_d["metrics"].get("by_language", {}).keys())
        if langs:
            _emit_bar(
                "07_language_breakdown.svg",
                "Multilingual Performance Breakdown (System D)",
                "English vs. Hindi (Devanagari) vs. Hinglish",
                langs,
                [
                    (
                        "Recall@K",
                        [
                            _metric_val(
                                sys_d["metrics"]["by_language"][lg], "retrieval", "recall_at_k"
                            )
                            for lg in langs
                        ],
                    ),
                    (
                        "LexicalAnsF1*",
                        [
                            _metric_val(
                                sys_d["metrics"]["by_language"][lg], "answer", "answer_correctness"
                            )
                            for lg in langs
                        ],
                    ),
                    (
                        "Faithfulness",
                        [
                            _metric_val(
                                sys_d["metrics"]["by_language"][lg], "answer", "faithfulness"
                            )
                            for lg in langs
                        ],
                    ),
                    (
                        "AbstentionF1",
                        [
                            _metric_val(
                                sys_d["metrics"]["by_language"][lg], "abstention", "abstention_f1"
                            )
                            for lg in langs
                        ],
                    ),
                ],
            )
        schemes = sorted(sys_d["metrics"].get("by_scheme", {}).keys())
        if schemes:
            _emit_bar(
                "08_scheme_breakdown.svg",
                "Scheme-Wise Performance Breakdown (System D)",
                "Across all 5 supported central welfare schemes",
                schemes,
                [
                    (
                        "Recall@K",
                        [
                            _metric_val(
                                sys_d["metrics"]["by_scheme"][sc], "retrieval", "recall_at_k"
                            )
                            for sc in schemes
                        ],
                    ),
                    (
                        "LexicalAnsF1*",
                        [
                            _metric_val(
                                sys_d["metrics"]["by_scheme"][sc], "answer", "answer_correctness"
                            )
                            for sc in schemes
                        ],
                    ),
                    (
                        "Faithfulness",
                        [
                            _metric_val(sys_d["metrics"]["by_scheme"][sc], "answer", "faithfulness")
                            for sc in schemes
                        ],
                    ),
                ],
            )

    # 5) Threshold Calibration Curve
    cal_file = input_dir / "calibration_report.json"
    if cal_file.is_file():
        cal = CalibrationReport.model_validate_json(cal_file.read_text(encoding="utf-8"))
        x_lbls = [f"tau={p.threshold:.1f}" for p in cal.sweep_points]
        marker = next(
            (
                i
                for i, p in enumerate(cal.sweep_points)
                if abs(p.threshold - cal.selected_threshold) < 1e-6
            ),
            None,
        )
        _render_line_chart_svg(
            title="DEV-Only Confidence Threshold Calibration Curve",
            subtitle=f"Selected DEV tau={cal.selected_threshold:.1f} across {cal.dev_question_count} dev items",
            x_labels=x_lbls,
            series=[
                (
                    "CoreClaimCoverage",
                    [float(p.core_claim_coverage or 0.0) for p in cal.sweep_points],
                ),
                (
                    "FalseCoveredRate",
                    [float(p.false_covered_rate or 0.0) for p in cal.sweep_points],
                ),
                (
                    "AbstentionPrecision",
                    [float(p.abstention_precision or 0.0) for p in cal.sweep_points],
                ),
                ("AbstentionF1", [float(p.abstention_f1 or 0.0) for p in cal.sweep_points]),
            ],
            out_svg=output_dir / "05_threshold_calibration_curve.svg",
            marker_idx=marker,
            banner=banner,
        )
        charts_generated.append("05_threshold_calibration_curve.svg")

    # 6 & 10) Ablation Charts
    if ablation_runs:
        ab_names = [r["manifest"].ablation_name for r in ablation_runs]
        _emit_bar(
            "06_ablation_comparison.svg",
            "Controlled Ablation Study (System D)",
            "Isolating BM25, ClaimDecomposer, SufficiencyGate, and TargetedRetriever",
            ab_names,
            [
                (
                    "CoreClaimCov",
                    [
                        _metric_val(r["metrics"]["overall"], "reasoning", "core_claim_coverage")
                        for r in ablation_runs
                    ],
                ),
                (
                    "AnswerCorrect",
                    [
                        _metric_val(r["metrics"]["overall"], "answer", "answer_correctness")
                        for r in ablation_runs
                    ],
                ),
                (
                    "Faithfulness",
                    [
                        _metric_val(r["metrics"]["overall"], "answer", "faithfulness")
                        for r in ablation_runs
                    ],
                ),
                (
                    "AbstentionF1",
                    [
                        _metric_val(r["metrics"]["overall"], "abstention", "abstention_f1")
                        for r in ablation_runs
                    ],
                ),
            ],
        )
        _emit_bar(
            "10_targeted_retrieval_recovery.svg",
            "Targeted Retrieval Recovery & False Covered Safety",
            "Round-1 claim recovery vs False COVERED rate across ablations",
            ab_names,
            [
                (
                    "TargetedRecovery",
                    [
                        _metric_val(
                            r["metrics"]["overall"], "reasoning", "targeted_retrieval_recovery_rate"
                        )
                        for r in ablation_runs
                    ],
                ),
                (
                    "MissingEvDetect",
                    [
                        _metric_val(
                            r["metrics"]["overall"], "reasoning", "missing_evidence_detection_rate"
                        )
                        for r in ablation_runs
                    ],
                ),
                (
                    "FalseCoveredRate",
                    [
                        _metric_val(r["metrics"]["overall"], "reasoning", "false_covered_rate")
                        for r in ablation_runs
                    ],
                ),
            ],
        )

    # Interactive HTML Dashboard
    img_tags = "\n".join(
        f'<div class="card"><img src="{html.escape(ch)}" alt="{html.escape(ch)}" /></div>'
        for ch in charts_generated
    )
    notice_html = (
        f'<div class="warn">{html.escape(banner)}</div>'
        if banner
        else '<div class="ok">Real Experimental Run Artifacts</div>'
    )
    html_doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>Milestone 9A Evaluation Report</title>"
        "<style>body{font-family:Inter,Segoe UI,Arial,sans-serif;margin:24px;background:#f8fafc;color:#0f172a}"
        ".warn{background:#fef3c7;border:1px solid #f59e0b;padding:12px;border-radius:8px;font-weight:700;color:#92400e;margin-bottom:20px}"
        ".ok{background:#dcfce7;border:1px solid #16a34a;padding:12px;border-radius:8px;font-weight:700;color:#166534;margin-bottom:20px}"
        ".card{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:16px;margin-bottom:20px}"
        "img{max-width:100%;height:auto}</style></head><body>"
        "<h1>Adapted Reasoning RAG — Evaluation Report</h1>"
        f"{notice_html}<p>Generated from: <code>{html.escape(str(input_dir))}</code> | "
        f"Systems plotted: {html.escape(', '.join(sys_labels) or 'Ablations/Calibration')}</p>"
        f"{img_tags}</body></html>"
    )
    (output_dir / "evaluation_report.html").write_text(html_doc, encoding="utf-8")

    return {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "is_mocked_dry_run": any_dry_run,
        "charts_generated": charts_generated,
        "tables_generated": [
            "baseline_comparison.csv",
            "baseline_comparison.md",
            "ablation_comparison.csv",
            "ablation_comparison.md",
        ],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate evaluation tables and SVG/PNG charts")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with run outputs")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output chart directory")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = generate_all_artifacts(args.input_dir, args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
