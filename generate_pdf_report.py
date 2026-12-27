"""
Generate a clear, presentation-ready PDF of all ADHD thesis results.

Writes into: Desktop/Thesis Final/
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SRC_ROOT = Path(r"C:\Users\ahmed\OneDrive\Documents\Thesis F")
FINAL_ROOT = Path(r"C:\Users\ahmed\OneDrive\Desktop\Thesis Final")

FINAL_DATA = FINAL_ROOT / "data"
FINAL_RESULTS = FINAL_ROOT / "results"
FINAL_FIGS = FINAL_ROOT / "figures"
FINAL_DOCS = FINAL_ROOT / "docs"
FINAL_MODELS_INFO = FINAL_ROOT / "models_info"

PDF_PATH = FINAL_ROOT / "ADHD_Thesis_Final_Results.pdf"

DISPLAY_NAMES = {
    "tfidf_xgboost": "TF-IDF + XGBoost",
    "TF-IDF+XGBoost": "TF-IDF + XGBoost",
    "baseline_xgboost": "Baseline XGBoost",
    "tuned_logistic": "Tuned Logistic (W+C)",
    "tuned_random_forest": "Tuned Random Forest",
    "tuned_xgboost": "Tuned XGBoost",
    "tuned_distilbert": "Tuned DistilBERT",
    "tuned_bert": "Tuned BERT",
    "tuned_roberta": "Tuned RoBERTa",
    "post_tune_ensemble": "Post-Tune Ensemble",
    "bert": "BERT",
    "roberta": "RoBERTa",
    "distilbert": "DistilBERT",
    "Ensemble": "Ensemble",
    "ensemble": "Ensemble",
}

METRIC_COLS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
}


def ensure_dirs() -> None:
    for p in (FINAL_ROOT, FINAL_DATA, FINAL_RESULTS, FINAL_FIGS, FINAL_DOCS, FINAL_MODELS_INFO):
        p.mkdir(parents=True, exist_ok=True)


def _copy_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)


def sync_artifacts() -> None:
    """Copy key thesis outputs into Thesis Final for a single deliverable folder."""
    ensure_dirs()

    for name in (
        "final_labeled_adhd_dataset.csv",
        "processed_dataset.csv",
        "labeling_report.json",
    ):
        _copy_if_exists(SRC_ROOT / "data" / name, FINAL_DATA / name)

    # Results: metrics, preds, plots, reports
    if (SRC_ROOT / "results").exists():
        for item in (SRC_ROOT / "results").iterdir():
            if item.name.startswith("tune_"):
                continue
            if item.name in {"pipeline_transformers.log", "run_log.txt", "processed_dataset.csv"}:
                continue
            if item.is_file():
                _copy_if_exists(item, FINAL_RESULTS / item.name)

    _copy_if_exists(
        SRC_ROOT / "docs" / "LABELING_METHODOLOGY.md",
        FINAL_DOCS / "LABELING_METHODOLOGY.md",
    )

    # Compact model metric JSON copies
    for name in ("xgboost_metrics.json", "bert_metrics.json", "roberta_metrics.json", "distilbert_metrics.json", "ensemble_metrics.json"):
        _copy_if_exists(SRC_ROOT / "results" / name, FINAL_MODELS_INFO / name)


def load_comparison() -> pd.DataFrame:
    path = SRC_ROOT / "results" / "model_comparison.csv"
    if not path.exists():
        path = FINAL_RESULTS / "model_comparison.csv"
    df = pd.read_csv(path)
    # normalize column names
    df.columns = [c.strip().lower() for c in df.columns]
    if "model" not in df.columns:
        raise FileNotFoundError("model_comparison.csv missing Model column")
    df["display"] = df["model"].map(lambda m: DISPLAY_NAMES.get(str(m), str(m)))
    for c in METRIC_COLS:
        if c not in df.columns:
            # try alternate
            alt = c.replace("_", "")
            if alt in df.columns:
                df[c] = df[alt]
    return df


def load_json(name: str) -> dict:
    for base in (SRC_ROOT / "results", SRC_ROOT / "data", FINAL_RESULTS, FINAL_DATA):
        p = base / name
        if p.exists():
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    return {}


def make_comparison_chart(df: pd.DataFrame) -> Path:
    metrics = [c for c in METRIC_COLS if c in df.columns]
    x = np.arange(len(df))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for i, m in enumerate(metrics):
        ax.bar(x + (i - 2) * width, df[m].astype(float), width, label=METRIC_LABELS[m])
    ax.set_xticks(x)
    ax.set_xticklabels(df["display"], rotation=15, ha="right")
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Final Model Comparison — Accuracy, Precision, Recall, F1, ROC-AUC")
    ax.legend(loc="lower right", ncol=3, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    out = FINAL_FIGS / "final_model_comparison.png"
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def make_best_metric_bars(df: pd.DataFrame) -> Path:
    """One grouped highlight: best model per metric."""
    rows = []
    for m in METRIC_COLS:
        if m not in df.columns:
            continue
        idx = df[m].astype(float).idxmax()
        rows.append(
            {
                "metric": METRIC_LABELS[m],
                "model": df.loc[idx, "display"],
                "score": float(df.loc[idx, m]),
            }
        )
    best = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors_list = ["#1f4e79", "#2e75b6", "#5b9bd5", "#9dc3e6", "#70ad47"]
    bars = ax.barh(best["metric"], best["score"], color=colors_list[: len(best)])
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Best score")
    ax.set_title("Best Model by Evaluation Metric")
    for bar, (_, row) in zip(bars, best.iterrows()):
        ax.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{row['model']} ({row['score']:.3f})",
            va="center",
            fontsize=9,
        )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    out = FINAL_FIGS / "best_by_metric.png"
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def make_efficiency_chart() -> Path | None:
    path = SRC_ROOT / "results" / "efficiency_comparison.csv"
    if not path.exists():
        path = FINAL_RESULTS / "efficiency_comparison.csv"
    if not path.exists():
        return None
    eff = pd.read_csv(path)
    eff["display"] = eff["model"].map(lambda m: DISPLAY_NAMES.get(str(m), str(m)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(eff["display"], eff["params"] / 1e6, color="#2e75b6")
    axes[0].set_ylabel("Parameters (millions)")
    axes[0].set_title("Model Size")
    axes[0].tick_params(axis="x", rotation=15)

    axes[1].bar(eff["display"], eff["infer_samples_per_sec"], color="#70ad47")
    axes[1].set_ylabel("Samples / second")
    axes[1].set_title("Inference Speed")
    axes[1].tick_params(axis="x", rotation=15)

    for ax in axes:
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.grid(axis="y", alpha=0.3)

    out = FINAL_FIGS / "efficiency_comparison.png"
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def make_class_balance_chart(labeling: dict) -> Path | None:
    counts = labeling.get("class_counts", {})
    if not counts:
        return None
    labels = []
    values = []
    for k, v in counts.items():
        labels.append("ADHD (1)" if str(k) in {"1", "ADHD"} else "Control (0)")
        values.append(int(v))
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(labels, values, color=["#70ad47", "#c00000"] if labels[0].startswith("Control") else ["#c00000", "#70ad47"])
    # force colors: Control green-ish, ADHD red-ish by name
    color_map = {"ADHD (1)": "#c00000", "Control (0)": "#2e75b6"}
    ax.cla()
    ax.bar(labels, values, color=[color_map.get(l, "#5b9bd5") for l in labels])
    ax.set_ylabel("Number of comments")
    ax.set_title("Final Labeled ADHD Dataset — Class Balance")
    for i, v in enumerate(values):
        ax.text(i, v + max(values) * 0.02, str(v), ha="center", fontweight="bold")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    out = FINAL_FIGS / "dataset_class_balance.png"
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def make_adhd_sample_table_data(n: int = 6) -> list[list[str]]:
    path = FINAL_DATA / "final_labeled_adhd_dataset.csv"
    if not path.exists():
        path = SRC_ROOT / "data" / "final_labeled_adhd_dataset.csv"
    if not path.exists():
        return [["No labeled dataset found."]]
    df = pd.read_csv(path)
    text_col = "text_raw" if "text_raw" in df.columns else df.columns[0]
    adhd = df[df["label"] == 1].head(n)
    rows = [["#", "Label", "Source", "Comment (truncated)"]]
    for i, r in enumerate(adhd.itertuples(index=False), 1):
        text = str(getattr(r, text_col))
        trunc = text[:140] + ("…" if len(text) > 140 else "")
        source = getattr(r, "source", "reddit_adhd") if hasattr(r, "source") else "reddit_adhd"
        rows.append([str(i), "ADHD", str(source), trunc])
    return rows


def styles():
    ss = getSampleStyleSheet()
    ss.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=ss["Title"],
            fontSize=22,
            leading=26,
            alignment=TA_CENTER,
            spaceAfter=12,
            textColor=colors.HexColor("#1f4e79"),
        )
    )
    ss.add(
        ParagraphStyle(
            name="Section",
            parent=ss["Heading1"],
            fontSize=14,
            textColor=colors.HexColor("#1f4e79"),
            spaceBefore=14,
            spaceAfter=8,
        )
    )
    ss.add(
        ParagraphStyle(
            name="BodyJust",
            parent=ss["BodyText"],
            alignment=TA_JUSTIFY,
            fontSize=10,
            leading=14,
            spaceAfter=6,
        )
    )
    ss.add(
        ParagraphStyle(
            name="Small",
            parent=ss["BodyText"],
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#444444"),
        )
    )
    ss.add(
        ParagraphStyle(
            name="Highlight",
            parent=ss["BodyText"],
            fontSize=11,
            leading=15,
            textColor=colors.HexColor("#c00000"),
            alignment=TA_CENTER,
            spaceBefore=6,
            spaceAfter=6,
        )
    )
    return ss


def metric_table(df: pd.DataFrame) -> Table:
    header = ["Model"] + [METRIC_LABELS[c] for c in METRIC_COLS]
    data = [header]
    for _, row in df.iterrows():
        data.append(
            [row["display"]]
            + [f"{float(row[c]):.4f}" for c in METRIC_COLS]
        )

    # highlight best per column
    best_idx = {c: int(df[c].astype(float).idxmax()) for c in METRIC_COLS}

    tbl = Table(data, colWidths=[1.5 * inch, 1.0 * inch, 1.0 * inch, 0.95 * inch, 0.95 * inch, 1.0 * inch])
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]
    # bold best cells
    for col_i, c in enumerate(METRIC_COLS, start=1):
        row_i = list(df.index).index(best_idx[c]) + 1
        style_cmds.append(("BACKGROUND", (col_i, row_i), (col_i, row_i), colors.HexColor("#c6efce")))
        style_cmds.append(("FONTNAME", (col_i, row_i), (col_i, row_i), "Helvetica-Bold"))
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def simple_table(data: list[list], col_widths=None) -> Table:
    tbl = Table(data, colWidths=col_widths)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def img(path: Path, width=6.5 * inch) -> Image | Paragraph:
    if path is None or not Path(path).exists():
        return Paragraph("<i>[figure unavailable]</i>", styles()["Small"])
    im = Image(str(path))
    # keep aspect
    iw, ih = im.wrap(0, 0)
    if iw <= 0:
        return Paragraph("<i>[figure unavailable]</i>", styles()["Small"])
    ratio = ih / iw
    im.drawWidth = width
    im.drawHeight = width * ratio
    return im


def build_pdf(df: pd.DataFrame, figs: dict) -> Path:
    ss = styles()
    labeling = load_json("labeling_report.json")
    errors = load_json("error_analysis_summary.json")
    ensemble = load_json("ensemble_metrics.json")

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="ADHD Thesis Final Results",
        author="BookVerse / ADHD Thesis Pipeline",
    )

    story = []

    # Cover
    story.append(Spacer(1, 1.2 * inch))
    story.append(Paragraph("ADHD Comment Classification", ss["CoverTitle"]))
    story.append(Paragraph("Final Results & Evaluation Report", ss["CoverTitle"]))
    story.append(Spacer(1, 0.3 * inch))
    story.append(
        Paragraph(
            "Reddit ADHD comments as primary source · TF-IDF+XGBoost · BERT · RoBERTa · DistilBERT · Ensemble · XAI",
            ParagraphStyle("sub", parent=ss["BodyText"], alignment=TA_CENTER, fontSize=10, textColor=colors.HexColor("#555555")),
        )
    )
    story.append(Spacer(1, 0.5 * inch))

    best_f1_idx = df["f1"].astype(float).idxmax()
    best_acc_idx = df["accuracy"].astype(float).idxmax()
    story.append(
        Paragraph(
            f"<b>Best F1-score:</b> {df.loc[best_f1_idx, 'display']} "
            f"({float(df.loc[best_f1_idx, 'f1']):.4f}) &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Best Accuracy:</b> {df.loc[best_acc_idx, 'display']} "
            f"({float(df.loc[best_acc_idx, 'accuracy']):.4f})",
            ss["Highlight"],
        )
    )
    story.append(Spacer(1, 0.4 * inch))
    story.append(
        Paragraph(
            "Evaluation metrics used throughout: <b>Accuracy</b>, <b>Precision</b>, "
            "<b>Recall</b>, <b>F1-score</b>, and <b>ROC-AUC</b>.",
            ParagraphStyle("c", parent=ss["BodyText"], alignment=TA_CENTER, fontSize=10),
        )
    )
    story.append(PageBreak())

    # 1. Dataset / ADHD results
    story.append(Paragraph("1. Final Labeled ADHD Dataset", ss["Section"]))
    story.append(
        Paragraph(
            "Labels are created from <b>ADHD-comment.csv only</b> "
            "(Reddit <b><link href='https://www.reddit.com/r/ADHD/'>https://www.reddit.com/r/ADHD/</link></b>). "
            "<b>Combined Data is not used.</b> "
            "ADHD (1) = comments matching ADHD experiential/content criteria; "
            "Control (0) = quality comments from the <b>same file</b> that do not meet those criteria.",
            ss["BodyJust"],
        )
    )

    n_adhd = labeling.get("class_counts", {}).get("1", labeling.get("sample_size_per_class", "—"))
    n_ctrl = labeling.get("class_counts", {}).get("0", labeling.get("sample_size_per_class", "—"))
    ds_info = [
        ["Item", "Value"],
        ["Criteria version", str(labeling.get("criteria_version", "labeling_criteria_v1.0"))],
        ["ADHD comments (final)", str(n_adhd)],
        ["Control comments (final)", str(n_ctrl)],
        ["Total labeled samples", str(int(n_adhd) + int(n_ctrl) if str(n_adhd).isdigit() else "—")],
        ["Random seed", str(labeling.get("random_state", 42))],
        ["Only data file", "ADHD-comment.csv (r/ADHD)"],
        ["Combined Data used", "No"],
        ["Control definition", "Non-ADHD-relevant comments inside ADHD-comment.csv"],
        ["Min chars / tokens", f"{labeling.get('inclusion', {}).get('min_chars', 40)} / {labeling.get('inclusion', {}).get('min_tokens', 8)}"],
    ]
    story.append(simple_table(ds_info, col_widths=[2.4 * inch, 4.2 * inch]))
    story.append(Spacer(1, 0.2 * inch))
    if figs.get("balance"):
        story.append(img(figs["balance"], width=4.8 * inch))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph("Sample ADHD-labeled comments (from final dataset)", ss["BodyJust"]))
    adhd_rows = make_adhd_sample_table_data(5)
    # wrap long text cells
    wrapped = [adhd_rows[0]]
    for r in adhd_rows[1:]:
        wrapped.append([r[0], r[1], r[2], Paragraph(r[3], ss["Small"])])
    story.append(simple_table(wrapped, col_widths=[0.35 * inch, 0.7 * inch, 1.5 * inch, 4.0 * inch]))
    story.append(PageBreak())

    # 2. Final comparison table
    story.append(Paragraph("2. Final Model Comparison & Evaluation", ss["Section"]))
    story.append(
        Paragraph(
            "All models were evaluated on the held-out test set using Accuracy, Precision, Recall, "
            "F1-score, and ROC-AUC. Green cells mark the best score in each metric column.",
            ss["BodyJust"],
        )
    )
    story.append(Spacer(1, 0.1 * inch))
    story.append(metric_table(df))
    story.append(Spacer(1, 0.2 * inch))
    story.append(img(figs["comparison"], width=6.6 * inch))
    story.append(PageBreak())

    story.append(Paragraph("3. Best Model by Metric", ss["Section"]))
    story.append(img(figs["best"], width=6.2 * inch))
    story.append(Spacer(1, 0.2 * inch))

    # Per-model summary bullets
    story.append(Paragraph("Model-by-model summary", ss["BodyJust"]))
    lines = []
    for _, row in df.iterrows():
        lines.append(
            f"<b>{row['display']}</b>: Acc={float(row['accuracy']):.3f}, "
            f"Prec={float(row['precision']):.3f}, Rec={float(row['recall']):.3f}, "
            f"F1={float(row['f1']):.3f}, ROC-AUC={float(row['roc_auc']):.3f}"
        )
    story.append(Paragraph("<br/>".join(lines), ss["BodyJust"]))

    if ensemble:
        members = ensemble.get("members", [])
        story.append(
            Paragraph(
                f"<b>Ensemble members:</b> {', '.join(DISPLAY_NAMES.get(m, m) for m in members)}. "
                "Soft voting weighted by each member’s F1-score.",
                ss["BodyJust"],
            )
        )
    story.append(PageBreak())

    # 4. Efficiency
    story.append(Paragraph("4. DistilBERT Efficiency Comparison", ss["Section"]))
    story.append(
        Paragraph(
            "DistilBERT is compared with BERT and RoBERTa on parameter count and inference throughput "
            "(samples/second), alongside classification metrics from Section 2.",
            ss["BodyJust"],
        )
    )
    eff_path = SRC_ROOT / "results" / "efficiency_comparison.csv"
    if not eff_path.exists():
        eff_path = FINAL_RESULTS / "efficiency_comparison.csv"
    if eff_path.exists():
        eff = pd.read_csv(eff_path)
        eff_rows = [["Model", "Parameters", "Train (s)", "Infer (s)", "Samples/s", "Device"]]
        for _, r in eff.iterrows():
            eff_rows.append(
                [
                    DISPLAY_NAMES.get(str(r["model"]), str(r["model"])),
                    f"{int(r['params']):,}",
                    f"{float(r['train_seconds']):.1f}",
                    f"{float(r['infer_seconds']):.3f}",
                    f"{float(r['infer_samples_per_sec']):.0f}",
                    str(r.get("device", "")),
                ]
            )
        story.append(simple_table(eff_rows, col_widths=[1.2 * inch, 1.2 * inch, 0.9 * inch, 0.9 * inch, 1.0 * inch, 0.8 * inch]))
    if figs.get("efficiency"):
        story.append(Spacer(1, 0.2 * inch))
        story.append(img(figs["efficiency"], width=6.4 * inch))
    story.append(PageBreak())

    # 5. Error analysis / ADHD result quality
    story.append(Paragraph("5. Error Analysis & Model Limitations", ss["Section"]))
    if errors:
        err_tbl = [
            ["Item", "Value"],
            ["Analyzed model", DISPLAY_NAMES.get(errors.get("model", ""), errors.get("model", ""))],
            ["Test samples", str(errors.get("n_test", ""))],
            ["Misclassified", str(errors.get("n_errors", ""))],
            ["Error rate", f"{float(errors.get('error_rate', 0)):.1%}"],
            ["False positives (Control→ADHD)", str(errors.get("fp", ""))],
            ["False negatives (ADHD→Control)", str(errors.get("fn", ""))],
            ["Mean word count (errors)", f"{float(errors.get('mean_error_word_count', 0)):.1f}"],
        ]
        story.append(simple_table(err_tbl, col_widths=[3.0 * inch, 3.5 * inch]))
        story.append(Spacer(1, 0.15 * inch))
        cues = errors.get("top_cues_in_errors", [])
        if cues:
            cue_txt = ", ".join(f"{c} ({n})" for c, n in cues[:8])
            story.append(Paragraph(f"<b>Frequent cues in misclassified text:</b> {cue_txt}", ss["BodyJust"]))
        lims = errors.get("limitations", [])
        if lims:
            story.append(Paragraph("<b>Limitations</b>", ss["BodyJust"]))
            story.append(
                Paragraph("<br/>".join(f"• {x}" for x in lims), ss["BodyJust"])
            )

    # attach existing plots if present
    for fname, title in (
        ("cm_ensemble.png", "Ensemble confusion matrix"),
        ("error_length_hist.png", "Correct vs misclassified text length"),
        ("shap_bar.png", "SHAP feature importance (TF-IDF + XGBoost)"),
    ):
        p = FINAL_RESULTS / fname
        if not p.exists():
            p = SRC_ROOT / "results" / fname
        if p.exists():
            story.append(Spacer(1, 0.15 * inch))
            story.append(Paragraph(title, ss["BodyJust"]))
            story.append(img(p, width=5.5 * inch))

    story.append(PageBreak())

    # 6. Leakage-Safe Optuna Tuning, 5-Fold CV & Post-Tune Ensemble
    opt_dir = FINAL_RESULTS / "optimization"
    exp_path = opt_dir / "experiment_summary.json"
    cv_path = opt_dir / "cv_summary.csv"
    if exp_path.exists():
        exp = json.loads(exp_path.read_text(encoding="utf-8"))
        story.append(Paragraph("6. Leakage-Safe Tuning, 5-Fold CV & Post-Tune Ensemble", ss["Section"]))
        story.append(
            Paragraph(
                "All hyperparameter searches and 5-fold cross-validation ran strictly inside the frozen 70% training split "
                "(2,799 rows; vectorizers fit inside each training fold only). The 15% validation split (600 rows) monitored "
                "early stopping and calibrated the post-tune ensemble weights, and the frozen 15% test split (600 rows) was scored once.",
                ss["BodyJust"],
            )
        )
        if cv_path.exists():
            cv_df = pd.read_csv(cv_path)
            cv_rows = [["Model", "Accuracy (mean±std)", "F1 (mean±std)", "ROC-AUC (mean±std)"]]
            for _, r in cv_df.iterrows():
                cv_rows.append(
                    [
                        DISPLAY_NAMES.get(str(r["model"]), str(r["model"])),
                        f"{float(r['accuracy_mean']):.4f} ± {float(r['accuracy_std']):.4f}",
                        f"{float(r['f1_mean']):.4f} ± {float(r['f1_std']):.4f}",
                        f"{float(r['roc_auc_mean']):.4f} ± {float(r['roc_auc_std']):.4f}",
                    ]
                )
            story.append(simple_table(cv_rows, col_widths=[2.0 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch]))
            story.append(Spacer(1, 0.15 * inch))

        ens_opt = exp.get("ensemble") or {}
        if ens_opt.get("test_metrics"):
            tm = ens_opt["test_metrics"]
            vm = ens_opt.get("validation_metrics", {})
            weights_txt = ", ".join(
                f"{DISPLAY_NAMES.get(k, k)}: {v:.3f}"
                for k, v in (ens_opt.get("weights") or {}).items()
                if v > 0.001
            )
            story.append(
                Paragraph(
                    f"<b>Post-Tune Ensemble ({ens_opt.get('strategy', '')}, thresh={ens_opt.get('threshold', 0.5):.2f}):</b> "
                    f"Val Accuracy = {float(vm.get('accuracy', 0)):.4f} (AUC = {float(vm.get('roc_auc', 0)):.4f}) → "
                    f"Held-Out Test Accuracy = {float(tm['accuracy']):.4f}, F1 = {float(tm['f1']):.4f}, "
                    f"ROC-AUC = {float(tm['roc_auc']):.4f}.<br/><b>Active member weights:</b> {weights_txt}.",
                    ss["BodyJust"],
                )
            )

        for fname, title in (
            ("cv_mean_std.png", "Stratified 5-fold CV mean ± std (training split)"),
            ("heldout_comparison.png", "Frozen held-out test comparison (all tuned models + post-tune ensemble)"),
        ):
            p = opt_dir / fname
            if p.exists():
                story.append(Spacer(1, 0.12 * inch))
                story.append(Paragraph(title, ss["BodyJust"]))
                story.append(img(p, width=6.2 * inch))
        story.append(PageBreak())

    # 7. Folder contents index
    story.append(Paragraph("7. Thesis Final Folder Contents", ss["Section"]))
    story.append(
        Paragraph(
            "All presentation materials are collected under a single folder: "
            f"<b>{FINAL_ROOT}</b>",
            ss["BodyJust"],
        )
    )
    index_rows = [
        ["Path", "Description"],
        ["ADHD_Thesis_Final_Results.pdf", "This report (primary deliverable)"],
        ["data/final_labeled_adhd_dataset.csv", "Final labeled ADHD + Control dataset"],
        ["data/labeling_report.json", "Labeling filter counts & criteria version"],
        ["results/model_comparison.csv", "Accuracy / Precision / Recall / F1 / ROC-AUC"],
        ["results/efficiency_comparison.csv", "Params & speed for transformers"],
        ["results/error_analysis.csv", "Misclassified comments"],
        ["results/*.png / *.html", "SHAP, LIME, attention, confusion plots"],
        ["figures/", "Charts embedded in this PDF"],
        ["docs/LABELING_METHODOLOGY.md", "Final labeling methodology"],
        ["models_info/", "Per-model metric JSON summaries"],
    ]
    story.append(simple_table(index_rows, col_widths=[3.2 * inch, 3.4 * inch]))
    story.append(Spacer(1, 0.3 * inch))
    story.append(
        Paragraph(
            "Regenerate this PDF anytime with: <b>py -3 generate_pdf_report.py</b>",
            ss["Small"],
        )
    )

    doc.build(story)
    return PDF_PATH


def write_folder_readme(df: pd.DataFrame) -> None:
    best = df.loc[df["f1"].astype(float).idxmax()]
    text = f"""# Thesis Final — ADHD Comment Classification

This folder contains **all presentation-ready results** in one place.

## Primary deliverable
- **`ADHD_Thesis_Final_Results.pdf`** — clear comparison of Accuracy, Precision, Recall, F1-score, ROC-AUC, ADHD dataset summary, efficiency, and error analysis.

## Best model (by F1)
- **{best['display']}** — F1 = {float(best['f1']):.4f}, Accuracy = {float(best['accuracy']):.4f}, ROC-AUC = {float(best['roc_auc']):.4f}

## Regenerate PDF
```bash
py -3 generate_pdf_report.py
```

Source pipeline lives in `Documents/Thesis F`. This folder is the synced presentation pack.
"""
    (FINAL_ROOT / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    print("Syncing artifacts into Thesis Final …")
    sync_artifacts()

    df = load_comparison()
    # also write a clean presentation CSV
    out_cmp = FINAL_RESULTS / "final_metrics_comparison.csv"
    present = df[["display"] + METRIC_COLS].copy()
    present.columns = ["Model"] + [METRIC_LABELS[c] for c in METRIC_COLS]
    for c in present.columns[1:]:
        present[c] = present[c].astype(float).map(lambda x: round(x, 4))
    present.to_csv(out_cmp, index=False)
    print(f"Wrote {out_cmp}")

    print("Building figures …")
    figs = {
        "comparison": make_comparison_chart(df),
        "best": make_best_metric_bars(df),
        "efficiency": make_efficiency_chart(),
        "balance": make_class_balance_chart(load_json("labeling_report.json")),
    }

    print("Building PDF …")
    pdf = build_pdf(df, figs)
    if not (FINAL_ROOT / "README.md").exists():
        write_folder_readme(df)

    # copy generator into Thesis Final for convenience
    this_file = Path(__file__).resolve()
    if this_file.parent != FINAL_ROOT:
        shutil.copy2(this_file, FINAL_ROOT / "generate_pdf_report.py")

    print("=" * 60)
    print("DONE")
    print(f"Thesis Final folder: {FINAL_ROOT}")
    print(f"PDF report:          {pdf}")
    print("=" * 60)
    print(present.to_string(index=False))


if __name__ == "__main__":
    main()
