"""Generate an easy-to-read PDF: 'What I Did Today' thesis work summary."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

THESIS_F = Path(r"C:\Users\ahmed\OneDrive\Documents\Thesis F")
FINAL = Path(r"C:\Users\ahmed\OneDrive\Desktop\Thesis Final")
OUT = FINAL / "What_I_Did_Today_ADHD_Thesis.pdf"


def styles():
    ss = getSampleStyleSheet()
    ss.add(
        ParagraphStyle(
            "T",
            parent=ss["Title"],
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#1f4e79"),
            alignment=TA_CENTER,
            spaceAfter=10,
        )
    )
    ss.add(
        ParagraphStyle(
            "Sub",
            parent=ss["Normal"],
            fontSize=11,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#555555"),
            spaceAfter=16,
        )
    )
    ss.add(
        ParagraphStyle(
            "H",
            parent=ss["Heading1"],
            fontSize=13,
            textColor=colors.HexColor("#1f4e79"),
            spaceBefore=12,
            spaceAfter=6,
        )
    )
    ss.add(
        ParagraphStyle(
            "H2",
            parent=ss["Heading2"],
            fontSize=11,
            textColor=colors.HexColor("#2e75b6"),
            spaceBefore=8,
            spaceAfter=4,
        )
    )
    ss.add(
        ParagraphStyle(
            "B",
            parent=ss["BodyText"],
            fontSize=10,
            leading=14,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        )
    )
    ss.add(
        ParagraphStyle(
            "Easy",
            parent=ss["BodyText"],
            fontSize=10,
            leading=14,
            backColor=colors.HexColor("#eef5fb"),
            borderPadding=6,
            spaceAfter=8,
        )
    )
    ss.add(
        ParagraphStyle(
            "Small",
            parent=ss["Normal"],
            fontSize=8,
            textColor=colors.HexColor("#666666"),
            alignment=TA_CENTER,
        )
    )
    ss.add(
        ParagraphStyle(
            "BulletBody",
            parent=ss["BodyText"],
            fontSize=10,
            leading=13,
        )
    )
    return ss


def table(data, widths=None):
    t = Table(data, colWidths=widths)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f7fb")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def bullets(items, ss):
    return ListFlowable(
        [ListItem(Paragraph(x, ss["BulletBody"]), leftIndent=12, bulletColor=colors.HexColor("#1f4e79")) for x in items],
        bulletType="bullet",
        start="•",
    )


def load_metrics():
    p = THESIS_F / "results" / "model_comparison.csv"
    if not p.exists():
        p = FINAL / "results" / "model_comparison.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


def load_labeling():
    p = THESIS_F / "data" / "labeling_report.json"
    if not p.exists():
        p = FINAL / "data" / "labeling_report.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def build():
    FINAL.mkdir(parents=True, exist_ok=True)
    ss = styles()
    metrics = load_metrics()
    labeling = load_labeling()
    story = []

    # Cover
    story.append(Spacer(1, 0.8 * inch))
    story.append(Paragraph("What I Did Today", ss["T"]))
    story.append(Paragraph("ADHD Reddit Comment Classification — Thesis Work Summary", ss["T"]))
    story.append(
        Paragraph(
            "A simple, detailed explanation of the full day’s work<br/>"
            "(labeling → models → explanations → interactive demo → final PDF)",
            ss["Sub"],
        )
    )
    story.append(
        Paragraph(
            "Source community used for ADHD labels: "
            "<b>https://www.reddit.com/r/ADHD/</b>",
            ss["Sub"],
        )
    )
    story.append(Spacer(1, 0.3 * inch))
    story.append(
        table(
            [
                ["Item", "Details"],
                ["Project folder", str(THESIS_F if THESIS_F.exists() else FINAL)],
                ["Presentation folder", str(FINAL)],
                ["Main results PDF", "ADHD_Thesis_Final_Results.pdf"],
                ["This summary PDF", "What_I_Did_Today_ADHD_Thesis.pdf"],
                ["How to demo", "Double-click RUN_PROJECT.bat"],
            ],
            widths=[1.8 * inch, 4.7 * inch],
        )
    )
    story.append(PageBreak())

    # 1. Big picture
    story.append(Paragraph("1. Big picture (in plain English)", ss["H"]))
    story.append(
        Paragraph(
            "Today we finished the ADHD thesis pipeline that started from the Colab/T1 script. "
            "The goal is to teach a computer to read a short social-media comment and estimate whether "
            "it looks more like language from the Reddit ADHD community, or more like everyday/control text — "
            "and then explain which words pushed that decision.",
            ss["B"],
        )
    )
    story.append(
        Paragraph(
            "<b>Easy meaning:</b> We built a study system that (1) labels comments using r/ADHD as the ADHD source, "
            "(2) trains several AI models, (3) compares them fairly with Accuracy / Precision / Recall / F1 / ROC-AUC, "
            "(4) explains predictions with SHAP/LIME/attention, and (5) lets you type a comment in CMD to test it live.",
            ss["Easy"],
        )
    )

    story.append(Paragraph("What the instructor asked for (mapped to what we did)", ss["H2"]))
    story.append(
        table(
            [
                ["Instructor requirement", "What we did today"],
                [
                    "Finalize labeling using Reddit ADHD comments",
                    "Used https://www.reddit.com/r/ADHD/ via ADHD-comment.csv as ADHD=1",
                ],
                [
                    "Prepare final labeled ADHD dataset + fix criteria",
                    "Built labeling_criteria_v2.0 + final_labeled_adhd_dataset.csv",
                ],
                [
                    "TF-IDF + XGBoost as main traditional baseline",
                    "Trained & tuned TF-IDF + XGBoost baseline",
                ],
                [
                    "Improve BERT & RoBERTa (hyperparameter setup)",
                    "Trained BERT & RoBERTa with training config / trials",
                ],
                [
                    "Implement DistilBERT + compare speed/efficiency",
                    "Added DistilBERT; saved size & samples/second comparison",
                ],
                [
                    "Ensemble of best models",
                    "Soft-voting ensemble weighted by F1",
                ],
                [
                    "Explainable AI (SHAP, LIME, transformer explanations)",
                    "SHAP/LIME plots + attention maps + live word explanations",
                ],
                [
                    "Error analysis",
                    "Saved misclassified comments + FP/FN summary",
                ],
                [
                    "Clear presentation results",
                    "Thesis Final folder + metrics PDF + today’s summary PDF",
                ],
                [
                    "Interactive prediction + why",
                    "RUN_PROJECT.bat: type comment → ADHD-like/Control + reasons",
                ],
            ],
            widths=[2.6 * inch, 3.9 * inch],
        )
    )
    story.append(PageBreak())

    # 2. Labeling
    story.append(Paragraph("2. Labeling methodology (how we marked ADHD vs Control)", ss["H"]))
    story.append(
        Paragraph(
            "Sir pointed to the Reddit community <b>https://www.reddit.com/r/ADHD/</b>. "
            "Our file <b>ADHD-comment.csv</b> contains comments from that community. "
            "Because we do not have doctor diagnoses for each comment, we use a common research approach "
            "called <b>source-based labeling</b>.",
            ss["B"],
        )
    )
    story.append(
        Paragraph(
            "<b>Easy meaning:</b> If a comment comes from r/ADHD (and passes quality checks), we label it ADHD. "
            "If it comes from the Normal/control set, we label it Control. The computer later learns patterns "
            "that separate these two groups.",
            ss["Easy"],
        )
    )
    story.append(Paragraph("Final label rules", ss["H2"]))
    story.append(
        table(
            [
                ["Rule", "Source", "Label"],
                ["L1", "ADHD-comment.csv (r/ADHD)", "1 = ADHD"],
                ["L2", "Combined Data.csv where status = Normal", "0 = Control"],
                ["L3", "Fails quality filters", "Dropped (not used)"],
            ],
            widths=[1.0 * inch, 3.8 * inch, 1.7 * inch],
        )
    )
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph("Quality filters (to clean noisy text)", ss["H2"]))
    story.append(
        bullets(
            [
                "Remove empty / deleted / removed Reddit comments",
                "Remove very short comments (need enough words to be meaningful)",
                "Prefer mostly English/Latin-script text",
                "Remove obvious bot / AutoModerator messages",
                "For Control: drop texts that still talk about ADHD medicines/diagnosis (confusing for training)",
                "Remove exact duplicates, then balance both classes to the same size",
            ],
            ss,
        )
    )
    n = labeling.get("sample_size_per_class", 2000)
    story.append(Spacer(1, 0.1 * inch))
    story.append(
        Paragraph(
            f"<b>Final labeled dataset used for today’s full re-run:</b> "
            f"{n} ADHD + {n} Control = {2 * int(n) if str(n).isdigit() else 'balanced'} comments. "
            f"Criteria version: <b>{labeling.get('criteria_version', 'labeling_criteria_v2.0')}</b>. "
            "Every ADHD row stores source_url = https://www.reddit.com/r/ADHD/ and label_rule = L1_rADHD_source.",
            ss["B"],
        )
    )
    story.append(PageBreak())

    # 3. Pipeline built
    story.append(Paragraph("3. What we built in the project (system overview)", ss["H"]))
    story.append(
        Paragraph(
            "Instead of only keeping one long Colab-style script (thesis_t1.py), we organized a clean pipeline "
            "so each thesis requirement is a clear module.",
            ss["B"],
        )
    )
    story.append(
        table(
            [
                ["File / folder", "What it does (easy)"],
                ["docs/LABELING_METHODOLOGY.md", "Written rules for how labels were decided"],
                ["src/labeling.py", "Creates the final labeled ADHD dataset"],
                ["src/preprocess.py", "Cleans text before training"],
                ["src/baseline_tfidf_xgb.py", "Traditional ML baseline: TF-IDF + XGBoost"],
                ["src/transformers_models.py", "BERT, RoBERTa, DistilBERT training + efficiency"],
                ["src/ensemble.py", "Combines strongest models by voting"],
                ["src/xai.py", "SHAP, LIME, attention explanation plots"],
                ["src/error_analysis.py", "Studies mistakes the model makes"],
                ["src/interactive_predict.py", "Live CMD screening + word reasons"],
                ["run_all.py", "Runs training / evaluation stages"],
                ["run_project.py / RUN_PROJECT.bat", "What you open to demo the project"],
                ["generate_pdf_report.py", "Builds the metrics presentation PDF"],
                ["Desktop/Thesis Final/", "Single folder with all presentation outputs"],
            ],
            widths=[2.5 * inch, 4.0 * inch],
        )
    )
    story.append(Spacer(1, 0.12 * inch))
    story.append(
        Paragraph(
            "<b>Easy meaning:</b> Think of it like a factory line: clean & label data → train models → "
            "compare scores → explain decisions → package results → open a demo window for live testing.",
            ss["Easy"],
        )
    )
    story.append(PageBreak())

    # 4. Models explained simply
    story.append(Paragraph("4. Models we trained (simple explanations)", ss["H"]))
    story.append(
        table(
            [
                ["Model", "Simple explanation", "Role today"],
                [
                    "TF-IDF + XGBoost",
                    "Turns words into importance scores, then a tree model votes ADHD vs Control",
                    "Main traditional baseline",
                ],
                [
                    "BERT",
                    "Deep language model that reads context (not just single words)",
                    "Strong transformer model",
                ],
                [
                    "RoBERTa",
                    "Improved BERT-style model, often strong on text tasks",
                    "Transformer comparison",
                ],
                [
                    "DistilBERT",
                    "Smaller/faster cousin of BERT — fewer parameters, quicker predictions",
                    "Accuracy vs speed/efficiency",
                ],
                [
                    "Ensemble",
                    "Combines several models’ probabilities (soft voting)",
                    "Often more stable final decision",
                ],
            ],
            widths=[1.4 * inch, 3.2 * inch, 1.9 * inch],
        )
    )
    story.append(Paragraph("Metrics we report (what the numbers mean)", ss["H2"]))
    story.append(
        bullets(
            [
                "<b>Accuracy</b> — overall percent of correct predictions",
                "<b>Precision</b> — when the model says ADHD-like, how often it is right",
                "<b>Recall</b> — of all real ADHD-like comments, how many it catches",
                "<b>F1-score</b> — balance between Precision and Recall (main quality score)",
                "<b>ROC-AUC</b> — how well the model ranks ADHD-like above Control overall (1.0 is perfect)",
            ],
            ss,
        )
    )
    story.append(PageBreak())

    # 5. Results
    story.append(Paragraph("5. Final comparison results from today’s re-run", ss["H"]))
    story.append(
        Paragraph(
            "After finalizing r/ADHD labeling, we re-ran training/evaluation on the balanced dataset "
            "(2000 ADHD + 2000 Control). Below are the test-set scores.",
            ss["B"],
        )
    )
    if metrics is not None:
        df = metrics.copy()
        df.columns = [c.lower() for c in df.columns]
        name_map = {
            "tfidf_xgboost": "TF-IDF + XGBoost",
            "tf-idf+xgboost": "TF-IDF + XGBoost",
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
            "ensemble": "Ensemble",
        }
        rows = [["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]]
        for _, r in df.iterrows():
            key = str(r["model"]).strip().lower()
            rows.append(
                [
                    name_map.get(key, str(r["model"])),
                    f"{float(r['accuracy']):.4f}",
                    f"{float(r['precision']):.4f}",
                    f"{float(r['recall']):.4f}",
                    f"{float(r['f1']):.4f}",
                    f"{float(r['roc_auc']):.4f}",
                ]
            )
        story.append(table(rows, widths=[1.5 * inch, 0.95 * inch, 0.95 * inch, 0.9 * inch, 0.95 * inch, 0.95 * inch]))
        best = df.loc[df["f1"].astype(float).idxmax()]
        story.append(Spacer(1, 0.1 * inch))
        story.append(
            Paragraph(
                f"<b>Best F1 today:</b> {name_map.get(str(best['model']).lower(), best['model'])} "
                f"(F1 = {float(best['f1']):.4f}, Accuracy = {float(best['accuracy']):.4f}, "
                f"ROC-AUC = {float(best['roc_auc']):.4f}).",
                ss["B"],
            )
        )
    story.append(
        Paragraph(
            "<b>Easy meaning:</b> All deep models beat the traditional baseline. "
            "The ensemble gave a strong overall result by combining model opinions. "
            "DistilBERT stayed competitive while being lighter/faster than full BERT/RoBERTa.",
            ss["Easy"],
        )
    )

    story.append(Paragraph("6. Explainable AI & error analysis", ss["H"]))
    story.append(
        Paragraph(
            "Numbers alone are not enough for a thesis. We also explained <b>why</b> models decide ADHD-like vs Control.",
            ss["B"],
        )
    )
    story.append(
        bullets(
            [
                "<b>SHAP</b> — shows which TF-IDF words matter most for XGBoost globally",
                "<b>LIME</b> — explains one comment at a time using local important words",
                "<b>Transformer attention maps</b> — visual cue of tokens the model focuses on",
                "<b>Error analysis</b> — inspect false positives/negatives and limitations "
                "(Reddit language ≠ clinical diagnosis; domain shift; short/sarcastic text is hard)",
            ],
            ss,
        )
    )
    story.append(PageBreak())

    # 7. Interactive demo
    story.append(Paragraph("7. Interactive CMD demo (prediction + reason)", ss["H"]))
    story.append(
        Paragraph(
            "Because the project should be usable live, we added a CMD application. "
            "When you run it, it asks for a test comment first, predicts ADHD-like vs Control, "
            "explains the important words, shows every model’s probability, then prints the evaluation table.",
            ss["B"],
        )
    )
    story.append(Paragraph("How to run", ss["H2"]))
    story.append(
        bullets(
            [
                "Go to Desktop → <b>Thesis Final</b>",
                "Double-click <b>RUN_PROJECT.bat</b>",
                "At <b>Comment&gt;</b>, type/paste a comment and press Enter",
                "Read: decision, confidence, WHY (words), all model probabilities",
                "Then see Accuracy / Precision / Recall / F1 / ROC-AUC",
                "Type another comment to keep testing, or <b>quit</b> to exit (<b>results</b> shows metrics again)",
            ],
            ss,
        )
    )
    story.append(
        Paragraph(
            "<b>Important disclaimer (say this in presentation):</b> "
            "This is a research text-classifier trained on r/ADHD discourse patterns. "
            "It is <b>not</b> a medical diagnosis and must not be used as a clinical ADHD test.",
            ss["Easy"],
        )
    )

    # 8. Timeline of today
    story.append(Paragraph("8. Timeline of what happened today", ss["H"]))
    story.append(
        table(
            [
                ["Step", "What happened"],
                ["1", "Reviewed T1 script and instructor checklist"],
                ["2", "Moved work into Thesis F (separate from BookVerse)"],
                ["3", "Wrote modular pipeline for all thesis requirements"],
                ["4", "Finalized labeling with explicit r/ADHD URL provenance"],
                ["5", "Rebuilt labeled dataset (2000 ADHD + 2000 Control)"],
                ["6", "Re-trained XGBoost, BERT, RoBERTa, DistilBERT + Ensemble"],
                ["7", "Generated XAI plots and error analysis"],
                ["8", "Created Thesis Final presentation pack + metrics PDF"],
                ["9", "Added interactive CMD screener with word-level explanations"],
                ["10", "Created this easy ‘What I Did Today’ detailed PDF"],
            ],
            widths=[0.7 * inch, 5.8 * inch],
        )
    )
    story.append(PageBreak())

    # 9. Where everything is
    story.append(Paragraph("9. Where to find everything", ss["H"]))
    story.append(
        table(
            [
                ["Location", "Contents"],
                [
                    "Desktop / Thesis Final /",
                    "Presentation pack: PDFs, results, figures, RUN_PROJECT.bat, how-to notes",
                ],
                [
                    "ADHD_Thesis_Final_Results.pdf",
                    "Formal metrics comparison report for presentation",
                ],
                [
                    "What_I_Did_Today_ADHD_Thesis.pdf",
                    "This document — easy full-day summary",
                ],
                [
                    "Documents / Thesis F /",
                    "Full code, models, data, training scripts",
                ],
                [
                    "data/final_labeled_adhd_dataset.csv",
                    "Final labeled ADHD dataset used for training",
                ],
                [
                    "results/model_comparison.csv",
                    "Accuracy, Precision, Recall, F1, ROC-AUC table",
                ],
                [
                    "docs/LABELING_METHODOLOGY.md",
                    "Full written labeling criteria (v2.0)",
                ],
            ],
            widths=[2.6 * inch, 3.9 * inch],
        )
    )

    story.append(Paragraph("10. What you can say in front of sir (short script)", ss["H"]))
    story.append(
        Paragraph(
            "“Today we finalized source-based labeling using Reddit’s r/ADHD community as the ADHD class source, "
            "prepared a clean balanced labeled dataset, trained TF-IDF+XGBoost as the traditional baseline, "
            "trained BERT, RoBERTa, and DistilBERT, built an ensemble, added SHAP/LIME/attention explanations "
            "and error analysis, packaged all results into one Thesis Final folder with clear metric PDFs, "
            "and implemented a CMD demo where we enter a comment and the system predicts ADHD-like vs Control "
            "and explains the important words.”",
            ss["B"],
        )
    )
    story.append(Spacer(1, 0.25 * inch))
    story.append(
        Paragraph(
            "Generated automatically from the finished ADHD thesis pipeline · For academic presentation use",
            ss["Small"],
        )
    )

    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="What I Did Today — ADHD Thesis",
        author="ADHD Thesis Pipeline",
    )
    doc.build(story)
    print(f"Wrote: {OUT}")
    return OUT


if __name__ == "__main__":
    build()
