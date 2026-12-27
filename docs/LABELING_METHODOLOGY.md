# Final Labeling Methodology — ADHD-comment.csv ONLY

**Official source community:** [https://www.reddit.com/r/ADHD/](https://www.reddit.com/r/ADHD/)  
**Only data file used:** `ADHD-comment.csv`  
**Combined Data.csv is NOT used.**  
**Criteria version:** `labeling_criteria_v3.0_adhd_comment_only`

---

## Principle

All comments come from the Reddit ADHD community dump (`ADHD-comment.csv`).  
We **do not** import an external control corpus.

Inside this single file we assign binary labels with **content criteria**:

| Label | Meaning |
|-------|---------|
| **1 (ADHD)** | Comment shows ADHD-relevant experiential content (symptoms, diagnosis/meds, executive difficulties, etc.) |
| **0 (Control)** | Comment passes quality filters but does **not** meet ADHD-content criteria (general chat / non-relevant text in the same dump) |

---

## Label rules

| Rule | Condition | Label |
|------|-----------|-------|
| **L1_strong** | Strong ADHD identity/meds/diagnosis pattern (e.g. “my ADHD”, Adderall, time blindness, RSD) | `1` |
| **L1_multi** | Matches ≥ 2 ADHD criteria categories (attention, hyperactivity, impulsivity, executive function, organization, emotion, identity/meds) | `1` |
| **L0** | Quality OK but below ADHD criteria threshold | `0` |
| Drop | Empty, deleted, bot, too short, non-Latin | unlabeled |

---

## ADHD criteria categories (examples)

1. Attention / focus / distraction  
2. Hyperactivity / restlessness  
3. Impulsivity  
4. Executive function / procrastination / forgetfulness  
5. Organization / lateness  
6. Emotional regulation / RSD  
7. Identity / diagnosis / ADHD medication terms  

---

## Quality filters (both classes)

- Not `[deleted]` / `[removed]` / empty  
- ≥ 40 characters and ≥ 8 tokens  
- Latin-script ratio ≥ 0.70  
- Not AutoModerator / bot boilerplate  
- Deduplicate exact cleaned text  
- Balance both classes to size `N` (default 2000)

---

## Outputs

- `data/final_labeled_adhd_dataset.csv`  
- `data/labeling_report.json` (`combined_data_used: false`)

## Feature note

For **training features**, explicit leakage terms may still be stripped so models learn broader language patterns — that does not change the stored labels.
