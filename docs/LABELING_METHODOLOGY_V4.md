# Labeling methodology v4.0

**In one sentence:** every writer in this dataset told us whether they have ADHD; we hide that sentence and ask the model to guess from the rest.

It is meant to replace the v3.0 rules in `LABELING_METHODOLOGY.md`. For now the v3.0 files are unchanged, and the demo and both PDFs still use them.

## 1. Why v3.0 had to change

v3.0 called a comment ADHD when it contained ADHD or medicine words, then deleted many of those words before training. The deleted words left gaps, and the gaps gave the label away.

| Check on v3.0 | Accuracy |
|---|---|
| Rule: "a word was deleted, so it is ADHD" | 84.8% |
| Text length only | 68.1% |
| Best model (tuned RoBERTa, test set) | 84.5% |

A direct test on 160 Control comments confirms it. RoBERTa called 11.9% of them ADHD as written, 10.0% after swapping one word for "stuff", and 38.1% after deleting that same word.

## 2. The v4.0 rule

| Label | What the writer says | Made-up examples |
|---|---|---|
| ADHD (1) | They have ADHD | "I have ADHD and I love cooking." |
| Control (0) | They do not have ADHD | "I don't have ADHD, but my husband does." / "I'm the non-ADHD partner." |
| Left out | Unclear, uncertain or reported | "My doctor says I don't have ADHD." / "Maybe I don't have ADHD." / questions, quotes, undiagnosed writers |

Both classes come from r/ADHD and are found through the same kind of remark ("I have" / "I don't have"). We first tried "I was diagnosed with ADHD" for the ADHD class. Models then scored about 64%, but mostly because diagnosis stories (school, childhood, tests) differ in topic from "I don't have ADHD, but..." advice. With the matching remark that advantage disappeared.

Comments from relatives who never state their own status ("my son has ADHD") are not used. In a sample of 50, about one in five of those writers had ADHD too.

## 3. What the model sees

Two kinds of sentence are removed whole, in both classes:

1. sentences that mention ADHD, a diagnosis, treatment, medicine, doctors or tests;
2. sentences about another person ("my husband", "he", "she"), because they do not describe the writer.

No word is ever cut out of a sentence, so there are no gaps.

> **Original (made up):** I don't have ADHD, but my husband does. I still lose my keys every day. He takes medication. Loud music helps me clean.
>
> **Model sees:** I still lose my keys every day. Loud music helps me clean.

New text typed into a demo must go through the same function, `model_text()` in `optimization/labeling.py`.

## 4. Making the classes comparable

Each Control text is paired with one ADHD text of the same type (comment or post), from about the same time, with similar length, number of removed sentences and use of "I", "you", "they" and "we".

| Step | ADHD | Control |
|---|---|---|
| Clear statements found in 3,356,541 comments and 179,564 posts | 9,707 | 974 |
| At least 10 words left, repeats removed | 7,567 | 722 |
| **Final dataset** (1,164 comments, 280 posts, Dec 2011 to May 2021) | **722** | **722** |

**Are the labels right?** An AI assistant read 150 randomly chosen statements: 50 of 50 ADHD and 97 of 100 Control were clearly right. The two clear mistakes were then fixed. The ADHD-Lang authors report 97% for their own rule [1]. **Still to do:** two team members should fill in `data/labels_v4_check.csv` (200 statements) without looking at the labels, so the thesis can report human agreement.

## 5. Results

5-fold cross-validation with your tuned v3.0 settings. A whole calendar month always stays in one fold. Chance is 50%, and the margin is about 2.6 points.

| Test on v4.0 | Accuracy | AUC |
|---|---|---|
| All shortcuts together (length, sentences removed, pronouns) | 48.8% | 0.477 |
| Tuned Logistic Regression | 56.7% | 0.584 |
| Tuned Random Forest | 52.7% | 0.539 |
| Tuned XGBoost | 51.8% | 0.536 |
| Old v3.0 demo model (Logistic Regression) | 52.1% | 0.533 |
| Old v3.0 best model (RoBERTa, 84.5% on its own test set) | 53.5% | 0.570 |
| RoBERTa's language features with a new classifier trained on v4.0 | 56.9% | 0.589 |

The two RoBERTa rows were calculated without PyTorch, using a copy of the network that reproduced its v3.0 test result exactly.

## 6. What this means for the thesis

- The v3.0 scores must not be described as detecting ADHD-like writing. They mostly measure traces of deleted keywords.
- With fair labels, one comment says very little about whether its writer has ADHD. Many are neutral remarks that anybody could write.
- This fits published work. ADHD-Lang reaches 74% to 77% accuracy, but by combining all of each person's posts and with an ordinary control group [1].
- v4.0 is therefore an honest test set and strong evidence for a chapter on label leakage. It is too hard to be the main task of a working screening tool.

## 7. Limits

- Labels are what people say about themselves, not a clinical diagnosis.
- Control writers chose to visit r/ADHD, often for a relative. They are not the general public.
- The raw files have no author names, so one person writing in two different months could appear in both training and test data.
- 1,444 texts is small, and all are English Reddit posts.
- The texts are personal. Report results in total and do not publish quotes or IDs.

## 8. How to run it

```
python build_labels_v4.py --comments "<path>/ADHD-comment.csv" --posts "<path>/ADHD.csv"
python evaluate_labels_v4.py
python evaluate_labels_v4.py --transformer roberta     (needs a GPU; also bert, distilbert)
python -m unittest tests.test_labeling
```

The transformer option reuses the training code from the v3.0 experiments. Its fold logic was tested here with a stand-in model, but it has not yet been run on a GPU.

## Reference

[1] D. Wiechmann, E. Kerz, E. Kempa, Y. Qiao, "ADHD-Lang: A Large-Scale Social Media Dataset for Verbal Behavior and Digital Phenotyping in Adult ADHD", LREC 2026. https://aclanthology.org/2026.lrec-1.577/ Note its data terms: the authors share feature representations, not the posts themselves, and ask for ethics approval.
