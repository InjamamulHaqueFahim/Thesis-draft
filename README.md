# ADHD-related comment classification

Thesis project: *Explainable and Interactive ADHD Risk Screening from Text Using NLP and Human-in-the-Loop Feedback* (BRAC University, B.Sc. in Computer Science and Engineering).

Six models and an ensemble decide whether a Reddit comment is ADHD-related. A local web demo shows the score, explains it with SHAP and LIME, and collects feedback that a researcher reviews before any retraining.

## Results

600 test comments that no model was trained on. Data: 4,000 r/ADHD comments (3,999 after cleaning), labeling criteria v3.0.

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| XGBoost | **95.7%** | 0.955 | 0.989 |
| Random Forest | 94.7% | 0.945 | 0.985 |
| Ensemble of all six | 94.5% | 0.945 | 0.987 |
| Logistic Regression | 94.2% | 0.940 | 0.984 |
| RoBERTa | 91.0% | 0.906 | 0.963 |
| BERT | 90.2% | 0.903 | 0.973 |
| DistilBERT | 90.0% | 0.899 | 0.973 |

**What this means:** the labels come from keyword-based criteria, so accuracy measures agreement with those criteria. It does not show that the models can detect ADHD in a person. A keyword rule without machine learning reaches 93.0% on the same test. The full method, both test scorings and the limits are in [docs/FULL_TEXT_RESULTS.md](docs/FULL_TEXT_RESULTS.md).

## Run the demo

Windows, Python 3.11 and [Git LFS](https://git-lfs.com):

```
git lfs install
git clone <address of this repository>
cd <folder>
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python app.py
```

`requirements-lock.txt` lists the exact versions the models were saved with. If PyTorch reports a missing DLL, install the latest [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist).

Then open http://127.0.0.1:5000. After the first setup, `RUN_PROJECT.bat` starts it. Examples and the researcher dashboard are explained in [HOW_TO_RUN_DEMO.txt](HOW_TO_RUN_DEMO.txt).

## What is where

| Path | Contents |
|---|---|
| `app.py`, `templates/`, `static/` | The web demo |
| `train_full_text.py` | Trains the current models, builds the ensemble, scores the test set |
| `optimization/` | Shared code: data, cleaning, models, explanations, feedback |
| `data/` | The labeled comments. `labels_v4.csv` is a second set of labels, used only as a check |
| `models/full_text/`, `results/full_text/` | Current models and results |
| `models/optimization/`, `results/`, `BERT_Model/`, `RoBERTa_Model/`, `thesis_t1.py` | Earlier experiments |
| `docs/` | Labeling methods and results |
| `tests/` | Run with `python -m unittest tests.test_protocol tests.test_labeling` |

The two PDF reports describe the earlier experiments and have not been updated yet.

## Not included

Training checkpoints (about 12.5 GB), the Python environment and the demo's feedback database.

## Privacy

The data contains Reddit comments about people's health. Keep this repository private, and report results without quotes or comment IDs.

**This is a research demo, not a medical diagnosis.**
