# Results with the full comments

**In one sentence:** on the original 4,000 comments, every model finds "ADHD-related" comments, as our labeling criteria v3.0 define them, with 90% to 96% accuracy.

The data, the labels and the train/validation/test split are the original ones. No new data was used for training or testing.

## 1. Test set results

600 comments that no model was trained on.

| Model | Accuracy before | **Accuracy now** | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 77.7% | **94.2%** | 0.972 | 0.910 | 0.940 | 0.984 |
| Random Forest | 73.5% | **94.7%** | 0.982 | 0.910 | 0.945 | 0.985 |
| XGBoost | 75.7% | **95.7%** | 0.982 | 0.930 | 0.955 | 0.989 |
| DistilBERT | 81.3% | **90.0%** | 0.908 | 0.890 | 0.899 | 0.973 |
| BERT | 81.8% | **90.2%** | 0.893 | 0.913 | 0.903 | 0.973 |
| RoBERTa | 84.5% | **91.0%** | 0.952 | 0.863 | 0.906 | 0.963 |
| Ensemble of all six | 76.2% * | **94.5%** | 0.953 | 0.937 | 0.945 | 0.987 |

"Before" is the same test set with ADHD and medicine words deleted (`results/optimization`).
\* From an older set of models; that ensemble was never rebuilt.

**How sure are these numbers?** With 600 comments, each accuracy can be off by about 2 points. So the best four results cannot really be ranked, and DistilBERT and BERT sit right at 90% and could land slightly below it in a repeat.

## 2. What changed

1. **The models read the full comment.** Before, words such as "ADHD", "Adderall" and "diagnosed" were deleted before training, although the labels were based on such words. The evidence for the label was missing.
2. **Better settings for this input.** The classical models now use whether a word or phrase occurs, not how often, and they keep the word "I" (see section 4). Random Forest first selects the 1,000 most informative phrases. The transformers got a second training stage.

## 3. What this accuracy means, and what it does not

The labels were made by keyword rules. A model that can see those keywords can learn the rules, so high accuracy is expected.

| Check | Accuracy |
|---|---|
| A short hand-written keyword rule, no machine learning, same test set | 93.0% |
| The same six models when ADHD and medicine words are deleted | 73.5% to 84.5% |
| The new models on 1,444 people who said whether they have ADHD, with that statement hidden (50% = guessing) | 51.0% to 52.8% |

**You can say:** the models identify ADHD-related comments, as defined by our criteria, with 90% to 96% accuracy.

**You cannot say:** the models detect ADHD, or detect who has ADHD.

Suggested wording for the thesis:

> On the held-out test set, the models identified ADHD-related comments, as defined by labeling criteria v3.0, with 90.0% to 95.7% accuracy. Because these criteria are keyword-based, this figure measures agreement with the criteria, not the ability to detect ADHD in a person. A keyword rule without machine learning reached 93.0% on the same data. When predicting whether a writer reported having ADHD, the same models scored 51% to 53%, which is close to chance.

## 4. How the test was kept fair

- Same frozen split as before: 2,799 training, 600 validation, 600 test comments. No test comment appears in training or validation.
- Classical settings were chosen by 5-fold cross-validation on the training comments. Transformer versions and ensemble weights were chosen on the validation comments.
- The test set was scored **twice**. After the first scoring, trying out the demo showed a bug: one-letter words were dropped, so "I have ADHD" looked the same as "people have ADHD". The fix was judged by cross-validation on the training comments only (XGBoost 94.4% to 95.2%, Logistic Regression 93.9% to 94.2%, Random Forest 92.4% to 93.1%), and the test set was then scored again. Nothing was changed after that. Please report both:

| | Logistic Regression | Random Forest | XGBoost | Ensemble | DistilBERT, BERT, RoBERTa |
|---|---|---|---|---|---|
| First scoring | 93.7% | 92.7% | 94.3% | 94.0% | 90.0%, 90.2%, 91.0% |
| After the fix | 94.2% | 94.7% | 95.7% | 94.5% | unchanged |

- The same 600 test comments had been scored in earlier experiments with deleted words. Those scores were not used to choose these settings.

## 5. Limits

- **Descriptions without the usual words are missed.** "I keep losing my keys and I can never finish what I start" is scored 1% ADHD-related, because the labeling criteria look for words such as ADHD, medicine names, focus or forgetting.
- **The labels have never been checked by people.** Agreeing with a keyword rule 95% of the time is not the same as being right 95% of the time. Two team members should read 200 to 300 test comments and label them; the models can then be compared with human judgement.
- The transformers were trained once, on a laptop processor, with the word embeddings fixed (plus the lowest 4 layers in BERT and RoBERTa) and only the first 256 tokens of each comment. Full training on a GPU may do better.
- Both PDFs still show the older models. The demo uses the new ones.

## 6. How to repeat it

The `.venv` folder in this project has everything installed. On a new PC, create one and run `pip install -r requirements.txt`.

```
.venv\Scripts\python train_full_text.py classical
.venv\Scripts\python train_full_text.py distilbert
.venv\Scripts\python train_full_text.py bert
.venv\Scripts\python train_full_text.py roberta
.venv\Scripts\python train_full_text.py report
.venv\Scripts\python train_full_text.py deploy     (puts the new models into the demo)
```

Models are saved in `models/full_text`. Tables, confusion matrices and the chart are in `results/full_text`.
