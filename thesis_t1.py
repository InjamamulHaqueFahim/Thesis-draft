


# ==========================================
# IMPORT LIBRARIES
# ==========================================

import os
import re
import html
import string
import warnings
import random
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Visualization
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from wordcloud import WordCloud

# NLP
import nltk
import spacy
import emoji
import contractions

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

nlp = spacy.load("en_core_web_sm")

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# XGBoost
from xgboost import XGBClassifier

# Transformers
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from datasets import Dataset

# Explainability
import shap
from lime.lime_text import LimeTextExplainer

print("All libraries imported successfully.")

# ==============================
# DATASET PATH (local)
# ONLY ADHD-comment.csv is used (Combined Data.csv is NOT used).
# ==============================

ADHD_PATH = r"C:\Users\ahmed\OneDrive\Desktop\Dataset 1 (Score)\ADHD-comment.csv"
LABELED_ADHD_ONLY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "final_labeled_adhd_dataset.csv")

if os.path.exists(LABELED_ADHD_ONLY_PATH):
    print("Loading ADHD-comment.csv-only labeled dataset:", LABELED_ADHD_ONLY_PATH)
    raw_df = pd.read_csv(LABELED_ADHD_ONLY_PATH)
    df = pd.DataFrame({
        "comment": raw_df["text_raw"].astype(str).str.strip(),
        "label": raw_df["label"].map(lambda v: "ADHD" if int(v) == 1 else "Control"),
        "status": raw_df["label"].map(lambda v: "ADHD" if int(v) == 1 else "Control"),
    })
else:
    print("Loading ADHD comments ONLY from:", ADHD_PATH)
    adhd_pattern = re.compile(
        r"\b(adhd|adderall|ritalin|concerta|vyvanse|strattera|diagnosed|diagnosis|psychiatrist|hyperactiv|executive dysfunction|time blindness)\b",
        re.IGNORECASE,
    )
    adhd_chunks = []
    for chunk in pd.read_csv(ADHD_PATH, usecols=["body"], chunksize=50000):
        chunk = chunk.rename(columns={"body": "comment"})
        chunk = chunk.dropna(subset=["comment"])
        chunk["comment"] = chunk["comment"].astype(str).str.strip()
        chunk = chunk[~chunk["comment"].isin(["[deleted]", "[removed]", ""]) & (chunk["comment"].str.len() >= 40)]
        adhd_chunks.append(chunk)
        if sum(len(c) for c in adhd_chunks) >= 24000:
            break
    full = pd.concat(adhd_chunks, ignore_index=True).drop_duplicates(subset=["comment"])
    is_adhd = full["comment"].str.contains(adhd_pattern, regex=True)
    adhd_df = full[is_adhd].sample(n=min(2000, int(is_adhd.sum())), random_state=42).copy()
    control_df = full[~is_adhd].sample(n=min(2000, int((~is_adhd).sum())), random_state=42).copy()
    adhd_df["label"] = adhd_df["status"] = "ADHD"
    control_df["label"] = control_df["status"] = "Control"
    df = pd.concat([adhd_df, control_df], ignore_index=True)

df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

print(df.shape)
print(df.head())
print(df.columns)

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
print(df.info())

print()
print("=" * 60)
print("FIRST FIVE ROWS")
print("=" * 60)
print(df.head())

print()
print("=" * 60)
print("LAST FIVE ROWS")
print("=" * 60)
print(df.tail())

print()
print("=" * 60)
print("STATISTICS")
print("=" * 60)
print(df.describe(include="all"))

print("=" * 60)
print("MISSING VALUES")
print("=" * 60)
missing = df.isnull().sum()
print(missing)

plt.figure(figsize=(8, 4))
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values")
plt.tight_layout()
plt.savefig("missing_values.png")
plt.close()

print("Before :", df.shape)
df = df.dropna()
print("After :", df.shape)

print("Duplicates :", df.duplicated().sum())
df = df.drop_duplicates()
print("After Removing :", df.shape)

if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

print(df.columns)
print()
print(df["status"].value_counts())

# ============================================
# BASIC DATASET INFORMATION
# ============================================

print("=" * 60)
print("Dataset Shape")
print("=" * 60)
print(df.shape)

print("\nColumns")
print(df.columns.tolist())

print("\nData Types")
print(df.dtypes)

print("\nUnique Labels")
print(df["status"].unique())

print("\nNumber of Classes")
print(df["status"].nunique())

# ============================================
# CLASS DISTRIBUTION
# ============================================

plt.figure(figsize=(12, 6))
ax = sns.countplot(
    data=df,
    x="status",
    order=df["status"].value_counts().index
)
plt.xticks(rotation=45)
plt.title("Class Distribution")
for container in ax.containers:
    ax.bar_label(container)
plt.tight_layout()
plt.savefig("class_distribution.png")
plt.close()

print(df.columns)

TEXT_COLUMN = "comment"
LABEL_COLUMN = "label"

df = df.rename(columns={
    TEXT_COLUMN: "text",
    LABEL_COLUMN: "label"
})

print(df.head())

# ============================================
# REMOVE EMPTY TEXT
# ============================================

df["text"] = df["text"].astype(str)

df["text"] = df["text"].str.strip()

df = df[df["text"]!=""]

print(df.shape)

# ============================================
# EXPAND CONTRACTIONS
# ============================================

def expand_contractions(text):

    return contractions.fix(text)

df["text"] = df["text"].apply(expand_contractions)

df.head()

# ============================================
# TEXT CLEANING FUNCTION
# ============================================

url_pattern = r"http\S+|www\S+"

mention_pattern = r"@\w+"

html_pattern = r"<.*?>"

number_pattern = r"\d+"

punctuation = string.punctuation


def clean_text(text):

    text = html.unescape(text)

    text = re.sub(html_pattern," ",text)

    text = re.sub(url_pattern," ",text)

    text = re.sub(mention_pattern," ",text)

    text = emoji.replace_emoji(text," ")

    text = text.lower()

    text = re.sub(number_pattern," ",text)

    text = text.translate(
        str.maketrans(
            "",
            "",
            punctuation
        )
    )

    text = re.sub(r"\s+"," ",text)

    return text.strip()

# ============================================
# APPLY CLEANING
# ============================================

df["clean_text"] = df["text"].apply(clean_text)

df[["text","clean_text"]].head()

# ============================================
# REMOVE ADHD LEAKAGE WORDS
# ============================================

leakage_words = [

    "adhd",
    "attention deficit",
    "hyperactivity",
    "diagnosed",
    "diagnosis",
    "doctor",
    "psychiatrist",
    "psychologist",
    "mental illness",
    "mental disorder"

]

def remove_leakage(text):

    for word in leakage_words:

        text = text.replace(word," ")

    text = re.sub(r"\s+"," ",text)

    return text.strip()

df["clean_text"] = df["clean_text"].apply(remove_leakage)

# ============================================
# TOKENIZATION
# ============================================

df["tokens"] = df["clean_text"].apply(word_tokenize)

df.head()

# ============================================
# REMOVE STOPWORDS
# ============================================

stop_words = set(stopwords.words("english"))

df["tokens"] = df["tokens"].apply(

    lambda x:[

        word

        for word in x

        if word not in stop_words

    ]

)

df.head()

# ============================================
# LEMMATIZATION
# ============================================

def lemmatize(tokens):

    sentence=" ".join(tokens)

    doc=nlp(sentence)

    return [

        token.lemma_

        for token in doc

    ]

df["tokens"] = df["tokens"].apply(lemmatize)

# ============================================
# FINAL CLEAN TEXT
# ============================================

df["processed_text"] = df["tokens"].apply(

    lambda x:" ".join(x)

)

df.head()

# ============================================
# REMOVE SHORT TEXT
# ============================================

df = df[df["processed_text"].str.len()>10]

print(df.shape)

# ============================================
# TEXT LENGTH
# ============================================

df["text_length"] = df["processed_text"].apply(len)

plt.figure(figsize=(12,6))

sns.histplot(
    df["text_length"],
    bins=50
)

plt.title("Text Length Distribution")

plt.show()

# ============================================
# WORD COUNT
# ============================================

df["word_count"] = df["processed_text"].apply(

    lambda x:len(x.split())

)

df.head()

# ============================================
# WORD CLOUD
# ============================================

text = " ".join(df["processed_text"])

wordcloud = WordCloud(

    width=1200,

    height=600,

    background_color="white"

).generate(text)

plt.figure(figsize=(15,8))

plt.imshow(wordcloud)

plt.axis("off")

plt.show()

# ==========================================
# BINARY LABEL ENCODING
# ==========================================

print(df["label"].value_counts())

# Convert labels if they are strings
df["label"] = df["label"].replace({
    "Control": 0,
    "control": 0,
    "ADHD": 1,
    "adhd": 1
})

# If labels are already 0 and 1, this changes nothing.

df["label"] = df["label"].astype(int)

print(df["label"].value_counts())

# ============================================
# SAVE PROCESSED DATASET
# ============================================

from optimization.preprocess import clean_natural_text

df["natural_text"] = df["text"].map(clean_natural_text)
df["natural_text"] = np.where(df["natural_text"].str.len() > 0, df["natural_text"], df["processed_text"])
df["encoded_label"] = df["label"]
processed_df = df[["processed_text","natural_text","encoded_label","label"]]

processed_df.to_csv(

    "processed_dataset.csv",

    index=False

)

print("Processed dataset saved successfully.")

# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
# ============================================================

X = df["natural_text"]

y = df["label"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("="*50)
print("Training Set :",len(X_train))
print("Validation Set :",len(X_val))
print("Testing Set :",len(X_test))
print("="*50)

# ============================================================
# TF-IDF FEATURE EXTRACTION
# ============================================================

tfidf = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1,2),
    min_df=3,
    max_df=0.90,
    sublinear_tf=True,
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_val_tfidf = tfidf.transform(X_val)

X_test_tfidf = tfidf.transform(X_test)

print("Training Shape :",X_train_tfidf.shape)
print("Validation Shape :",X_val_tfidf.shape)
print("Testing Shape :",X_test_tfidf.shape)

# ============================================================
# COUNT VECTORIZER
# ============================================================

count_vectorizer = CountVectorizer(
    max_features=10000,
    ngram_range=(1,2)
)

X_train_count = count_vectorizer.fit_transform(X_train)

X_val_count = count_vectorizer.transform(X_val)

X_test_count = count_vectorizer.transform(X_test)

print(X_train_count.shape)

# ============================================================
# MODEL EVALUATION FUNCTION
# ============================================================

from sklearn.metrics import *

def evaluate_model(name, model, X_test, y_test):

    prediction = model.predict(X_test)

    probability = model.predict_proba(X_test)[:,1]

    print("="*60)
    print(name)
    print("="*60)

    print("Accuracy :", accuracy_score(y_test,prediction))
    print("Precision:", precision_score(y_test,prediction))
    print("Recall   :", recall_score(y_test,prediction))
    print("F1 Score :", f1_score(y_test,prediction))
    print("ROC AUC  :", roc_auc_score(y_test,probability))

    print("\nClassification Report\n")

    print(classification_report(y_test,prediction))

    plt.figure(figsize=(6,5))

    sns.heatmap(
        confusion_matrix(y_test,prediction),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Control","ADHD"],
        yticklabels=["Control","ADHD"]
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# ============================================================
# LOGISTIC REGRESSION
# ============================================================

logistic = LogisticRegression(
    max_iter=2000,
    random_state=42
)

logistic.fit(
    X_train_tfidf,
    y_train
)

logistic_predictions = logistic.predict(
    X_test_tfidf
)

evaluate_model(
    "Logistic Regression",
    logistic,
    X_test_tfidf,
    y_test
)

# ============================================================
# RANDOM FOREST
# ============================================================

random_forest = RandomForestClassifier(

    n_estimators=300,

    random_state=42,

    n_jobs=-1

)

random_forest.fit(

    X_train_tfidf,

    y_train

)

rf_predictions = random_forest.predict(

    X_test_tfidf

)

evaluate_model(
    "Random Forest",
    random_forest,
    X_test_tfidf,
    y_test
)

# ============================================================
# XGBOOST
# ============================================================

xgb = XGBClassifier(
    objective="binary:logistic",
    learning_rate=0.05,
    max_depth=6,
    n_estimators=300,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)

xgb.fit(X_train_tfidf, y_train)

xgb_predictions = xgb.predict(X_test_tfidf)

evaluate_model(
    "XGBoost",
    xgb,
    X_test_tfidf,
    y_test
)

# ============================================================
# MODEL COMPARISON
# ============================================================

models = {

    "Logistic Regression":logistic,

    "Random Forest":random_forest,

    "XGBoost":xgb

}

results=[]

for name,model in models.items():

    predictions=model.predict(X_test_tfidf)

    results.append({

        "Model":name,

        "Accuracy":accuracy_score(y_test,predictions),

        "Precision":precision_score(
            y_test,
            predictions,
            average="weighted"
        ),

        "Recall":recall_score(
            y_test,
            predictions,
            average="weighted"
        ),

        "F1 Score":f1_score(
            y_test,
            predictions,
            average="weighted"
        )

    })

results=pd.DataFrame(results)

print(results)

# ============================================================
# MODEL COMPARISON GRAPH
# ============================================================

results.set_index("Model").plot(

    kind="bar",

    figsize=(12,6)

)

plt.title("Model Performance Comparison")

plt.xticks(rotation=0)

plt.grid(True)

plt.show()

# ============================================================
# SAVE BEST MODEL
# ============================================================

import joblib

joblib.dump(logistic,"best_model.pkl")

joblib.dump(tfidf,"tfidf_vectorizer.pkl")

print("Model Saved Successfully.")

# ============================================================
# CHECK GPU
# ============================================================

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("="*60)
print("DEVICE :",device)

if torch.cuda.is_available():

    print("GPU :",torch.cuda.get_device_name(0))

    print("CUDA Version :",torch.version.cuda)

    print("GPU Count :",torch.cuda.device_count())

else:

    print("Running on CPU")

# ============================================================
# IMPORT TRANSFORMER LIBRARIES
# ============================================================

from datasets import Dataset

from transformers import (

    AutoTokenizer,

    AutoModelForSequenceClassification,

    DataCollatorWithPadding,

    Trainer,

    TrainingArguments,

    EarlyStoppingCallback

)

import evaluate

import numpy as np

# ============================================================
# CREATE DATAFRAMES
# ============================================================

train_df = pd.DataFrame({

    "text":X_train.values,

    "label":y_train.values

})

validation_df = pd.DataFrame({

    "text":X_val.values,

    "label":y_val.values

})

test_df = pd.DataFrame({

    "text":X_test.values,

    "label":y_test.values

})

print(train_df.head())

# ============================================================
# CONVERT TO DATASET
# ============================================================

train_dataset = Dataset.from_pandas(train_df)

validation_dataset = Dataset.from_pandas(validation_df)

test_dataset = Dataset.from_pandas(test_df)

print(train_dataset)

# ============================================================
# LOAD TOKENIZER
# ============================================================

MODEL_NAME = "bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Tokenizer Loaded Successfully")

# ============================================================
# TOKENIZATION
# ============================================================

MAX_LENGTH = 256

def tokenize(batch):

    return tokenizer(

        batch["text"],

        truncation=True,

        padding="max_length",

        max_length=MAX_LENGTH

    )

# ============================================================
# APPLY TOKENIZER
# ============================================================

train_dataset = train_dataset.map(

    tokenize,

    batched=True

)

validation_dataset = validation_dataset.map(

    tokenize,

    batched=True

)

test_dataset = test_dataset.map(

    tokenize,

    batched=True
)

# ============================================================
# FORMAT DATASET
# ============================================================

columns=[

    "input_ids",

    "attention_mask",

    "label"

]

train_dataset.set_format(

    type="torch",

    columns=columns

)

validation_dataset.set_format(

    type="torch",

    columns=columns

)

test_dataset.set_format(

    type="torch",

    columns=columns
)

# ============================================================
# DATA COLLATOR
# ============================================================

data_collator = DataCollatorWithPadding(

    tokenizer=tokenizer
)

# ============================================================
# LOAD MODEL
# ============================================================

model = AutoModelForSequenceClassification.from_pretrained(

    MODEL_NAME,

    num_labels=2

)

model.to(device)

print(model.config)

# ============================================================
# METRICS
# ============================================================

accuracy = evaluate.load("accuracy")

precision = evaluate.load("precision")

recall = evaluate.load("recall")

f1 = evaluate.load("f1")

# ============================================================
# COMPUTE METRICS
# ============================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(

        logits,

        axis=1

    )

    return {

        "accuracy":accuracy.compute(

            predictions=predictions,

            references=labels

        )["accuracy"],

        "precision":precision.compute(

            predictions=predictions,

            references=labels,

            average="binary"

        )["precision"],

        "recall":recall.compute(

            predictions=predictions,

            references=labels,

            average="binary"

        )["recall"],

        "f1":f1.compute(

            predictions=predictions,

            references=labels,

            average="binary"

        )["f1"]

    }

# ============================================================
# TRAINING ARGUMENTS
# ============================================================

training_args = TrainingArguments(

    output_dir="./bert_output",

    eval_strategy="epoch",

    save_strategy="epoch",

    logging_strategy="steps",

    logging_steps=100,

    learning_rate=2e-5,

    per_device_train_batch_size=16,

    per_device_eval_batch_size=16,

    num_train_epochs=3,

    weight_decay=0.01,

    load_best_model_at_end=True,

    metric_for_best_model="f1",

    greater_is_better=True,

    save_total_limit=2,

    fp16=torch.cuda.is_available(),

    report_to="none"

)

# ============================================================
# TRAINER
# ============================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=validation_dataset,

    processing_class=tokenizer,

    data_collator=data_collator,

    compute_metrics=compute_metrics,

    callbacks=[

        EarlyStoppingCallback(

            early_stopping_patience=2

        )

    ]

)

# ============================================================
# TRAIN MODEL
# ============================================================

trainer.train()

# ============================================================
# EVALUATE BERT
# ============================================================

test_results = trainer.evaluate(test_dataset)

print("="*60)

print("BERT TEST RESULTS")

print("="*60)

for key, value in test_results.items():

    print(f"{key}: {value:.4f}")

# ============================================================
# TEST PREDICTIONS
# ============================================================

bert_val_pred = trainer.predict(validation_dataset)
bert_val_prob = torch.softmax(torch.tensor(bert_val_pred.predictions), dim=1)[:, 1].numpy()

predictions = trainer.predict(test_dataset)

pred_logits = predictions.predictions

pred_labels = np.argmax(pred_logits, axis=1)

true_labels = np.array(y_test)

print("Prediction Shape :", pred_labels.shape)

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

from sklearn.metrics import classification_report

print(

    classification_report(

        true_labels,

        pred_labels,

        target_names=["Control","ADHD"]

    )

)

# ============================================================
# CONFUSION MATRIX
# ============================================================

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(

    true_labels,

    pred_labels

)

plt.figure(figsize=(6,5))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues",

    xticklabels=["Control","ADHD"],

    yticklabels=["Control","ADHD"]

)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("BERT Confusion Matrix")

plt.show()

# ============================================================
# PERFORMANCE METRICS
# ============================================================

from sklearn.metrics import (

    accuracy_score,

    precision_score,

    recall_score,

    f1_score

)

print("Accuracy :", accuracy_score(true_labels,pred_labels))

print("Precision :", precision_score(true_labels,pred_labels))

print("Recall :", recall_score(true_labels,pred_labels))

print("F1 Score :", f1_score(true_labels,pred_labels))

# ============================================================
# ROC CURVE
# ============================================================

from sklearn.metrics import (

    roc_curve,

    roc_auc_score

)

probabilities = torch.softmax(

    torch.tensor(pred_logits),

    dim=1

).numpy()

positive_probability = probabilities[:,1]

roc_auc = roc_auc_score(

    true_labels,

    positive_probability

)

fpr,tpr,_ = roc_curve(

    true_labels,

    positive_probability

)

plt.figure(figsize=(7,6))

plt.plot(

    fpr,

    tpr,

    label=f"AUC = {roc_auc:.3f}"

)

plt.plot([0,1],[0,1],"--")

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.grid()

plt.show()

print("ROC AUC :",roc_auc)

bert_prob = positive_probability.copy()

# ============================================================
# PRECISION RECALL CURVE
# ============================================================

from sklearn.metrics import (

    precision_recall_curve,

    average_precision_score

)

precision_curve, recall_curve, _ = precision_recall_curve(

    true_labels,

    positive_probability

)

average_precision = average_precision_score(

    true_labels,

    positive_probability

)

plt.figure(figsize=(7,6))

plt.plot(

    recall_curve,

    precision_curve,

    label=f"AP = {average_precision:.3f}"

)

plt.xlabel("Recall")

plt.ylabel("Precision")

plt.title("Precision Recall Curve")

plt.legend()

plt.grid()

plt.show()

# ============================================================
# TRAINING HISTORY
# ============================================================

history = pd.DataFrame(

    trainer.state.log_history

)

print(history.head())

history.to_csv(

    "bert_training_history.csv",

    index=False
)

# ============================================================
# LOSS CURVE
# ============================================================

train_loss = history.dropna(subset=["loss"])

eval_loss = history.dropna(subset=["eval_loss"])

plt.figure(figsize=(10,5))

plt.plot(

    train_loss["step"],

    train_loss["loss"],

    label="Training Loss"

)

plt.plot(

    eval_loss["step"],

    eval_loss["eval_loss"],

    label="Validation Loss"

)

plt.xlabel("Steps")

plt.ylabel("Loss")

plt.title("Training vs Validation Loss")

plt.legend()

plt.grid()

plt.show()

# ============================================================
# SAVE MODEL
# ============================================================

trainer.save_model("BERT_Model")

tokenizer.save_pretrained("BERT_Model")

print("Model Saved Successfully")

# ============================================================
# LOAD SAVED MODEL
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(

    "BERT_Model"

)

model = AutoModelForSequenceClassification.from_pretrained(

    "BERT_Model"

)

model.to(device)

model.eval()

# ============================================================
# PREDICT NEW COMMENT
# ============================================================

def predict_comment(comment):

    encoded = tokenizer(

        comment,

        truncation=True,

        padding=True,

        max_length=256,

        return_tensors="pt"

    ).to(device)

    with torch.no_grad():

        output = model(**encoded)

    probability = torch.softmax(

        output.logits,

        dim=1

    )

    prediction = torch.argmax(

        probability,

        dim=1

    ).item()

    confidence = probability[0][prediction].item()

    label = "ADHD" if prediction == 1 else "Control"

    print("="*60)

    print("Prediction :",label)

    print("Confidence :",round(confidence*100,2),"%")

    print("="*60)

predict_comment(

"I always lose focus while studying and cannot finish tasks."

)

# ============================================================
# LOAD ROBERTA TOKENIZER
# ============================================================

from transformers import AutoTokenizer

ROBERTA_MODEL = "roberta-base"

roberta_tokenizer = AutoTokenizer.from_pretrained(
    ROBERTA_MODEL
)

print("RoBERTa Tokenizer Loaded Successfully")

# ============================================================
# TOKENIZE DATASET
# ============================================================

MAX_LENGTH = 256

def roberta_tokenize(batch):

    return roberta_tokenizer(

        batch["text"],

        truncation=True,

        padding="max_length",

        max_length=MAX_LENGTH

    )

train_roberta = Dataset.from_pandas(train_df)
val_roberta = Dataset.from_pandas(validation_df)
test_roberta = Dataset.from_pandas(test_df)

train_roberta = train_roberta.map(roberta_tokenize, batched=True)
val_roberta = val_roberta.map(roberta_tokenize, batched=True)
test_roberta = test_roberta.map(roberta_tokenize, batched=True)

# ============================================================
# FORMAT DATASET
# ============================================================

columns = [

    "input_ids",

    "attention_mask",

    "label"

]

train_roberta.set_format(
    type="torch",
    columns=columns
)

val_roberta.set_format(
    type="torch",
    columns=columns
)

test_roberta.set_format(
    type="torch",
    columns=columns
)

# ============================================================
# DATA COLLATOR
# ============================================================

from transformers import DataCollatorWithPadding

roberta_collator = DataCollatorWithPadding(

    tokenizer=roberta_tokenizer

)

# ============================================================
# LOAD ROBERTA MODEL
# ============================================================

from transformers import AutoModelForSequenceClassification

roberta_model = AutoModelForSequenceClassification.from_pretrained(

    ROBERTA_MODEL,

    num_labels=2

)

roberta_model.to(device)

print(roberta_model.config)

# ============================================================
# TRAINING ARGUMENTS
# ============================================================

roberta_args = TrainingArguments(

    output_dir="./RoBERTa_Output",

    eval_strategy="epoch",

    save_strategy="epoch",

    learning_rate=2e-5,

    weight_decay=0.01,

    per_device_train_batch_size=16,

    per_device_eval_batch_size=16,

    num_train_epochs=3,

    logging_steps=100,

    load_best_model_at_end=True,

    metric_for_best_model="f1",

    greater_is_better=True,

    fp16=torch.cuda.is_available(),

    report_to="none"

)

# ============================================================
# ROBERTA TRAINER
# ============================================================

roberta_trainer = Trainer(

    model=roberta_model,

    args=roberta_args,

    train_dataset=train_roberta,

    eval_dataset=val_roberta,

    processing_class=roberta_tokenizer,

    data_collator=roberta_collator,

    compute_metrics=compute_metrics,

    callbacks=[

        EarlyStoppingCallback(

            early_stopping_patience=2

        )

    ]

)

# ============================================================
# TRAIN ROBERTA
# ============================================================

roberta_trainer.train()

# ============================================================
# TEST ROBERTA
# ============================================================

roberta_results = roberta_trainer.evaluate(

    test_roberta

)

print(roberta_results)

# ============================================================
# PREDICTIONS
# ============================================================

roberta_val_pred = roberta_trainer.predict(val_roberta)
roberta_val_prob = torch.softmax(torch.tensor(roberta_val_pred.predictions), dim=1)[:, 1].numpy()

roberta_prediction = roberta_trainer.predict(

    test_roberta

)

roberta_logits = roberta_prediction.predictions

roberta_labels = np.argmax(

    roberta_logits,

    axis=1

)

# ============================================================
# REPORT
# ============================================================

print(

classification_report(

    y_test,

    roberta_labels,

    target_names=[

        "Control",

        "ADHD"

    ]

)

)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_test,

    roberta_labels

)

plt.figure(figsize=(6,5))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Greens",

    xticklabels=["Control","ADHD"],

    yticklabels=["Control","ADHD"]

)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("RoBERTa Confusion Matrix")

plt.show()

from sklearn.metrics import roc_curve, roc_auc_score

probabilities = torch.softmax(

    torch.tensor(roberta_logits),

    dim=1

).numpy()

positive_probability = probabilities[:,1]

roberta_prob = positive_probability.copy()

auc = roc_auc_score(

    y_test,

    positive_probability

)

fpr,tpr,_ = roc_curve(

    y_test,

    positive_probability

)

plt.figure(figsize=(7,6))

plt.plot(

    fpr,

    tpr,

    label=f"AUC = {auc:.3f}"

)

plt.plot([0,1],[0,1],"--")

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("RoBERTa ROC Curve")

plt.legend()

plt.grid()

plt.show()

# ============================================================
# SAVE MODEL
# ============================================================

roberta_trainer.save_model(

    "RoBERTa_Model"

)

roberta_tokenizer.save_pretrained(

    "RoBERTa_Model"

)

print("RoBERTa Saved Successfully")

# ============================================================
# ROBERTA PREDICTION
# ============================================================

def predict_roberta(text):

    encoded = roberta_tokenizer(

        text,

        return_tensors="pt",

        truncation=True,

        padding=True,

        max_length=256

    ).to(device)

    with torch.no_grad():

        output = roberta_model(**encoded)

    probability = torch.softmax(

        output.logits,

        dim=1

    )

    prediction = torch.argmax(

        probability,

        dim=1

    ).item()

    confidence = probability[0][prediction].item()

    label = "ADHD" if prediction else "Control"

    print("="*60)

    print("Prediction :",label)

    print("Confidence :",round(confidence*100,2),"%")

# ============================================================
# PERFORMANCE COMPARISON
# ============================================================

from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, roc_auc_score

comparison = pd.DataFrame(columns=[
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC"
])

lr_prob = logistic.predict_proba(X_test_tfidf)[:,1]

comparison.loc[len(comparison)] = [

    "Logistic Regression",

    accuracy_score(y_test, logistic_predictions),

    precision_score(y_test, logistic_predictions),

    recall_score(y_test, logistic_predictions),

    f1_score(y_test, logistic_predictions),

    roc_auc_score(y_test, lr_prob)

]

rf_prob = random_forest.predict_proba(X_test_tfidf)[:,1]

comparison.loc[len(comparison)] = [

    "Random Forest",

    accuracy_score(y_test, rf_predictions),

    precision_score(y_test, rf_predictions),

    recall_score(y_test, rf_predictions),

    f1_score(y_test, rf_predictions),

    roc_auc_score(y_test, rf_prob)

]

xgb_prob = xgb.predict_proba(X_test_tfidf)[:,1]

comparison.loc[len(comparison)] = [

    "XGBoost",

    accuracy_score(y_test, xgb_predictions),

    precision_score(y_test, xgb_predictions),

    recall_score(y_test, xgb_predictions),

    f1_score(y_test, xgb_predictions),

    roc_auc_score(y_test, xgb_prob)

]

bert_prob = bert_prob

comparison.loc[len(comparison)] = [

    "BERT",

    accuracy_score(true_labels,pred_labels),

    precision_score(true_labels,pred_labels),

    recall_score(true_labels,pred_labels),

    f1_score(true_labels,pred_labels),

    roc_auc_score(true_labels,bert_prob)

]

roberta_prob = roberta_prob

comparison.loc[len(comparison)] = [

    "RoBERTa",

    accuracy_score(y_test,roberta_labels),

    precision_score(y_test,roberta_labels),

    recall_score(y_test,roberta_labels),

    f1_score(y_test,roberta_labels),

    roc_auc_score(y_test,roberta_prob)

]

comparison = comparison.round(4)

print(comparison)

comparison.to_csv(

    "Model_Comparison.csv",

    index=False

)

plt.figure(figsize=(10,5))

plt.bar(

    comparison["Model"],

    comparison["Accuracy"]

)

plt.title("Accuracy Comparison")

plt.ylim(0,1)

plt.grid(axis="y")

plt.show()

plt.figure(figsize=(10,5))

plt.bar(

    comparison["Model"],

    comparison["F1"]

)

plt.title("F1 Score Comparison")

plt.ylim(0,1)

plt.grid(axis="y")

plt.show()

plt.figure(figsize=(10,5))

plt.bar(

    comparison["Model"],

    comparison["ROC-AUC"]

)

plt.title("ROC-AUC Comparison")

plt.ylim(0,1)

plt.grid(axis="y")

plt.show()

# ============================================================
# IMPORT SHAP
# ============================================================

import shap

try:
    shap.initjs()
except Exception:
    pass

# ============================================================
# SHAP EXPLAINER
# ============================================================

explainer = shap.TreeExplainer(xgb)

# ============================================================
# SAMPLE DATA
# ============================================================

sample_size = min(200, X_test_tfidf.shape[0])

X_sample = X_test_tfidf[:sample_size]
if hasattr(X_sample, "toarray"):
    X_sample = X_sample.toarray()

# ============================================================
# CALCULATE SHAP VALUES
# ============================================================

shap_values = explainer.shap_values(X_sample)

print("SHAP Values Calculated")

# ============================================================
# GLOBAL FEATURE IMPORTANCE
# ============================================================

feature_names = tfidf.get_feature_names_out()

try:
    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        show=False
    )
    plt.tight_layout()
    plt.savefig("shap_summary.png")
    plt.close()
except Exception as e:
    print("SHAP summary plot skipped:", e)

# ============================================================
# SHAP BAR
# ============================================================

try:
    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        plot_type="bar",
        show=False
    )
    plt.tight_layout()
    plt.savefig("shap_bar.png")
    plt.close()
except Exception as e:
    print("SHAP bar plot skipped:", e)

# ============================================================
# LOCAL EXPLANATION
# ============================================================

sample_index = 0

try:
    shap.force_plot(
        explainer.expected_value,
        shap_values[sample_index],
        X_sample[sample_index],
        feature_names=feature_names,
        matplotlib=True,
        show=False
    )
    plt.tight_layout()
    plt.savefig("shap_force.png")
    plt.close()
except Exception as e:
    print("SHAP force plot skipped:", e)

from lime.lime_text import LimeTextExplainer

explainer = LimeTextExplainer(

    class_names=[

        "Control",

        "ADHD"

    ]

)

def predict_probability(texts):

    transformed = tfidf.transform(texts)

    return xgb.predict_proba(transformed)

sample_text = X_test.iloc[0]

explanation = explainer.explain_instance(

    sample_text,

    predict_probability,

    num_features=10

)

explanation.save_to_file(

    "lime_explanation.html"

)

print("LIME explanation saved to lime_explanation.html")

from transformers import AutoTokenizer
from transformers import AutoModel

attention_model = AutoModel.from_pretrained(

    "bert-base-uncased",

    output_attentions=True,

    attn_implementation="eager"

)

attention_model.to(device)

attention_model.eval()

sentence = "I cannot focus on my studies and constantly lose attention."

inputs = tokenizer(

    sentence,

    return_tensors="pt"

).to(device)

with torch.no_grad():

    outputs = attention_model(**inputs)

attentions = outputs.attentions

attention = attentions[-1]

attention = attention.mean(dim=1)

attention = attention.squeeze().cpu().numpy()

print(attention.shape)

tokens = tokenizer.convert_ids_to_tokens(

    inputs["input_ids"][0]

)

plt.figure(figsize=(12,10))

sns.heatmap(

    attention,

    xticklabels=tokens,

    yticklabels=tokens,

    cmap="Reds"

)

plt.title("BERT Attention Map")

plt.tight_layout()
plt.savefig("bert_attention_map.png")
plt.close()
print("Attention map saved to bert_attention_map.png")

def adhd_detector(comment):

    prediction = predict_comment(comment)

    print()

    print("="*60)

    print("AI ADHD SCREENING")

    print("="*60)

    print()

    print("This prediction is for research purposes only.")

    print("It is NOT a clinical diagnosis.")

    print()

    print("="*60)

adhd_detector(

"I always forget assignments, lose focus and cannot finish my work."

)

# ============================================================
# POST-TUNE ENSEMBLE + RESULTS SYNC + PDF GENERATION
# ============================================================
import json
import shutil
from pathlib import Path
from optimization.ensemble import build_post_tune_ensemble
from optimization.plots import plot_confusion

lr_val_prob = logistic.predict_proba(X_val_tfidf)[:, 1]
xgb_val_prob = xgb.predict_proba(X_val_tfidf)[:, 1]

ens = build_post_tune_ensemble(
    val_probs={
        "Logistic Regression": lr_val_prob,
        "XGBoost": xgb_val_prob,
        "BERT": bert_val_prob,
        "RoBERTa": roberta_val_prob,
    },
    val_labels=np.array(y_val),
    test_probs={
        "Logistic Regression": lr_prob,
        "XGBoost": xgb_prob,
        "BERT": bert_prob,
        "RoBERTa": roberta_prob,
    },
    test_labels=np.array(y_test),
)
ens_tm = ens["test_metrics"]
comparison.loc[len(comparison)] = [
    "Ensemble",
    ens_tm["accuracy"],
    ens_tm["precision"],
    ens_tm["recall"],
    ens_tm["f1"],
    ens_tm["roc_auc"],
]
comparison = comparison.round(4)

print("\nFinal Model Comparison (ADHD-comment.csv only):")
print(comparison)

comparison.to_csv("Model_Comparison.csv", index=False)

results_dir = Path("results")
models_info_dir = Path("models_info")
results_dir.mkdir(parents=True, exist_ok=True)
models_info_dir.mkdir(parents=True, exist_ok=True)

cmp_export = comparison.rename(columns={
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "F1": "f1",
    "ROC-AUC": "roc_auc",
})
cmp_export.to_csv(results_dir / "model_comparison.csv", index=False)

final_tbl = comparison.rename(columns={"F1": "F1-score"})
final_tbl.to_csv(results_dir / "final_metrics_comparison.csv", index=False)

ens_json = {
    "accuracy": float(ens_tm["accuracy"]),
    "precision": float(ens_tm["precision"]),
    "recall": float(ens_tm["recall"]),
    "f1": float(ens_tm["f1"]),
    "roc_auc": float(ens_tm["roc_auc"]),
    "members": ens["members"],
    "weights": ens["weights"],
    "strategy": ens["strategy"],
    "threshold": float(ens["threshold"]),
}
(results_dir / "ensemble_metrics.json").write_text(json.dumps(ens_json, indent=2), encoding="utf-8")
(models_info_dir / "ensemble_metrics.json").write_text(json.dumps(ens_json, indent=2), encoding="utf-8")
plot_confusion(ens_tm["confusion_matrix"], results_dir / "cm_ensemble.png", "Ensemble Confusion Matrix")

for fname in ("shap_summary.png", "shap_bar.png"):
    if Path(fname).exists():
        shutil.copy2(fname, results_dir / fname)

for m_name, m_file in [("XGBoost", "xgboost_metrics.json"), ("BERT", "bert_metrics.json"), ("RoBERTa", "roberta_metrics.json")]:
    row_m = cmp_export[cmp_export["Model"] == m_name].iloc[0]
    m_payload = {
        "metrics": {
            "accuracy": float(row_m["accuracy"]),
            "precision": float(row_m["precision"]),
            "recall": float(row_m["recall"]),
            "f1": float(row_m["f1"]),
            "roc_auc": float(row_m["roc_auc"]),
        }
    }
    if m_name == "XGBoost":
        m_payload = m_payload["metrics"]
    (results_dir / m_file).write_text(json.dumps(m_payload, indent=2), encoding="utf-8")
    (models_info_dir / m_file).write_text(json.dumps(m_payload, indent=2), encoding="utf-8")

import joblib

joblib.dump(xgb, "XGBoost_ADHD.pkl")
joblib.dump(tfidf, "TFIDF.pkl")

print("Generating PDF reports...")
import generate_pdf_report
import generate_today_summary_pdf

generate_pdf_report.main()
generate_today_summary_pdf.build()

print("Everything Saved Successfully (Results + Both PDFs)")

comparison.sort_values(
    by="F1",
    ascending=False
)