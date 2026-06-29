# NLP & Sentiment Analysis _ Twitter Sentiment

---

## Project Overview

An end-to-end Natural Language Processing pipeline that transforms raw, noisy Twitter text into mathematically structured feature vectors and trains a Linear SVM classifier to predict tweet sentiment (Positive / Negative). This is the optional mastery milestone of the internship — completing it adds **NLP & Unstructured Data Handling** to your verified skill set.

---

## Dataset

![Dataset Head](screenshots/dataset_head.png)

| Property | Detail |
|---|---|
| **Source** | HuggingFace — `RehanIshfaq/twitter_sentiment_analysis` |
| **File** | `Twitter Sentiment Analysis.csv` |
| **Load Method** | `pd.read_csv(dataset_url, encoding="latin-1", header=None, engine="python")` |
| **Shape** | 1,600,000 rows × 6 columns |
| **Columns Used** | `target` (label), `text` (raw tweet) |
| **Columns Dropped** | `ids`, `date`, `flag`, `user` |
| **Original Labels** | 0 = Negative, 4 = Positive |
| **Encoded Labels** | 0 = Negative, 1 = Positive |

---

## Tech Stack

| Category | Library |
|---|---|
| Data Manipulation | `pandas`, `numpy` |
| NLP | `nltk` — `stopwords`, `WordNetLemmatizer` |
| Text Cleaning | `re`, `string` |
| Vectorization | `sklearn.feature_extraction.text.TfidfVectorizer` |
| Model | `sklearn.svm.LinearSVC` |
| Evaluation | `sklearn.metrics` — `accuracy_score`, `classification_report`, `confusion_matrix` |
| Visualization | `matplotlib`, `seaborn` |

---

## Pipeline Architecture

```
HuggingFace URL (RehanIshfaq/twitter_sentiment_analysis)
    │
    ├── pd.read_csv(url, encoding=latin-1, header=None)
    ├── Assign column names [target, ids, date, flag, user, text]
    ├── Keep only [target, text]
    ├── Label Encoding: 4 → 1 (Positive), 0 stays 0 (Negative)
    ├── Text Preprocessing (clean_text function):
    │       ├── Lowercase
    │       ├── Remove URLs (http...)
    │       ├── Remove @mentions
    │       ├── Remove # symbols
    │       ├── Remove digits
    │       ├── Remove punctuation
    │       ├── Tokenize (split)
    │       ├── Remove stop words (NLTK English)
    │       └── Lemmatize (WordNetLemmatizer)
    │
    ├── TF-IDF Vectorization (max_features=5000)
    │       └── Output: (1,600,000 × 5,000) sparse matrix
    │
    ├── Train-Test Split (80/20, stratified)
    │       ├── Train: (1,280,000 × 5,000)
    │       └── Test: (320,000 × 5,000)
    │
    ├── LinearSVC Training
    └── Evaluation: Accuracy / Classification Report / Confusion Matrix
```

---

## Step-by-Step Workflow

| Step | Action |
|---|---|
| 1 | Import Libraries |
| 2 | Download NLTK resources (stopwords, wordnet, omw-1.4) |
| 3 | Load dataset from HuggingFace URL (1,600,000 rows × 6 columns, encoding=latin-1) |
| 4 | Dataset info + null check (0 missing values) |
| 5 | Feature selection — keep only `target` and `text` |
| 6 | Label encoding — map `4 → 1` for positive class |
| 7 | Class distribution visualization |
| 8 | Verify labels (0 and 1, 800,000 each) |
| 9 | Define `clean_text()` preprocessing function |
| 10 | Apply preprocessing → create `clean_text` column |
| 11 | TF-IDF vectorization (max_features=5000) |
| 12 | Stratified train-test split (80/20) |
| 13 | Train LinearSVC model |
| 14 | Generate predictions on test set |
| 15 | Evaluate — Accuracy + Classification Report |
| 16 | Plot Confusion Matrix |
| 17 | Custom prediction on new reviews |

---

## Class Distribution

![Label Distribution](screenshots/label_distribution.png)

> Perfectly balanced — 800,000 Negative (0) and 800,000 Positive (1) tweets.

---

## Text Preprocessing

![Clean Text Preview](screenshots/clean_text_preview.png)

The `clean_text()` function strips all noise that carries no semantic weight:

| Operation | Example |
|---|---|
| Lowercase | `"TERRIBLE"` → `"terrible"` |
| Remove URLs | `"http://twitpic.com/2y1zl"` → `""` |
| Remove @mentions | `"@switchfoot"` → `""` |
| Remove # | `"#trending"` → `"trending"` |
| Remove digits | `"100%"` → `"%"` |
| Remove punctuation | `"amazing!!!"` → `"amazing"` |
| Stop word removal | `"is", "the", "and"` → removed |
| Lemmatization | `"dived"` → `"dive"`, `"feels"` → `"feel"` |

---

## TF-IDF Vectorization

![TF-IDF Shape](screenshots/tfidf_shape.png)

`TfidfVectorizer(max_features=5000)` converts the cleaned corpus into a **(1,600,000 × 5,000) sparse matrix**. Each row is a tweet, each column is a term's TF-IDF weight from the top 5,000 vocabulary terms. The output is stored in SciPy CSR sparse format — only non-zero values are stored, saving gigabytes of RAM.

---

## Model Results

### Classification Report

![Classification Report](screenshots/classification_report.png)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| 0 (Negative) | 0.79 | 0.75 | 0.77 | 160,000 |
| 1 (Positive) | 0.76 | 0.80 | 0.78 | 160,000 |
| **Accuracy** | | | **0.77** | **320,000** |
| Macro Avg | 0.77 | 0.77 | 0.77 | 320,000 |

### Confusion Matrix

![Confusion Matrix](screenshots/confusion_matrix.png)

| | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | 119,502  | 40,498  |
| **Actual Positive** | 31,865  | 128,135  |

---

## Custom Prediction

![Custom Predictions](screenshots/custom_predictions.png)

| Review | Prediction |
|---|---|
| "This product is amazing and works perfectly" |  Positive |
| "Worst purchase ever, completely disappointed" |  Negative |

---

## Project Structure

```
DecodeLabs_Project_4/
├── DecodeLabs_Project_4.ipynb
├── Twitter Sentiment Analysis.csv
├── screenshots/dataset_head.png
├── screenshots/label_distribution.png
├── screenshots/clean_text_preview.png
├── screenshots/tfidf_shape.png
├── screenshots/classification_report.png
├── screenshots/confusion_matrix.png
├── screenshots/custom_predictions.png
└── Project_4_README.md
```

---

## Author

**Rehan Ishfaq   imchrehan@gmail.com**

