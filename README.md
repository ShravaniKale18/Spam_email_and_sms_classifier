# SpamShield AI — Spam Email & SMS Classifier

SpamShield AI is a machine-learning and NLP project that classifies email or SMS-style text as **spam** or **ham** (legitimate). It includes an interactive Streamlit dashboard, single-message analysis, batch CSV classification, and a Jupyter notebook containing the model-development workflow.

## Features

- Real-time classification of pasted email or SMS text
- Multinomial Naive Bayes, Logistic Regression, and Random Forest selection
- TF-IDF feature extraction with unigrams and bigrams
- Lowercasing, character cleaning, stop-word removal, and Porter stemming
- Spam confidence gauge and detected spam-trigger keywords
- Batch CSV upload and built-in 40-message test dataset
- Spam/ham counts, risk levels, charts, ground-truth metrics, and CSV export
- Downloadable LaTeX Beamer presentation for the seminar project

## Project Structure

```text
app.py                                      Streamlit web application
batch_test_messages.csv                     Built-in CSV for batch testing
requirements.txt                            Python dependencies
spam_model.pkl                              Serialized Naive Bayes model
TF-IDF_vectorizer.pkl                       Text vectorizer artifact
Spam_Email_&_SMS_Classifier.ipynb           Training and experimentation notebook
Spam_Classifier_Seminar_PPT.tex             LaTeX Beamer seminar presentation
```

> Note: the repository's vectorizer filename is `tfidf_vectorizer.pkl` with a lowercase `tfidf`.

## How It Works

1. Text is converted to lowercase.
2. Characters outside the letters `a-z` and whitespace are removed.
3. English stop words are removed and remaining words are stemmed with `PorterStemmer`.
4. Cleaned text is transformed with a TF-IDF vectorizer configured for 3,000 features and 1–2 word n-grams.
5. A selected classifier predicts `spam` or `ham` and a probability where supported.

The saved `spam_model.pkl` and `tfidf_vectorizer.pkl` artifacts provide a pre-trained Naive Bayes baseline. The app also trains Logistic Regression and Random Forest models locally from its cached example dataset.

## Installation

### Prerequisites

- Python 3.10 or newer
- `pip`

### 1. Clone the repository

```bash
git clone https://github.com/ShravaniKale18/Spam_email_and_sms_classifier.git
cd Spam_email_and_sms_classifier
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The application downloads NLTK English stop words automatically on first run.

## Run the Streamlit App

```bash
streamlit run app.py
```

Open the local URL printed in the terminal, normally `http://localhost:8501`.

## Using the Application

### Single-message classification

1. Open the **Single Message Classifier** tab.
2. Paste or type a message, or choose a quick-test preset.
3. Select a classifier in the sidebar.
4. Click **Analyze Message**.

The result shows the predicted class, spam confidence, and detected trigger words.

### Batch classification

1. Open **Batch Processing (CSV)**.
2. Upload a CSV containing a `text`, `message`, `body`, `sms`, `content`, `email`, or `input` column.
3. Optionally load the built-in sample batch.
4. Filter the results or download the annotated CSV.

If the CSV includes `expected_label`, `label`, `category`, `target`, or `ground_truth`, the app also computes batch accuracy, precision, recall, and F1-score.

Example:

```csv
text,expected_label
"URGENT! Claim your free prize now!",spam
"Are we still meeting for lunch today?",ham
```

## Jupyter Notebook

Open `Spam_Email_&_SMS_Classifier.ipynb` in Jupyter or Google Colab. The notebook:

- Loads the 5,572-message UCI SMS Spam Collection format
- Explores spam and ham distributions
- Preprocesses text
- Creates stratified train/test splits
- Compares Multinomial Naive Bayes and Logistic Regression
- Saves the TF-IDF vectorizer and trained Naive Bayes model

The notebook expects a source CSV named `spam.csv` in the Colab or notebook working directory. That source dataset is not included in the repository and must be provided separately.

## Model Evaluation

The notebook reports held-out test results using a stratified 80/20 split of 1,115 test messages:

| Classifier | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 97.1% | 99.2% | 79.9% | 88.5% |
| Logistic Regression | 96.7% | 98.3% | 78.5% | 87.3% |
| Linear Support Vector Machine | 98.0% | 98.5% | 89.9% | 94.0% |

The Streamlit app selects between Naive Bayes, Logistic Regression, and Random Forest. Model scores shown in the app should be interpreted as test/benchmark metrics rather than real-time validation on arbitrary user messages.

## Dependencies

- Streamlit — interactive interface
- pandas and NumPy — data processing
- scikit-learn — vectorization and machine-learning models
- NLTK — stop words and stemming
- Plotly — gauges, charts, and visualizations

## Seminar Presentation

Compile the Beamer presentation with `pdflatex`:

```bash
pdflatex Spam_Classifier_Seminar_PPT.tex
pdflatex Spam_Classifier_Seminar_PPT.tex
```

The title, author, institution, and roll-number placeholders in the LaTeX source should be replaced before final presentation use.

## Limitations

- Primarily intended for English text
- Does not inspect image, attachment, or multimedia spam
- The app's synthetic fallback examples do not replace a larger real-world training dataset
- Predictions can change as the underlying text and model artifacts are updated
- Metrics should be validated on an independent dataset before production use

## License

No license file is currently included. All rights remain with the repository owner unless a license is added.
