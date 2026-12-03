# NLP Preprocessing Pipeline & Text Classification

A reproducible natural language processing project that preprocesses movie reviews, converts text into TF-IDF features, and compares three supervised sentiment classifiers.

## Features
- Cleans review text (lowercasing, URL removal, punctuation/noise cleanup)
- Converts reviews into TF-IDF features
- Trains Logistic Regression, Multinomial Naive Bayes, and Linear SVM models
- Tunes hyperparameters with GridSearchCV and stratified cross-validation
- Reports accuracy, precision, recall, F1-score, and a classification report
- Displays a confusion matrix and model comparison chart

## Dataset
The original project refers to the Stanford Large Movie Review Dataset (IMDb). The dataset is **not included** in this repository. Download it from [Stanford AI](https://ai.stanford.edu/~amaas/data/sentiment/) or prepare a CSV named `movie_reviews.csv` with columns:
- `review`: movie review text
- `sentiment`: `pos` / `neg` or `positive` / `negative`

Place the CSV in the project root. Do not commit large or restricted datasets.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python nlp_text_classification.py --data movie_reviews.csv
```

Optional arguments:
```bash
python nlp_text_classification.py --data movie_reviews.csv --max-features 10000 --cv 5
```

The script uses an 80/20 stratified train/test split. Grid search can take several minutes depending on dataset size and hardware.

## Project structure
```
.
├── movie_reviews.csv          # Download/prepare separately (not included)
├── nlp_text_classification.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Notes
- TF-IDF is fitted only on training data through scikit-learn pipelines to avoid data leakage.
- Metrics are calculated on the held-out test set; no performance numbers are claimed in advance.
- This is an educational baseline. Results depend on the dataset and configuration.
