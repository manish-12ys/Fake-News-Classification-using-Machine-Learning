# Fake News Detector

Flask web app for the existing fake news classification project. It uses the saved model files and saved performance CSVs already present in this repository, then adds a responsive interface for article detection, confidence scoring, text statistics, explanations, and model reporting.

## Features

- Home, detection, about, and model statistics pages
- Large article/headline input with validation and text length limits
- REAL/FAKE result card with confidence progress bar
- Word, character, and sentence statistics
- Clickbait, suspicious wording, and emotional-language explanation signals
- Dark/light theme toggle
- Saved model performance table and chart-style bars
- Error pages for invalid routes and oversized submissions

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For direct loading of selected saved model artifacts in this environment, also install:

```bash
pip install -r requirements-ml.txt
```

## Run

```bash
flask --app app run --debug
```

Open `http://127.0.0.1:5000`.

## Project Assets Used

- Saved models: `models/`
- Saved vector data: `data/training/Training_Db_vector.pkl`
- Saved performance metrics: `notebooks/model_performance_cpu.csv`

## Project Layout

```text
.
├── app.py                     # Flask entry point
├── fake_news_detector/        # Application package
│   ├── routes.py              # Web routes
│   ├── services.py            # Model loading and prediction service
│   ├── settings.py            # Shared project paths
│   ├── utils.py               # Text validation and local analysis
│   ├── static/                # CSS and JavaScript
│   └── templates/             # Jinja pages
├── models/                    # Saved ML artifacts
├── data/training/             # Training and test datasets
├── notebooks/                 # Notebook, training code, metrics, and plots
├── analysis/resource_utilization/
├── docs/reports/              # Project PDFs
└── build_vocab_embeddings.py  # Optional embedding builder
```

## Note

The app is designed around the project assets that already exist.
