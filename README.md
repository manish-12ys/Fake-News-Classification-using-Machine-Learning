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

### Install uv

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Linux/macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

After installing, restart your terminal and check:

```bash
uv --version
```

Recommended `uv` workflow:

```bash
uv sync
```

To install the optional packages needed for direct model loading:

```bash
uv sync --extra ml
```

For the full notebook/training stack:

```bash
uv sync --extra training
```

Legacy `pip` workflow:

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

With `uv`:

```bash
uv run flask --app app run --debug
```

With an activated virtual environment:

```bash
flask --app app run --debug
```

Open `http://127.0.0.1:5000`.

## Helper Script

A bash helper script is available for setup, training, analysis, and running the app:

```bash
chmod +x scripts/project.sh
./scripts/project.sh setup-ml
./scripts/project.sh run
```

Common commands:

```bash
./scripts/project.sh setup        # Install Flask app dependencies
./scripts/project.sh setup-ml     # Install app + model loading dependencies
./scripts/project.sh setup-train  # Install full training dependencies
./scripts/project.sh train        # Run notebook-export model training script
./scripts/project.sh embeddings   # Rebuild models/vocab_embeddings.pkl
./scripts/project.sh analyze      # Run resource utilization analysis
./scripts/project.sh all          # Train, analyze, then run the web app
```

Training commands can take a long time because they may download large Word2Vec and spaCy assets.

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
├── pyproject.toml             # uv-compatible project metadata
├── uv.lock                    # Locked dependency versions
└── build_vocab_embeddings.py  # Optional embedding builder
```

## Note

The app is designed around the project assets that already exist.
