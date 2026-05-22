# Fake News Detector: Tools, Packages, and Implementation

This document explains how the project was implemented from an already-trained fake news classification project, what tools were used, and what each package or folder is responsible for.

## Project Overview

The original project already contained trained machine learning models, datasets, performance reports, notebook code, and analysis outputs. The implementation work converted those existing assets into a clean Flask web application that can:

- Accept a news headline or article from the user.
- Validate the text input.
- Analyze the text for suspicious, emotional, clickbait, and satire-style language.
- Load the best available saved model from the `models/` folder.
- Predict whether the text is likely `REAL` or `FAKE`.
- Show confidence, explanation notes, text statistics, and model performance data.

The project does not retrain models every time the app runs. It uses the already-trained model files saved in the repository.

## Main Tools Used

| Tool | Purpose |
| --- | --- |
| Python | Main programming language for the web app, ML loading, scripts, and analysis. |
| uv | Python project and dependency manager used for reproducible installs. |
| Flask | Web framework used to build the browser-based fake news detector. |
| HTML | Used for page templates such as home, detect, about, stats, and error pages. |
| CSS | Used for styling, layout, responsive design, cards, buttons, and theme appearance. |
| JavaScript | Used for small frontend interactions such as theme toggle and character counting. |
| Jinja | Flask template engine used to inject backend data into HTML pages. |
| Pickle | Used to load saved `.pkl` machine learning model files. |
| Git | Version control for tracking code changes. |
| Git LFS | Used for large datasets and model files that are too large for normal GitHub storage. |
| Jupyter Notebook | Used in the original ML training and experimentation workflow. |

## Package Usage

### Web App Packages

These are the packages required to run the current Flask application.

| Package | Used In | Purpose |
| --- | --- | --- |
| Flask | `requirements.txt` | Runs the web server, routes, templates, request handling, and error pages. |

### Optional Model Loading Packages

These packages are needed when loading selected saved model artifacts directly.

| Package | Used In | Purpose |
| --- | --- | --- |
| numpy | `requirements-ml.txt` | Handles numerical arrays and vector-like data used by ML models. |
| scikit-learn | `requirements-ml.txt` | Loads and runs many saved `.pkl` classifier models. |
| xgboost | `requirements-ml.txt` | Loads and runs the saved `XGBClassifier_model.pkl` model. |

### Training and Notebook Packages

These packages appear in the original notebook/exported training code and were used for experimentation, vectorization, training, evaluation, or plotting.

| Package | Purpose |
| --- | --- |
| pandas | Loads CSV datasets and stores tabular model performance results. |
| numpy | Handles numerical arrays and vector data. |
| scikit-learn | Trains and evaluates many ML classifiers such as Logistic Regression, Random Forest, SVC, KNN, Ridge, SGD, MLP, and others. |
| xgboost | Trains/evaluates XGBoost classifier. |
| lightgbm | Trains/evaluates LightGBM classifier. |
| catboost | Trains/evaluates CatBoost classifier. |
| tensorflow / keras | Builds and loads neural network models such as `keras_model.h5`. |
| gensim | Downloads/uses Word2Vec embeddings. |
| spaCy | Tokenizes and lemmatizes text for preprocessing and embedding generation. |
| matplotlib | Creates model performance charts. |
| seaborn | Creates statistical plots, heatmaps, and comparison visuals. |
| joblib | Saves or loads ML models efficiently. |
| psutil | Measures CPU and memory usage during resource analysis. |

## Folder Structure

```text
.
├── app.py
├── fake_news_detector/
│   ├── __init__.py
│   ├── routes.py
│   ├── services.py
│   ├── settings.py
│   ├── utils.py
│   ├── static/
│   │   ├── css/
│   │   └── js/
│   └── templates/
├── models/
├── data/
│   └── training/
├── notebooks/
├── analysis/
│   └── resource_utilization/
├── docs/
│   └── reports/
├── build_vocab_embeddings.py
├── requirements.txt
└── requirements-ml.txt
```

## Important Files

| File | Purpose |
| --- | --- |
| `app.py` | Main Flask entry point. Creates the app and starts the server when run directly. |
| `fake_news_detector/__init__.py` | Defines `create_app()` and registers routes and error handlers. |
| `fake_news_detector/routes.py` | Contains web routes for home, detect, about, and stats pages. |
| `fake_news_detector/services.py` | Loads saved models, reads performance CSV data, predicts labels, and builds explanations. |
| `fake_news_detector/utils.py` | Validates input text and performs local text analysis. |
| `fake_news_detector/settings.py` | Stores shared paths for models, metrics, and training data. |
| `fake_news_detector/templates/` | Contains HTML/Jinja templates for the app pages. |
| `fake_news_detector/static/css/styles.css` | Contains styling for the web interface. |
| `fake_news_detector/static/js/app.js` | Contains frontend behavior such as theme and character count logic. |
| `build_vocab_embeddings.py` | Builds a smaller `vocab_embeddings.pkl` file from Word2Vec using project vocabulary. |
| `scripts/project.sh` | Bash helper for installing dependencies, running training scripts, rebuilding embeddings, running analysis, and starting the Flask app. |
| `pyproject.toml` | Defines project metadata, Python version range, runtime dependencies, and optional dependency extras for uv. |
| `uv.lock` | Stores locked dependency versions for reproducible uv installs. |
| `models/` | Contains trained ML models and embedding artifacts. |
| `data/training/` | Contains training/test datasets and vectorized data. |
| `notebooks/` | Contains original notebook code, metrics CSVs, and generated plots. |
| `analysis/resource_utilization/` | Contains resource usage analysis scripts and test vector data. |
| `docs/reports/` | Contains project PDF reports. |

## How The Existing Trained Project Was Converted Into A Web App

### 1. Existing Assets Were Identified

The project already had:

- Training datasets in CSV format.
- Vectorized training data in `.pkl` format.
- Multiple trained ML models in `.pkl` and `.h5` formats.
- Model performance CSV files.
- Jupyter notebook code used for training and evaluation.
- Generated performance plots and PDF reports.

Instead of retraining models, the app was built around these existing saved assets.

### 2. Project Structure Was Cleaned

The repository was reorganized into clearer folders:

| Old Type | New Folder |
| --- | --- |
| Saved models | `models/` |
| Training data | `data/training/` |
| Notebooks and plots | `notebooks/` |
| Resource usage scripts | `analysis/resource_utilization/` |
| Reports | `docs/reports/` |
| Flask app code | `fake_news_detector/` |

This makes the project easier to understand and maintain.

### 3. Shared Paths Were Centralized

The file `fake_news_detector/settings.py` was added so paths are not repeated everywhere.

It defines paths such as:

```python
MODELS_DIR = BASE_DIR / "models"
METRICS_FILE = BASE_DIR / "notebooks" / "model_performance_cpu.csv"
TRAIN_CSV = TRAINING_DIR / "Training.csv"
TEST_CSV = TRAINING_DIR / "test.csv"
```

This makes future folder changes easier.

### 4. Flask App Was Created

The Flask app uses:

- `create_app()` in `fake_news_detector/__init__.py`
- routes from `fake_news_detector/routes.py`
- templates from `fake_news_detector/templates/`
- static files from `fake_news_detector/static/`

The main pages are:

| Route | Page |
| --- | --- |
| `/` | Home page |
| `/detect` | Fake news detection page |
| `/about` | Project information page |
| `/stats` | Model statistics page |

### 5. Model Loading Was Added

`fake_news_detector/services.py` contains `DetectorService`.

It:

- Reads `notebooks/model_performance_cpu.csv`.
- Finds the model with the best accuracy.
- Tries to load that model from `models/`.
- Falls back to known models such as `XGBClassifier_model.pkl` or `LogisticRegression_model.pkl`.
- If model loading fails, still allows the app to work using local analyzer logic.

### 6. Text Analysis Was Added

`fake_news_detector/utils.py` checks the submitted text for:

- Clickbait phrases.
- Emotional words.
- Suspicious wording.
- Missing verification signals.
- Impossible or unrealistic claims.
- Satire/parody signals.
- Excessive uppercase words.
- Excessive exclamation marks.
- Sentence and word statistics.

This gives the app useful explanations instead of only showing `REAL` or `FAKE`.

### 7. Prediction Flow Was Implemented

When the user submits text:

1. Flask receives the POST request in `/detect`.
2. The text is validated.
3. The text is analyzed using `analyze_text()`.
4. A statistical feature vector is created.
5. The saved model tries to predict the label.
6. Strong suspicious signals can override weak model output.
7. The app returns:
   - prediction label,
   - confidence,
   - source of prediction,
   - text statistics,
   - explanation notes.

### 8. Frontend Pages Were Built

The templates create a user-facing web interface:

- `base.html` provides the common layout.
- `home.html` shows project summary.
- `detect.html` contains the input form and result card.
- `stats.html` displays model performance information.
- `about.html` explains the project.
- `error.html` handles app errors.

The CSS and JavaScript make the app more usable and responsive.

### 9. Large Files Were Moved To Git LFS

GitHub does not allow normal Git files larger than 100 MB. Some datasets and model files exceeded that limit.

Git LFS was added for:

- `models/*.pkl`
- `models/*.h5`
- `data/training/*.csv`
- `data/training/*.pkl`
- `analysis/resource_utilization/*.pkl`

This allows the repository to store code normally while large model/data files are handled by Git LFS.

## How To Run The App

### Install uv

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Linux/macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

After installing, restart the terminal and confirm:

```bash
uv --version
```

Recommended uv install:

```bash
uv sync
```

Install optional ML model dependencies:

```bash
uv sync --extra ml
```

Install the full notebook/training dependency stack:

```bash
uv sync --extra training
```

Run with uv:

```bash
uv run flask --app app run --debug
```

Legacy pip install:

```bash
pip install -r requirements.txt
```

Legacy optional ML model dependencies:

```bash
pip install -r requirements-ml.txt
```

Run the Flask app:

```bash
flask --app app run --debug
```

Open:

```text
http://127.0.0.1:5000
```

## Bash Helper Script

The project includes `scripts/project.sh` to make setup and execution easier.

Make it executable:

```bash
chmod +x scripts/project.sh
```

Install app and model-loading dependencies:

```bash
./scripts/project.sh setup-ml
```

Run the Flask app:

```bash
./scripts/project.sh run
```

Run the full notebook-export training script:

```bash
./scripts/project.sh train
```

Rebuild vocabulary embeddings:

```bash
./scripts/project.sh embeddings
```

Run resource utilization analysis:

```bash
./scripts/project.sh analyze
```

Run training, analysis, and then start the app:

```bash
./scripts/project.sh all
```

The training commands are heavy. They can download large Word2Vec and spaCy assets, use significant memory, and take a long time depending on the machine.

## What `build_vocab_embeddings.py` Does

This script is optional. It is used when you want to rebuild `models/vocab_embeddings.pkl`.

It:

1. Reads vocabulary from `Training.csv` and `test.csv`.
2. Adds project-specific fake news keywords from `utils.py`.
3. Uses spaCy to lemmatize words.
4. Streams Google News Word2Vec embeddings.
5. Keeps only vectors for words useful to this project.
6. Saves the smaller embedding dictionary to `models/vocab_embeddings.pkl`.

This script may take time and requires internet access because it streams a large Word2Vec file.

## Final Implementation Summary

The final project is a Flask-based fake news detection web app built on top of already-trained machine learning assets. The original datasets, notebooks, trained models, evaluation metrics, and reports were kept, but the project was reorganized into a cleaner structure. The application layer was added to make the trained models usable through a browser interface, with validation, local text analysis, confidence scoring, explanations, and model statistics.
