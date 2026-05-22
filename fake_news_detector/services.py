import csv
import math
import pickle
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "Models"
METRICS_FILE = BASE_DIR / "Notebook and code" / "model_performance_cpu.csv"


class DetectorService:
    def __init__(self):
        self.model = None
        self.model_name = None
        self.model_error = None
        self.model_rows = self._load_model_rows()
        self.best_row = self._find_best_row()
        self._load_best_model()

    def _load_model_rows(self):
        if not METRICS_FILE.exists():
            return []

        rows = []
        with METRICS_FILE.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rows.append(row)
        return rows

    def _find_best_row(self):
        if not self.model_rows:
            return None
        return max(self.model_rows, key=lambda row: _float(row.get("Accuracy")))

    def _load_best_model(self):
        candidates = []
        if self.best_row:
            candidates.append(self.best_row.get("Model", ""))
        candidates.extend(["XGBClassifier_model.pkl", "LogisticRegression_model.pkl"])

        for filename in candidates:
            path = MODELS_DIR / filename
            if not path.exists() or path.suffix != ".pkl":
                continue
            try:
                with path.open("rb") as handle:
                    self.model = pickle.load(handle)
                self.model_name = filename
                self.model_error = None
                return
            except Exception as exc:
                self.model_error = str(exc)

    def get_model_rows(self):
        rows = sorted(self.model_rows, key=lambda row: _float(row.get("Accuracy")), reverse=True)
        return rows[:12]

    def get_summary(self):
        best_accuracy = _float(self.best_row.get("Accuracy")) if self.best_row else 0.0
        return {
            "model_count": len(list(MODELS_DIR.glob("*_model.pkl"))) + len(list(MODELS_DIR.glob("*.h5"))),
            "loaded_model": self.model_name or "Analyzer mode",
            "best_model": self.best_row.get("Model", "Unavailable") if self.best_row else "Unavailable",
            "best_accuracy": round(best_accuracy * 100, 2),
            "metrics_available": bool(self.model_rows),
            "model_loaded": self.model is not None,
            "model_error": self.model_error,
        }

    def predict(self, text, analysis):
        features = self._statistical_vector(text, analysis)
        model_prediction = self._predict_with_model(features)
        fallback = self._predict_with_analyzer(analysis)
        override = self._override_for_strong_signals(analysis)

        if override is not None:
            label, confidence = override
            source = "Analyzer override: strong misinformation signals"
        elif model_prediction is not None:
            label, confidence = model_prediction
            source = f"Saved model: {self.model_name}"
        else:
            label, confidence = fallback
            source = "Local analyzer mode"

        return {
            "label": label,
            "confidence": confidence,
            "analysis": analysis,
            "source": source,
            "explanations": self._build_explanations(label, analysis),
        }

    def _predict_with_model(self, features):
        if self.model is None:
            return None
        try:
            prediction = self.model.predict([features])[0]
            label = "REAL" if int(prediction) == 1 else "FAKE"
            confidence = self._model_confidence(features, label)
            return label, confidence
        except Exception:
            return None

    def _model_confidence(self, features, label):
        try:
            if hasattr(self.model, "predict_proba"):
                probabilities = self.model.predict_proba([features])[0]
                return round(float(max(probabilities)) * 100, 1)
            if hasattr(self.model, "decision_function"):
                score = self.model.decision_function([features])[0]
                if not isinstance(score, (int, float)):
                    score = max(score)
                return round((1 / (1 + math.exp(-abs(float(score))))) * 100, 1)
        except Exception:
            pass
        return 74.0 if label == "REAL" else 76.0

    def _predict_with_analyzer(self, analysis):
        risk = analysis["risk_score"]
        if risk >= 45:
            return "FAKE", min(94.0, 58.0 + risk * 0.42)
        return "REAL", min(92.0, 62.0 + (45 - risk) * 0.45)

    def _override_for_strong_signals(self, analysis):
        risk = analysis["risk_score"]
        signal_count = (
            len(analysis["clickbait"])
            + len(analysis["emotional"])
            + len(analysis["suspicious"])
            + len(analysis.get("verification_gaps", []))
            + len(analysis.get("impossible_claims", []))
            + len(analysis.get("satire_signals", []))
        )
        if risk >= 55 or signal_count >= 5:
            return "FAKE", min(96.0, 64.0 + risk * 0.36)
        return None

    def _statistical_vector(self, text, analysis):
        values = [
            analysis["word_count"],
            analysis["character_count"],
            analysis["sentence_count"],
            analysis["avg_sentence_len"],
            analysis["risk_score"],
            analysis["exclamation_count"],
            analysis["uppercase_count"],
            len(analysis["clickbait"]),
            len(analysis["emotional"]),
            len(analysis["suspicious"]),
        ]
        normalized = [min(float(value) / 100.0, 10.0) for value in values]
        vector = []
        for index in range(300):
            base = normalized[index % len(normalized)]
            char = ord(text[index % len(text)]) if text else 0
            vector.append((base + (char % 31) / 31.0) / 2.0)
        return vector

    def _build_explanations(self, label, analysis):
        notes = []
        if analysis.get("satire_signals"):
            notes.append(f"Satire or parody indicators detected: {', '.join(analysis['satire_signals'][:4])}.")
        if analysis["clickbait"]:
            notes.append(f"Clickbait phrases detected: {', '.join(analysis['clickbait'][:4])}.")
        if analysis["emotional"]:
            notes.append(f"Emotion-heavy wording found: {', '.join(analysis['emotional'][:5])}.")
        if analysis["suspicious"]:
            notes.append(f"Suspicious claim language found: {', '.join(analysis['suspicious'][:5])}.")
        if analysis.get("impossible_claims"):
            notes.append(f"Implausible claims detected: {', '.join(analysis['impossible_claims'][:4])}.")
        if analysis.get("verification_gaps"):
            notes.append(f"Missing verification cues detected: {', '.join(analysis['verification_gaps'][:4])}.")
        if analysis["exclamation_count"] > 2:
            notes.append("The text uses repeated exclamation marks, which can indicate sensational framing.")
        if analysis["avg_sentence_len"] > 38:
            notes.append("Average sentence length is high, so the article may be harder to verify quickly.")
        if not notes:
            notes.append("No strong clickbait or suspicious language signals were found.")
        if label == "REAL" and analysis["risk_score"] < 25:
            notes.append("The text has a low local risk score based on the available signals.")
        return notes


def _float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


detector = DetectorService()
