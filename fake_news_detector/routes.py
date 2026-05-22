from flask import Blueprint, render_template, request

from .services import detector
from .utils import analyze_text, validate_news_text


main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def home():
    stats = detector.get_summary()
    return render_template("home.html", stats=stats)


@main_bp.route("/detect", methods=["GET", "POST"])
def detect():
    result = None
    input_text = ""
    error = None

    if request.method == "POST":
        input_text = request.form.get("news_text", "")
        error = validate_news_text(input_text)
        if error is None:
            analysis = analyze_text(input_text)
            result = detector.predict(input_text, analysis)

    return render_template(
        "detect.html",
        input_text=input_text,
        error=error,
        result=result,
    )


@main_bp.route("/about")
def about():
    return render_template("about.html", stats=detector.get_summary())


@main_bp.route("/stats")
def stats():
    return render_template(
        "stats.html",
        summary=detector.get_summary(),
        model_rows=detector.get_model_rows(),
    )
