from flask import Flask


def create_app():
    from .routes import main_bp

    app = Flask(__name__)
    app.config["SECRET_KEY"] = "fake-news-detector-dev-key"
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

    app.register_blueprint(main_bp)

    @app.errorhandler(404)
    def not_found(error):
        return (
            app.jinja_env.get_template("error.html").render(
                code=404,
                title="Page not found",
                message="The page you requested does not exist.",
            ),
            404,
        )

    @app.errorhandler(413)
    def too_large(error):
        return (
            app.jinja_env.get_template("error.html").render(
                code=413,
                title="Text too large",
                message="Please submit a shorter article.",
            ),
            413,
        )

    @app.errorhandler(500)
    def server_error(error):
        return (
            app.jinja_env.get_template("error.html").render(
                code=500,
                title="Something went wrong",
                message="The detector could not complete that request.",
            ),
            500,
        )

    return app
