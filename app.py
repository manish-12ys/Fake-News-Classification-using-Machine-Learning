from fake_news_detector import create_app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
