# app.py
from flask import Flask, render_template, request
from model import predict_news

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    results = None
    if request.method == "POST":
        news_text = request.form.get("news")
        if news_text:
            results = predict_news(news_text)
    return render_template("index.html", results=results)

if __name__ == "__main__":
    app.run(debug=True)
