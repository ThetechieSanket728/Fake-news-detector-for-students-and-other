from flask import Flask, render_template, request
import pickle
import re
import numpy as np
import requests
from bs4 import BeautifulSoup

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

STOPWORDS = {
    "the","is","and","a","an","of","to","in","on","for","with",
    "that","this","it","as","by","are","was","were","be","from"
}

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    words = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(words)

def fetch_news(url):
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        soup = BeautifulSoup(r.text, "html.parser")
        return " ".join(p.get_text() for p in soup.find_all("p"))
    except:
        return ""

def trusted_source(url):
    trusted = ["bbc.com", "reuters.com", "nytimes.com", "theguardian.com", "gov", "edu"]
    return any(t in url.lower() for t in trusted)

@app.route("/", methods=["GET", "POST"])
def index():
    result = confidence = summary = url = None

    if request.method == "POST":
        url = request.form["url"]
        text = fetch_news(url)

        if text:
            vec = vectorizer.transform([clean_text(text)])
            pred = model.predict(vec)[0]
            prob = model.predict_proba(vec)[0]
            confidence = round(np.max(prob) * 100, 2)

            if trusted_source(url):
                result = "Real News (Trusted Source)"
                confidence = max(confidence, 85)
            else:
                result = "Fake News" if pred == 1 else "Real News"

            summary = ". ".join(text.split(".")[:3]) + "."

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        summary=summary,
        url=url
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
