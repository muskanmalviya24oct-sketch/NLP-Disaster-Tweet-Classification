import html
import os
import re
import unicodedata
from pathlib import Path

import joblib
import nltk
import pandas as pd
from flask import Flask, redirect, render_template, request, session, url_for
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "disaster_tweet_model.pkl"
THRESHOLD = 0.45
HISTORY_LIMIT = 5

app = Flask(__name__)
# Local-demo fallback only. Set FLASK_SECRET_KEY to a private random value for deployment.
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "local-demo-change-this-secret")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}. Place disaster_tweet_model.pkl inside models/."
    )
model = joblib.load(MODEL_PATH)


def ensure_nltk_resource(resource_path, package_name):
    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(package_name, quiet=True)


ensure_nltk_resource("corpora/stopwords", "stopwords")
ensure_nltk_resource("corpora/wordnet", "wordnet")
ensure_nltk_resource("sentiment/vader_lexicon.zip", "vader_lexicon")
ensure_nltk_resource("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng")
try:
    nltk.pos_tag(["test"])
except LookupError:
    nltk.download("averaged_perceptron_tagger", quiet=True)

tokenizer = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)
lemmatizer = WordNetLemmatizer()
sia = SentimentIntensityAnalyzer()
stop_words = set(stopwords.words("english"))
stop_words.difference_update({
    "don't", "doesn't", "didn't", "won't", "wouldn't", "shouldn't",
    "couldn't", "isn't", "aren't", "wasn't", "weren't", "hasn't",
    "haven't", "hadn't", "mustn't", "needn't", "shan't", "n't"
})


def clean_encoding_artifacts(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"(?i)(?:û|Ã|Â|â€|ðŸ)[^\s]*", "", text)
    text = re.sub(r"[ûÃÂ]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_tweet(text):
    text = html.unescape(str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^\w\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def get_wordnet_pos(tag):
    from nltk.corpus import wordnet
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def make_final_text(raw_text):
    cleaned = clean_tweet(clean_encoding_artifacts(raw_text))
    tokens = tokenizer.tokenize(cleaned)
    tokens = [token for token in tokens if any(char.isalnum() for char in token)]
    tokens_no_stopwords = [word for word in tokens if word not in stop_words]
    tagged_words = nltk.pos_tag(tokens_no_stopwords)
    lemmas = [lemmatizer.lemmatize(word, get_wordnet_pos(tag)) for word, tag in tagged_words]
    return " ".join(lemmas)


def make_numeric_features(raw_text):
    source_text = clean_encoding_artifacts(raw_text)
    sentiment = sia.polarity_scores(source_text)
    return {
        "Character_Count": len(source_text),
        "Word_Count": len(source_text.split()),
        "Hashtag_Count": len(re.findall(r"#\w+", source_text)),
        "Mention_Count": len(re.findall(r"@\w+", source_text)),
        "URL_Count": len(re.findall(r"http\S+|www\.\S+", source_text)),
        "Positive_Sentiment": sentiment["pos"],
        "Negative_Sentiment": sentiment["neg"],
        "Neutral_Sentiment": sentiment["neu"],
        "Compound_Sentiment": sentiment["compound"],
    }


def predict_tweet(raw_text):
    model_input = pd.DataFrame([{
        "text": make_final_text(raw_text),
        **make_numeric_features(raw_text)
    }])
    probabilities = model.predict_proba(model_input)[0]
    disaster_index = list(model.classes_).index(1)
    disaster_probability = float(probabilities[disaster_index])
    predicted_label = int(disaster_probability >= THRESHOLD)
    return {
        "result": "Disaster-related" if predicted_label else "Non-disaster",
        "disaster_probability": round(disaster_probability * 100, 2),
        "threshold": THRESHOLD,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    tweet = ""
    if request.method == "POST":
        tweet = request.form.get("tweet", "").strip()
        if tweet:
            try:
                prediction = predict_tweet(tweet)
                history = session.get("history", [])
                history.insert(0, {
                    "tweet": tweet[:180] + ("…" if len(tweet) > 180 else ""),
                    "result": prediction["result"],
                    "probability": prediction["disaster_probability"],
                })
                session["history"] = history[:HISTORY_LIMIT]
                session.modified = True
            except Exception:
                app.logger.exception("Prediction failed")
                prediction = {"error": "The tweet could not be processed. Check the app setup and NLTK resources, then try again."}
    return render_template("index.html", prediction=prediction, tweet=tweet, history=session.get("history", []))


@app.route("/clear", methods=["GET", "POST"])
def clear_input():
    # Redirecting to GET clears the current text/result but keeps prediction history.
    return redirect(url_for("index"))


@app.route("/clear-history", methods=["POST"])
def clear_history():
    session.pop("history", None)
    return redirect(url_for("index"))


if __name__ == "__main__":
    # Local development only; use a production WSGI server for public hosting.
    app.run(host="127.0.0.1", port=5000, debug=True)
