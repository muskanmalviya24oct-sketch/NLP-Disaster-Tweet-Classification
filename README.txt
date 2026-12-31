# Disaster Tweet Classifier — Flask starter

## Project integration

Copy these files/folders into the root of your existing project:

- `app.py`
- `requirements.txt`
- `templates/index.html`
- `static/style.css`

Keep your existing model at:

`models/disaster_tweet_model.pkl`

The app expects the saved scikit-learn Pipeline trained in your notebook, with
one `text` input column and these numeric features:

`Character_Count`, `Word_Count`, `Hashtag_Count`, `Mention_Count`, `URL_Count`,
`Positive_Sentiment`, `Negative_Sentiment`, `Neutral_Sentiment`,
`Compound_Sentiment`.

The app reproduces the notebook's final text path: cleaning, TweetTokenizer,
stopword removal with negations preserved, POS-aware lemmatization, and joining
the lemmas into the `text` input column.

## Run locally (Windows PowerShell)

Open a terminal in the project root and activate your existing virtual environment:

```powershell
.env\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start the app:

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Important

Use the same or compatible scikit-learn version that was used to train and save
the pickle model. If joblib reports a version or unpickling error, check the
notebook environment's `sklearn.__version__` and install that version.

The prediction is a model estimate, not a verified emergency alert. The local
Flask development server is for testing; deployment needs a production WSGI
server and a hosting platform.
