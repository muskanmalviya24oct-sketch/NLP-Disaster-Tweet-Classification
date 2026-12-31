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
# NLP Disaster Tweet Classification

## Project Overview
This project uses Natural Language Processing and Machine Learning to classify tweets as disaster-related or non-disaster-related.

## Technologies Used
- Python
- Pandas and NumPy
- NLTK
- Scikit-learn
- Flask
- Gunicorn
- HTML and CSS

## Model
The trained machine learning model processes tweet text and predicts whether a tweet indicates a disaster.

## Web Application
The Flask application provides a user-friendly interface where users can enter tweets and receive predictions.

## Live Deployment
Application hosted on Render:

https://nlp-disaster-tweet-classification.onrender.com/

## Repository Contents
- `app.py` – Flask application
- `models/` – Trained model
- `templates/` – HTML interface
- `static/` – CSS styling
- `requirements.txt` – Project dependencies
- `NLP_Disaster_Tweet_Classification_Presentation.pptx` – Project presentation