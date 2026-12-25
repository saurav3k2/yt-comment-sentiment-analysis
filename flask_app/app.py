"""HTTP service for sentiment predictions and visualizations."""

import os
import string
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import io
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import joblib
import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import matplotlib.dates as mdates

app = Flask(__name__)
CORS(app)

@lru_cache(maxsize=1)
def language_tools():
    words = set(stopwords.words("english"))
    return words, WordNetLemmatizer()


def preprocess_comment(comment):
    words, lemmatizer = language_tools()
    text = re.sub(r"[^a-zA-Z0-9\s" + re.escape(string.punctuation) + "]", "", comment.lower().strip())
    return ' '.join(lemmatizer.lemmatize(w) for w in text.split() if w not in words)


@lru_cache(maxsize=1)
def load_model_and_vectorizer():
    import mlflow

    # MLflow reads MLFLOW_TRACKING_URI from the environment.
    uri = os.getenv('MODEL_URI', 'models:/yt_chrome_plugin_model/1')
    default = Path(__file__).resolve().parents[1] / 'tfidf_vectorizer.pkl'
    path = Path(os.getenv('VECTORIZER_PATH', str(default)))
    return mlflow.pyfunc.load_model(uri), joblib.load(path)


@app.route('/')
def home():
    return "Flask API Running ✅"


def predict_comments(comments):
    model, vectorizer = load_model_and_vectorizer()
    names = list(vectorizer.get_feature_names_out())
    schema = model.metadata.get_input_schema()
    expected = [col.name for col in schema.inputs] if schema else names
    if len(names) != len(expected) or set(names) != set(expected):
        raise ValueError("The vectorizer vocabulary does not match the model signature")

    # Bound dense allocation even when the client submits a long discussion.
    predictions = []
    for start in range(0, len(comments), 128):
        batch = [preprocess_comment(c) for c in comments[start:start + 128]]
        matrix = vectorizer.transform(batch)
        frame = pd.DataFrame(matrix.toarray(), columns=names)
        result = model.predict(frame.loc[:, expected])
        if len(result) != len(batch):
            raise ValueError("Model returned an unexpected number of predictions")
        predictions.extend(str(value) for value in result)
    return predictions


def predict_request(with_timestamps=False):
    data = request.get_json(silent=True)
    items = data.get('comments') if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        return jsonify(error="Provide a non-empty comments array"), 400
    if with_timestamps:
        if any(not isinstance(x, dict) or x.get('timestamp') is None for x in items):
            return jsonify(error="Each comment requires text and timestamp"), 400
        comments = [x.get('text') for x in items]
    else:
        comments = items
    if any(not isinstance(c, str) or not c.strip() for c in comments):
        return jsonify(error="Each comment must contain non-blank text"), 400

    try:
        predictions = predict_comments(comments)
    except Exception:
        app.logger.exception("Sentiment prediction failed")
        return jsonify(error="Prediction unavailable"), 500

    rows = []
    for i, (text, label) in enumerate(zip(comments, predictions)):
        row = {"comment": text, "sentiment": label}
        if with_timestamps:
            row["timestamp"] = items[i]["timestamp"]
        rows.append(row)
    return jsonify(rows)


@app.route('/predict_with_timestamps', methods=['POST'])
def predict_with_timestamps():
    return predict_request(with_timestamps=True)


@app.route('/predict', methods=['POST'])
def predict():
    return predict_request()


# -----------------------------
# PIE CHART
# -----------------------------
@app.route('/generate_chart', methods=['POST'])
def generate_chart():
    try:
        data = request.get_json()
        sentiment_counts = data.get('sentiment_counts')

        labels = ['Positive', 'Neutral', 'Negative']
        sizes = [
            int(sentiment_counts.get('1', 0)),
            int(sentiment_counts.get('0', 0)),
            int(sentiment_counts.get('-1', 0))
        ]

        plt.figure(figsize=(6, 6))
        plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140)
        plt.axis('equal')

        img_io = io.BytesIO()
        plt.savefig(img_io, format='PNG', transparent=True)
        img_io.seek(0)
        plt.close()

        return send_file(img_io, mimetype='image/png')

    except Exception as e:
        return jsonify({"error": f"Chart generation failed: {str(e)}"}), 500


# -----------------------------
# WORDCLOUD
# -----------------------------
@app.route('/generate_wordcloud', methods=['POST'])
def generate_wordcloud():
    try:
        data = request.get_json()
        comments = data.get('comments')

        preprocessed = [preprocess_comment(c) for c in comments]
        text = ' '.join(preprocessed)

        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='black'
        ).generate(text)

        img_io = io.BytesIO()
        wordcloud.to_image().save(img_io, format='PNG')
        img_io.seek(0)

        return send_file(img_io, mimetype='image/png')

    except Exception as e:
        return jsonify({"error": f"Word cloud failed: {str(e)}"}), 500


# -----------------------------
# TREND GRAPH
# -----------------------------
@app.route('/generate_trend_graph', methods=['POST'])
def generate_trend_graph():
    try:
        data = request.get_json()
        sentiment_data = data.get('sentiment_data')

        df = pd.DataFrame(sentiment_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        df['sentiment'] = df['sentiment'].astype(int)

        monthly = df.resample('ME')['sentiment'].value_counts().unstack(fill_value=0)

        plt.figure(figsize=(10, 5))

        for sentiment_value in [-1, 0, 1]:
            if sentiment_value in monthly.columns:
                plt.plot(monthly.index, monthly[sentiment_value])

        plt.tight_layout()

        img_io = io.BytesIO()
        plt.savefig(img_io, format='PNG')
        img_io.seek(0)
        plt.close()

        return send_file(img_io, mimetype='image/png')

    except Exception as e:
        return jsonify({"error": f"Trend graph failed: {str(e)}"}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)