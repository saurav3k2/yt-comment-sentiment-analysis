# YouTube comment sentiment analyzer

A [Chrome extension](https://github.com/saurav3k2/yt-chrome-plugin-frontend) sends top-level comments to a Flask API. The API classifies each comment, groups reactions by month and produces a word cloud.

**What the model measures.** The [training source](src/data/data_ingestion.py) is a [Reddit sentiment dataset](https://github.com/Himanshu-1703/reddit-sentiment-analysis/blob/main/data/reddit.csv). A held-out score from this pipeline measures performance on Reddit. Assessing YouTube performance requires a separately labeled sample of YouTube comments.

## Run a quick check

Use a Python 3.10 virtual environment from the repository root. These tests fit a tiny classifier on synthetic comments and check the evaluation math without any registry or AWS credentials.

```bash
python -m pip install pandas==2.2.2 scikit-learn==1.5.1
python -m unittest -v test_evaluate_local
```

## Train and compare with a baseline

The [DVC pipeline](dvc.yaml) splits the data, normalizes comments, then fits a TF-IDF vectorizer and a three-class LightGBM model. [Parameters](params.yaml) set a 36% holdout, word sequences of length one to three and a maximum of 10,000 features.

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
dvc repro model_building
python evaluate_local.py
```

Ingestion requires internet access. The [local evaluator](evaluate_local.py) reads the processed splits under `data/interim/` and the matching `tfidf_vectorizer.pkl` and `lgbm_model.pkl` at the repository root. Load only trusted artifacts generated together.

| Output | Interpretation |
| --- | --- |
| `macro_f1` | Average F1 across negative, neutral and positive classes with equal weight |
| `majority_macro_f1` | Same metric when always predicting the most frequent training label |
| `class_counts` and `test_rows` | Holdout composition and size |

Report scores with the exact dataset and model revision. The upstream data URL tracks a moving branch. For class-level metrics and a confusion matrix, see [MLflow evaluation](src/model/model_evaluation.py).

## Try the API

[The Flask app](flask_app/app.py) loads a registered MLflow model at startup. Configure its tracking endpoint and model version for a registry you control and place the matching vectorizer at the repository root. The local scoring command above works independently of that service.

```bash
python flask_app/app.py
```

In a second terminal, send a batch.

```bash
curl -X POST http://127.0.0.1:5000/predict -H 'Content-Type: application/json' -d '{"comments":["Clear explanation","I could not follow the last step"]}'
```

| POST route | Input | Output |
| --- | --- | --- |
| `/predict` | Array of strings in `comments` | Original text and label per comment |
| `/predict_with_timestamps` | Array of objects with `text` and `timestamp` in `comments` | Labels with original timestamps |
| `/generate_chart` | Counts in `sentiment_counts` keyed by `"1"`, `"0"` and `"-1"` | PNG pie chart |
| `/generate_trend_graph` | Array of timestamps and sentiment values in `sentiment_data` | PNG monthly trends |
| `/generate_wordcloud` | Array of strings in `comments` | PNG word cloud |

The API returns string labels for positive (`"1"`), neutral (`"0"`) and negative (`"-1"`) comments. See [request examples](scripts/test_flask_api.py). Training and serving currently treat some stopwords differently. Check negation and punctuation on labeled examples before relying on the scores.

## Deployment notes

The [workflow](.github/workflows/cicd.yaml) runs on pushes and includes remote writes to DVC and AWS. Check the destinations and credentials before enabling it on a fork. The Flask development server runs in debug mode and should stay on a trusted local network. The [container recipe](dockerfile) expects a fitted vectorizer at build time.

## License and attribution

The original README identifies the project as MIT licensed. The [license file](LICENSE) is empty. Confirm the terms with the author before reuse.

Project structure adapted from [Cookiecutter Data Science](https://github.com/drivendataorg/cookiecutter-data-science).
