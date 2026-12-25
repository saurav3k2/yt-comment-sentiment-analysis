# YouTube comment sentiment analyzer

This Flask service turns a batch of comments into sentiment labels, monthly trends and word clouds for a [Chrome extension](https://github.com/saurav3k2/yt-chrome-plugin-frontend). It uses TF-IDF and a three-class LightGBM model.

**Data scope.** The [ingestion script](src/data/data_ingestion.py) uses a [Reddit sentiment dataset](https://github.com/Himanshu-1703/reddit-sentiment-analysis/blob/main/data/reddit.csv). Evaluation on that split measures Reddit performance. A separate labeled sample of YouTube comments is needed to estimate quality on the intended audience.

## Run the offline tests

From the repository root in a fresh Python 3.10 environment, run the following commands. No AWS access, language downloads or trained model is needed for these tests.

```bash
python -m pip install Flask==3.0.3 flask-cors pandas==2.2.2 scikit-learn==1.5.1 nltk==3.9.1 matplotlib wordcloud joblib
python -m unittest discover -s tests -p test_prediction_contract.py -v
```

The [tests](tests/test_prediction_contract.py) use a fitted TF-IDF vectorizer, Flask’s test client and a stand-in classifier. They check batch ordering, timestamps, malformed requests and feature mismatches. They do not measure trained-model accuracy.

## Run the API with a trained model

Use the [full environment](requirements.txt) in a clean Python 3.10 virtual environment. Configure `MLFLOW_TRACKING_URI` for your registry, `MODEL_URI` for the intended model version and `VECTORIZER_PATH` for the matching trusted vectorizer. The default vectorizer path is `tfidf_vectorizer.pkl` at the repository root. The fallback model URI is `models:/yt_chrome_plugin_model/1`.

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
python flask_app/app.py
```

From another terminal, send a request.

```bash
curl -X POST http://127.0.0.1:5000/predict -H 'Content-Type: application/json' -d '{"comments":["Clear explanation","I could not follow the last step"]}'
```

The response is a list of objects containing the original comment and a string sentiment label. Labels are `"1"` (positive), `"0"` (neutral) and `"-1"` (negative). Invalid comment arrays return HTTP 400. The service loads artifacts on the first valid prediction. A successful root request alone does not verify model availability.

| POST endpoint | JSON input | Output |
| --- | --- | --- |
| `/predict` | `{"comments":["Great tutorial"]}` | Sentiment per comment |
| `/predict_with_timestamps` | `{"comments":[{"text":"Helpful","timestamp":"2026-01-01"}]}` | Labels with original timestamps |
| `/generate_chart` | `{"sentiment_counts":{"1":5,"0":3,"-1":2}}` | PNG pie chart |
| `/generate_wordcloud` | `{"comments":["Clear examples"]}` | PNG word cloud |
| `/generate_trend_graph` | `{"sentiment_data":[{"timestamp":"2026-01-01","sentiment":1}]}` | PNG monthly trends |

## Train and evaluate

The [DVC pipeline](dvc.yaml) reads [parameters](params.yaml) for a 36% holdout and up to 10,000 unigram, bigram and trigram features. The source URL points to a moving branch. Record the exact dataset revision for a reproducible comparison.

```bash
dvc repro model_building
# Configure your MLflow destination before logging evaluation artifacts
dvc repro model_evaluation
# Only when you intend to register a new Staging version
dvc repro model_registration
```

- [Training](src/model/model_building.py) fits the vocabulary on training comments and saves the classifier and vectorizer together.
- [Evaluation](src/model/model_evaluation.py) logs class-level precision, recall, F1 and a confusion matrix. Inspect macro F1 alongside the weakest class and compare with a majority-class baseline before publishing results.
- [Serving](flask_app/app.py) checks feature names, restores their model order and converts at most 128 rows at a time to dense input. Use classifier and vectorizer artifacts from the same run because feature names cannot verify IDF weights.

## Deployment notes

The [workflow](.github/workflows/cicd.yaml) is scoped to master pushes. It requires the MLflow tracking URI secret, AWS access and configured DVC and ECR destinations. Review those destinations before enabling deployment. It tests Staging and builds an image. The separate [promotion script](scripts/promote_model.py) changes registry state and is not invoked by those tests.

For a local image, provide the matching vectorizer at the repository root and run `docker build -f dockerfile -t comment-api .`. Pass the tracking and model URIs at runtime. Limit access to the development server and configure authentication and request limits before exposing it publicly.

## License

The original project README specifies MIT. The [license file](LICENSE) is empty, so confirm the license text with the author before reuse.

Project structure adapted from [Cookiecutter Data Science](https://github.com/drivendataorg/cookiecutter-data-science).
