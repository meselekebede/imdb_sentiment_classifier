# IMDb review sentiment classifier

**Natural language processing · scikit-learn · Flask**

Give the classifier an English movie review and it returns a positive or negative label with a confidence score. A compact TF-IDF vocabulary and logistic regression make it easy to trace a review from raw text to a prediction.

[Web app](app.py) · [Command line](predict.py) · [Preprocessing](utils.py) · [Training](train.py)

![IMDb review form with an original example review ready to submit](docs/images/demo.png)

*Flask template preview with sample input before submission.*

## Try it locally

Run these commands from the repository root in an activated Python virtual environment. Only load model files from a source you trust. The included Joblib files depend on compatible scikit-learn versions.

```sh
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
python predict.py "The quiet opening drew me in, and the final scene made me want to watch the whole film again."
python -m flask --app app run
```

Visit [localhost:5000](http://127.0.0.1:5000/) and try the same review. The form sends a `review` field to `POST /predict` and renders the answer as HTML. The CLI prints the label and confidence directly. The NLTK setup needs network access on first use.

## How the two interfaces share a model

```mermaid
flowchart LR
    A["Flask form"] --> C["Clean and lemmatize"]
    B["CLI argument"] --> C
    C --> D["TF-IDF vectorizer"]
    D --> E["Logistic regression"]
    E --> F["Label and confidence"]
    G["Training split"] -. fit .-> D
    G -. fit on vectors .-> E
```

[Preprocessing](utils.py) lowercases the text, removes markup, URLs, email addresses, digits and punctuation, then filters stop words and lemmatizes the remaining tokens. Both interfaces use the saved vocabulary, so the model sees the same feature order at inference.

## Retrain and evaluate

Run `python train.py` in a separate working copy if you want to preserve the bundled model. It overwrites `models/vectorizer.pkl` and `models/model.pkl`. Always keep the pair together.

| Stage | Setting in the training script |
| --- | --- |
| Input | `data/IMDB_Dataset.csv` with `review` and `sentiment` columns |
| Sampling | Shuffle with seed 42 and take up to 5,000 reviews |
| Evaluation | 80/20 train/test split with seed 42 |
| Features | Fit up to 5,000 TF-IDF features on training reviews only |
| Estimator | Logistic regression with up to 1,000 iterations |

The script prints held-out accuracy for that run. Confidence is the larger of the two predicted class probabilities, rounded to four decimals. It does not measure the accuracy of the whole classifier.

## A useful failure case

Compare **“The acting was good”** with **“The acting was not good.”** Stop-word removal can discard *not*, leaving identical features. This makes the example a practical starting point for testing negation handling, word pairs and mixed reviews.
