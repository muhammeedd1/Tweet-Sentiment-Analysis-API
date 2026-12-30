<div align="center">

# 🐦 Tweet Sentiment Analysis API

**An end-to-end NLP project that classifies tweets as _Positive_, _Neutral_ or _Negative_.**
Tweet cleaning → TF-IDF → Support Vector Machine, served with FastAPI, secured with an API key and packaged with Docker.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3.10-154F5B)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

</div>

---

## Table of Contents

1. [Overview](#1-overview)
2. [Key Features](#2-key-features)
3. [Architecture](#3-architecture)
4. [Dataset](#4-dataset)
5. [Text Preprocessing](#5-text-preprocessing)
6. [Feature Extraction Experiments](#6-feature-extraction-experiments)
7. [Model Performance](#7-model-performance)
8. [Project Structure](#8-project-structure)
9. [Getting Started](#9-getting-started)
10. [API Reference](#10-api-reference)
11. [Docker](#11-docker)
12. [Retraining the Model](#12-retraining-the-model)
13. [Design Decisions](#13-design-decisions)
14. [Limitations and Next Steps](#14-limitations-and-next-steps)
15. [Author](#15-author)

---

## 1. Overview

Tweets are short, noisy and full of mentions, links, hashtags, stretched words and emoticons. This project takes that raw text all the way to a working API:

- a **notebook** that explores the data and compares five ways of turning text into numbers,
- a **training script** that reproduces the chosen model and saves its artifacts,
- a **REST API** that loads those artifacts once and classifies new tweets, one at a time or in batches,
- a **Docker image** that runs the API without installing Python or any library.

**Example**

| Tweet | Prediction |
|---|---|
| `I love this phone :)` | Positive |
| `I don't like this phone` | Negative |
| `The store opens on Monday morning` | Neutral |

---

## 2. Key Features

- **Tweet-aware cleaning:** emoticons become words (`:)` → `happy`), hashtags keep their word, and contractions are expanded.
- **Negation is kept:** `not`, `no`, `never`, `nor` and `cannot` are removed from the stop-word list, so "good" and "not good" do not look the same to the model.
- **One preprocessing function** shared by training and the API, so both always see text cleaned in the same way.
- **Single and batch prediction** with input validation.
- **API-key authentication** on the prediction endpoints.
- **Health endpoint** and interactive documentation at `/docs`.
- **Docker support:** the NLTK data is included in the image and the container runs as a non-root user.

---

## 3. Architecture

```mermaid
flowchart LR
    C[Client] -- "POST /predict + x-api-key" --> K{API key valid?}
    K -- no --> E403[401 / 403]
    K -- yes --> V{Valid tweet?}
    V -- no --> E422[422]
    V -- yes --> P[Preprocessing]
    P --> T[TF-IDF vectorizer]
    T --> M[SVM classifier]
    M --> R["JSON: text + sentiment"]
```

Training and serving are separate:

```mermaid
flowchart LR
    D[(data)] --> TR[train.py] --> A[(artifacts)] --> I[src/inference.py] --> API[src/main.py]
    PP[src/preprocessing.py] -.-> TR
    PP -.-> I
```

---

## 4. Dataset

The project uses the manually labelled test file of [Sentiment140](http://help.sentiment140.com/home), `testdata.manual.2009.06.14.csv`: **498 English tweets**.

| Label | Sentiment | Tweets | Share |
|:---:|---|---:|---:|
| `4` | Positive | 182 | 36.5% |
| `0` | Negative | 177 | 35.5% |
| `2` | Neutral | 139 | 27.9% |

The file has no header row. Its six columns are `target`, `id`, `date`, `flags`, `user` and `text`. Only `target` and `text` are used.

The classes are close in size, so no oversampling was applied. Always predicting "Positive" would score about 37%, which is the baseline to beat.

> Go, A., Bhayani, R. and Huang, L. (2009). *Twitter Sentiment Classification using Distant Supervision.*

---

## 5. Text Preprocessing

All steps live in [`src/preprocessing.py`](src/preprocessing.py) and run in this order:

| # | Step | Example |
|:---:|---|---|
| 1 | Decode HTML entities | `&lt;3` → `<3` |
| 2 | Remove mentions | `@user` → removed |
| 3 | Keep the hashtag word | `#love` → `love` |
| 4 | Remove links | `http://t.co/x` → removed |
| 5 | Shorten repeated letters to two | `goooood` → `good` |
| 6 | Convert emoticons to words | `:(` → `Sad` |
| 7 | Expand contractions | `don't` → `do not` |
| 8 | Lowercase | `Love` → `love` |
| 9 | Keep only letters, digits and `! ? . ,` | `wow*` → `wow` |
| 10 | Normalise whitespace | |
| 11 | Tokenize (NLTK) | `2 dogs!` → `2`, `dogs`, `!` |
| 12 | Lemmatize (WordNet) | `dogs` → `dog` |

**The order matters.** Links are removed before emoticons because `http://` contains `:/`, which would become "Confused". Emoticons are converted before lowercasing because `:D` would become `:d` and no longer match.

**Full example**

```text
@bob I dont like this :( #sad http://t.co/x   →   i do not like this sad sad
```

---

## 6. Feature Extraction Experiments

The notebook compares five text representations. Each one feeds the same classifier: `SVC(kernel="rbf", C=0.98, gamma="scale")`.

| Method | Features | Train accuracy | Test accuracy |
|---|---|---:|---:|
| **TF-IDF** (selected) | 397 words | 0.97 | **0.76** |
| Bag of Words | 397 words | 0.93 | 0.71 |
| GloVe-Twitter, averaged | 25 | 0.71 | 0.70 |
| GloVe (spaCy), averaged | 300 | 0.76 | 0.62 |
| Word2Vec trained from scratch, averaged | 300 | 0.50 | 0.35 |

- **TF-IDF** scored highest on this split. With so little data, single words such as "love" and "hate" carry most of the signal.
- **Averaged embeddings** blur those strong words together with the rest of the tweet.
- **Word2Vec from scratch** performs at about the baseline, because 398 tweets are too few to learn word meanings.
- **`gamma="scale"` matters:** a fixed `gamma=0.15` lowered the TF-IDF test accuracy to 0.69, because TF-IDF values are much smaller than word counts.

The data is split 80/20 with stratification (398 train, 100 test) **before** any vectorizer is fitted, so the test tweets do not influence the vocabulary.

---

## 7. Model Performance

Results of the saved model on the 100 held-out tweets:

| Class | Precision | Recall | F1 | Tweets |
|---|---:|---:|---:|---:|
| Negative | 0.84 | 0.77 | 0.81 | 35 |
| Neutral | 0.83 | 0.54 | 0.65 | 28 |
| Positive | 0.68 | 0.92 | 0.78 | 37 |
| **Macro average** | **0.79** | **0.74** | **0.75** | 100 |

**Accuracy: 0.76**

|  | Predicted negative | Predicted neutral | Predicted positive |
|---|---:|---:|---:|
| **Actual negative** | **27** | 2 | 6 |
| **Actual neutral** | 3 | **15** | 10 |
| **Actual positive** | 2 | 1 | **34** |

**How to read this:** the model finds most positive tweets, but it leans towards "Positive" when unsure. 16 of its 24 mistakes are negative or neutral tweets labelled as positive. Neutral is the hardest class.

The gap between train (0.97) and test (0.76) accuracy shows overfitting. The test set is also small and was used to choose between the methods, so treat 0.76 as an estimate rather than a guarantee.

---

## 8. Project Structure

```text
Tweet-Sentiment-Analysis-API/
├── app.py                      # Starts the API server
├── train.py                    # Trains the model and saves the artifacts
├── requirements.txt
├── Dockerfile                  # Builds the API image
├── .dockerignore               # Files kept out of the image
├── .env.example                # Template for the environment variables
├── artifacts/
│   ├── svm_tfidf.pkl           # Trained SVM
│   └── tf_idf_vectorizer.pkl   # Fitted TF-IDF vectorizer
├── data/
│   └── testdata.manual.2009.06.14.csv
├── cleaned_dataset.csv/        # Folder with the cleaned tweets exported by the notebook
├── notebook/
│   └── notebook.ipynb          # Exploration and experiments
└── src/
    ├── config.py               # Settings and file paths
    ├── preprocessing.py        # Text cleaning
    ├── inference.py            # Loads the artifacts and predicts
    ├── request.py              # Input schemas and validation
    ├── response.py             # Output schemas
    └── main.py                 # API routes and authentication
```

---

## 9. Getting Started

**Requirement:** Python 3.11. To run the API without installing Python, go to [Docker](#11-docker).

**1. Clone the repository**

```bash
git clone https://github.com/muhammeedd1/Tweet-Sentiment-Analysis-API.git
cd Tweet-Sentiment-Analysis-API
```

**2. Create a virtual environment**

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

**3. Install the dependencies**

```bash
pip install -r requirements.txt
```

**4. Create the `.env` file**

```bash
# Windows
copy .env.example .env

# Linux / macOS
cp .env.example .env
```

Generate a key and set it as `API_KEY` in `.env`. Write the values without quotes or spaces around `=`, because Docker reads the same file:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

| Variable | Required | Default |
|---|:---:|---|
| `API_KEY` | Yes | – |
| `APP_NAME` | No | `Sentiment-Analysis` |
| `APP_VERSION` | No | `1.0.0` |

**5. Run the API**

```bash
python app.py
```

Open <http://127.0.0.1:8000/docs>, click **Authorize**, enter your key and try the endpoints. The required NLTK data is downloaded automatically on the first run, so an internet connection is needed.

---

## 10. API Reference

| Method | Endpoint | API key | Description |
|---|---|:---:|---|
| `GET` | `/health` | No | Service status |
| `POST` | `/predict` | Yes | Classify one tweet |
| `POST` | `/predict/batch` | Yes | Classify several tweets |

Send the key in the `x-api-key` header.

### `POST /predict`

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "x-api-key: YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"text": "I love this phone :)"}'
```

```json
{
  "text": "I love this phone :)",
  "sentiment": "Positive"
}
```

### `POST /predict/batch`

```json
{
  "texts": ["I love it", "I hate this :("]
}
```

```json
{
  "results": [
    {"text": "I love it", "sentiment": "Positive"},
    {"text": "I hate this :(", "sentiment": "Negative"}
  ]
}
```

### `GET /health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "app_version": "1.0.0"
}
```

### Input limits and errors

A tweet must be 1 to 280 characters and not blank. A batch accepts 1 to 280 tweets.

| Status | Meaning |
|:---:|---|
| `401` | The `x-api-key` header is missing |
| `403` | The API key is wrong |
| `422` | The input is invalid |
| `500` | The prediction failed. Details are written to the server log |

---

## 11. Docker

**Requirement:** [Docker](https://docs.docker.com/get-docker/) and a `.env` file, as described in [Getting Started](#9-getting-started) (step 4).

**1. Build the image**

```bash
docker build -t tweet-sentiment-api .
```

The first build takes a while because it downloads every library. Later builds reuse those layers unless `requirements.txt` changes.

**2. Run the container**

```bash
docker run --rm -p 8000:8000 --env-file .env tweet-sentiment-api
```

Open <http://127.0.0.1:8000/docs>. Press `Ctrl + C` to stop it.

| Part | Meaning |
|---|---|
| `--rm` | Deletes the container when it stops |
| `-p 8000:8000` | Connects port 8000 on your machine to port 8000 in the container |
| `--env-file .env` | Passes the API key at run time, so it is never stored in the image |

**What the image contains**

- Python 3.11 (slim) and the libraries in `requirements.txt`
- The NLTK data (`punkt_tab` and `wordnet`)
- `src/` and the two model files

The dataset, notebook, `train.py` and `.env` are not copied into it. The server listens on port 8000 by default, or on the `PORT` environment variable when a hosting platform sets one.

**Common errors**

| Error | Fix |
|---|---|
| `variable 'APP_NAME ' contains whitespaces` | Remove the spaces around `=` in `.env` |
| `port is already allocated` | Stop the other program on port 8000, or use `-p 8001:8000` |
| `403` with the correct key | Remove the quotes around the key in `.env` |

---

## 12. Retraining the Model

```bash
python train.py
```

The script loads the raw data, cleans it, splits it, fits the vectorizer and the SVM, prints the evaluation, and overwrites both files in `artifacts/`. Restart the API afterwards to load the new model. If you use Docker, build the image again, because the model files are copied into it.

To run the notebook, also download the spaCy model it uses:

```bash
python -m spacy download en_core_web_md
```

---

## 13. Design Decisions

| Decision | Reason |
|---|---|
| Split before vectorizing | Fitting on all the data would leak test vocabulary into training |
| Custom stop-word list | The default list removes `not` and `no`, which flips the meaning of a tweet |
| Shared `preprocess()` function | A model only works on text cleaned the way it was during training |
| Model loaded once at startup | Reading the files on every request would slow the API down |
| Vectorizer saved with the model | New tweets must be mapped to the same 397 features |
| Secrets in `.env` | The API key never reaches the repository or the Docker image |

---

## 14. Limitations and Next Steps

**Current limitations**

- The vocabulary has only 397 words. A tweet such as "The service was terrible and the food was bad" was classified as Positive because "terrible" is not in it.
- Words are counted separately, so "not bad" is read as "not" and "bad" and classified as Negative.
- Sarcasm is not detected.
- The tweets are in English and date from 2009.
- A tweet with no known words, including text in another language, is returned as Neutral.
- Times such as `10:00` contain `:0`, which is read as an emoticon.

**Next steps**

- [ ] Train on more labelled data
- [ ] Add word pairs with `ngram_range=(1, 2)`
- [ ] Use cross-validation to compare and tune the models
- [ ] Return a confidence score
- [ ] Add automated tests
- [ ] Move the notebook libraries out of `requirements.txt` for a smaller Docker image
- [ ] Compare with a pretrained transformer

---

## 15. Author

**Muhammed Hussien**, AI student at the College of Artificial Intelligence, Menoufia University

[GitHub](https://github.com/muhammeedd1) · [LinkedIn](https://www.linkedin.com/in/muhammed-hussien-a0a426333)
