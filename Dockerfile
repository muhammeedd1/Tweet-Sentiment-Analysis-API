FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NLTK_DATA=/usr/local/share/nltk_data

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt \
    && python -m nltk.downloader -d /usr/local/share/nltk_data punkt_tab wordnet

COPY src/ ./src/
COPY artifacts/svm_tfidf.pkl artifacts/tf_idf_vectorizer.pkl ./artifacts/

RUN useradd --create-home appuser \
    && chown -R appuser:appuser /app /usr/local/share/nltk_data

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-8000}"]