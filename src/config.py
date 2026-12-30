from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings) : 

    APP_NAME : str = "Sentiment-Analysis"
    APP_VERSION : str = "1.0.0"

    API_KEY : str 

    MODEL_PATH : Path = BASE_DIR / "artifacts" / "svm_tfidf.pkl"
    TF_IDF_VECTORIZER : Path = BASE_DIR / "artifacts" / "tf_idf_vectorizer.pkl"
    
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

settings = Settings()