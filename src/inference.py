from pathlib import Path

import joblib

from src.config import settings
from src.preprocessing import preprocess

sentiment_mapping = {
    0 : "Negative" ,
    2 : "Neutral" ,
    4 : "Positive"
}

class  SentimentClassifier :

    def __init__(self , vectorizer_path : Path , model_path : Path) -> None :

        for path in (vectorizer_path,model_path) :
            if not path.is_file() :
                raise FileNotFoundError (f"Missing file: {path}. Did you run train.py first?")

        self.vectorizer = joblib.load(vectorizer_path) 
        self.model = joblib.load(model_path)

    def predict(self , text : str) -> dict :

        cleaned = preprocess(text)
        features = self.vectorizer.transform([cleaned]).toarray()
        prediction = self.model.predict(features)[0]

        return{
            "text" : text ,
            "sentiment" : sentiment_mapping[int(prediction)] , 
        }

sentiment_classifier = SentimentClassifier(
    vectorizer_path=settings.TF_IDF_VECTORIZER ,
    model_path=settings.MODEL_PATH ,
)