import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer , ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score , classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from src.config import settings , BASE_DIR
from src.preprocessing import preprocess

DATA_PATH = BASE_DIR / "data" / "testdata.manual.2009.06.14.csv"

def load_data() -> pd.DataFrame :

    df = pd.read_csv(DATA_PATH , 
                     encoding='ISO-8859-1',
                     names=['target', 'id', 'date', 'flags', 'user', 'text'])

    return df[["target" , "text"]].copy()

def create_vectorizer() -> TfidfVectorizer:

    keep = {"not", "no", "never", "nor", "cannot"}
    my_stop_words = list(ENGLISH_STOP_WORDS - keep)

    return TfidfVectorizer(max_df=0.9 , min_df=2 , max_features=None , stop_words=my_stop_words)

def train_model(x_train , y_train) -> SVC :

     model = SVC(kernel="rbf" , gamma="scale" , C=0.98 , random_state=42)
     model.fit(x_train , y_train)

     return model

def evaluate_model(model , x_train , y_train , x_test , y_test) :

    test_pred = model.predict(x_test)   

    print("Train Accuracy" , round(accuracy_score(y_train , model.predict(x_train)) , 2))
    print("Test Accuracy" , round(accuracy_score(y_test , test_pred) , 2))
    print(classification_report(y_test , test_pred , target_names=["Negative" , "Neutral" , "Positive"]))


def save_artifacts(vectorizer , model) :

    settings.MODEL_PATH.parent.mkdir(exist_ok=True)

    joblib.dump(vectorizer , settings.TF_IDF_VECTORIZER)
    joblib.dump(model , settings.MODEL_PATH)


def main() -> None :

    data = load_data()
    data["text"] = data["text"].apply(preprocess)

    text_train , text_test , y_train , y_test = train_test_split(
        data["text"] , data["target"] ,
        test_size=0.2 , stratify=data["target"] , random_state=15 ,
    )

    vectorizer = create_vectorizer()
    x_train = vectorizer.fit_transform(text_train).toarray()
    x_test = vectorizer.transform(text_test).toarray()

    model = train_model(x_train , y_train)
    evaluate_model(model , x_train , y_train , x_test , y_test)
    save_artifacts(vectorizer , model)

    print("Done, artifacts saved.")


if __name__ == "__main__" :
    main()