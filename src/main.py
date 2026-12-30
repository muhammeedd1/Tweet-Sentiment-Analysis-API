import logging

from fastapi import FastAPI , HTTPException , Depends , status
from fastapi.security import APIKeyHeader

from src.config import settings
from src.inference import sentiment_classifier
from src.request import TweetRequest , BatchTweetsRequest
from src.response import TweetResponse , BatchTweetsResponse , HealthResponse , ErrorResponse


logging.basicConfig(level="INFO")
logger = logging.getLogger("sentiment_api")


app = FastAPI(title=settings.APP_NAME , version=settings.APP_VERSION)

api_key_header = APIKeyHeader(name="x-api-key")

def verify_api_key(api_key : str = Depends(api_key_header)) :

    if api_key != settings.API_KEY :
        raise HTTPException(
            status_code= status.HTTP_403_FORBIDDEN ,
            detail="You are not authorized to use this API" ,
        )

@app.get("/health" , response_model=HealthResponse , tags=["Meta"]) 
def health() :
   
   return HealthResponse(
       status = "ok" ,
       model_loaded = sentiment_classifier.model is not None ,
       app_version = settings.APP_VERSION ,
        )

@app.post(
    "/predict" ,
    response_model=TweetResponse ,
    responses={403 : {"model" : ErrorResponse} , 500 : {"model" : ErrorResponse}} ,
    dependencies=[Depends(verify_api_key)] ,
    tags=["Sentiment"] ,
)
def predict(payload : TweetRequest) :

    try :
        return sentiment_classifier.predict(payload.text)

    except Exception :
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500 , detail="Failed to analyze the tweet.")


@app.post(
    "/predict/batch" ,
    response_model=BatchTweetsResponse ,
    responses={403 : {"model" : ErrorResponse} , 500 : {"model" : ErrorResponse}} ,
    dependencies=[Depends(verify_api_key)] ,
    tags=["Sentiment"] ,
)
def predict_batch(payload : BatchTweetsRequest) :

    try :
        results = [sentiment_classifier.predict(text) for text in payload.texts]
        return {"results" : results}

    except Exception :
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500 , detail="Failed to analyze the tweets.")