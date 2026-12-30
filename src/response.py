from typing import Literal
from pydantic import BaseModel


class TweetResponse(BaseModel) :
    text : str
    sentiment : Literal["Negative" , "Neutral" , "Positive"]


class BatchTweetsResponse(BaseModel) :
    results : list[TweetResponse]


class HealthResponse(BaseModel) :
    status : str
    model_loaded : bool
    app_version : str

class ErrorResponse(BaseModel) :
    detail : str
