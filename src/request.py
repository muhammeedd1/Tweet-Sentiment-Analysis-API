from pydantic import BaseModel , field_validator , Field

class TweetRequest(BaseModel) :

    text : str = Field(
        min_length= 1 ,
        max_length= 280 ,
        description= "Tweet To Analysis"
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls , value : str) :

        if not value.strip() :
            raise ValueError("text must not be blank")
        
        return value

class BatchTweetsRequest(BaseModel) : 

    texts : list[str] = Field(
        min_length= 1 ,
        max_length=280 ,
        description= "list of tweets to analysis"

    )


    @field_validator("texts")
    @classmethod
    def validate_texts(cls , value : list[str]) :

        for text in value :

            if not text.strip() :
             raise ValueError("text must not be blank")

            if len(text) > 280 :
                 raise ValueError("Each tweet must be at most 280 characters.")

        return value
        