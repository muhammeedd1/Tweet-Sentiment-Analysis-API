import re
import html
import nltk
import contractions
from nltk import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download("punkt_tab" , quiet=True)
nltk.download("wordnet" , quiet=True)

lemmatizer = WordNetLemmatizer()

emoticon_meanings = {
    ":)": "Happy",
    ":(": "Sad",
    ":D": "Very Happy",
    ":|": "Neutral",
    ":O": "Surprised",
    "<3": "Love",
    ";)": "Wink",
    ":P": "Playful",
    ":/": "Confused",
    ":*": "Kiss",
    ":')": "Touched",
    "XD": "Laughing",
    ":3": "Cute",
    ">:(": "Angry",
    ":-O": "Shocked",
    ":|]": "Robot",
    ":>": "Sly",
    "^_^": "Happy",
    "O_o": "Confused",
    ":-|": "Straight Face",
    ":X": "Silent",
    "B-)": "Cool",
    "<(‘.'<)": "Dance",
    "(-_-)": "Bored",
    "(>_<)": "Upset",
    "(¬‿¬)": "Sarcastic",
    "(o_o)": "Surprised",
    "(o.O)": "Shocked",
    ":0": "Shocked",
    ":*(": "Crying",
    ":v": "Pac-Man",
    "(^_^)v": "Double Victory",
    ":-D": "Big Grin",
    ":-*": "Blowing a Kiss",
    ":^)": "Nosey",
    ":-((" : "Very Sad",
    ":-(": "Frowning",  
    "=(": "Sad",
    ":-)": "Happy",
    "=)": "Happy",
    "=D": "Very Happy",
    "=/": "Unhappy",
    ";(": "Sad",
    ";P": "Playful",
}

def remove_pattern(input_text : str , pattern : str) :


    input_text = re.sub(pattern , " " , input_text)
    return input_text

def remove_excessive_repeated_characters(input_string : str , max_repeats = 2) :

    pattern = f"([a-zA-Z])\\1{{{max_repeats},}}"

    cleaned_text = re.sub(pattern, r"\1" * max_repeats, input_string)

    return cleaned_text

def convert_emoticon(text: str) -> str:
    for emoticon in sorted(emoticon_meanings, key=len, reverse=True):
        meaning = emoticon_meanings[emoticon]
        text = text.replace(emoticon, f" {meaning} ")

    return " ".join(text.split())

def clean_text(text : str) -> str :

    text = html.unescape(text)
    text = remove_pattern(text , r"@[\w]*")
    text = re.sub(r"#(\w+)" , r"\1" , text)
    text = remove_pattern(text , r"https?://\S+|www\.\S+")
    text = remove_excessive_repeated_characters(text)
    text = convert_emoticon(text)
    text = contractions.fix(text)
    text = text.lower()
    text = remove_pattern(text , r"[^a-zA-Z0-9\s!?.,]")
    text = " ".join(text.split())

    return text

def preprocess(text : str) -> str :

    cleaned = clean_text(text)
    tokens = word_tokenize(cleaned)
    lemmas = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(lemmas)

