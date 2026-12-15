from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles  
import json
from contextlib import asynccontextmanager  
import re
import mlflow
import mlflow.keras
import dagshub
import tensorflow as tf
import dagshub
from tensorflow.keras.layers import TextVectorization
from pydantic import BaseModel  , Field
from fastapi.middleware.cors import CORSMiddleware 
from fastapi.responses import FileResponse



""""
1 We are going to make constants like :

A. Model ka path 
B. Tokenizer ka path 
C.Max sequence Length 
D. Emotion labels
E. Emotion emojis  
"""

# Connect DagsHub
dagshub.init(
    repo_owner="prasadshinde-2005",
    repo_name="End-to-End-text-emotion-detection",
    mlflow=True
)

client = mlflow.MlflowClient()

MODEL_NAME = "EmotionDetectionColab"


# Get champion model
champion = client.get_model_version_by_alias(
    MODEL_NAME, "champion"
)

print("Champion version:", champion.version)



# Download matching preprocessing file
path = client.download_artifacts(
    champion.run_id,
    "preprocessing/emotion_preprocessing.json"
)


# Load vocabulary and labels
with open(path, "r", encoding="utf-8") as file:
    config = json.load(file)

label_names = config["label_names"]

# Emotion emojis
EMOJIS = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😡",
    "fear": "😨",
    "surprise": "😲"
}
""" Preprocessing upcomming text
A. convert all text into in lowercase 
B. Remove apostrophes
C. rmeove punctuation
D. Remove extra spaces 
"""
def preprocess_text(text: str)->str:
    text = text.lower()
    text = re.sub(r"'" , "" , text)
    text = re.sub(r"[^a-z0-9\s]" ," " , text)
    text = re.sub(r"\s+" , " " , text).strip()

    return text 

"""
3 . Request respose schemas
A. text in input --> input kesa hoga 
B. Prediction response --> Output kya dikhana he 
C. Health response(server ki helth check karte he)
"""
class TextInput(BaseModel):
    text :str = Field(
        ... , 
        min_length = 1 , 
        max_length = 2000 ,
        description ="The sentence to analyze",
        json_schema_extra={"example": "I feel so happy Today"}
    )

class PredictionResponse(BaseModel):
    text: str 
    predicted_emotion: str 
    confidence: float 
    emoji: str

class HelthResponse(BaseModel):
    status: str 
    model_loaded: bool 


"""
4. Model loadding and lifeSpan Managment
 load the model and tokenizer once the server start up 
"""    
dl_model ={}
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading model and Tokenizer ...")

    # laod Model 
    dl_model["model"] = mlflow.keras.load_model(
        f"models:/{MODEL_NAME}/{champion.version}"
    )

   
   # Make Tokenizer  
    dl_model["vectorizer"] = TextVectorization(
        max_tokens=10000,
        standardize="lower_and_strip_punctuation",
        output_mode="int",
        output_sequence_length=config["max_length"],
        vocabulary=config["vocabulary"]
    )

    print("Models loaded successfully...")

    yield # model wait for new request 

    dl_model.clear()


""""
5. Mount static files to the fastAPI app 
A. enable cros to allow requests from different origin  
"""
app = FastAPI(title = "Emotion Detection API" , lifespan = lifespan)

app.add_middleware(
    CORSMiddleware ,
    allow_origins = ["*"],
    allow_credentials = True ,
    allow_methods =["*"],
    allow_headers = ["*"]
)

app.mount("/static" , StaticFiles(directory ="static"), name = "static")


""" 
6. API endpoints
A. Server UI at homepage ("/")
B. Helth check Endpoint ('/health')
C. Predict Emotion Endpoint ('/predict')
"""

# A. Server UI at homepage ("/")
@app.get("/", include_in_schema = False)
def server_ui():
    return FileResponse("static/index.html") 

# B. Helth check Endpoint ('/health')
@app.get("/health" , response_model = HelthResponse)
def health_check():
    return HelthResponse(status = "Server is running" , model_loaded = bool(dl_model))

# C. Predict Emotion Endpoint ('/predict')
@app.post("/predict" , response_model = PredictionResponse)
def predict_emotions(text_input: TextInput):
    # 1. cleans the input sentences 
    Bigru_model = dl_model.get("model")
    Tokenizer = dl_model.get("vectorizer")

    if Bigru_model is None or Tokenizer is None:
        raise HTTPException(status_code = 503 , detail = "Model not loaded yet , please try again later")

    cleaned_text = preprocess_text(text_input.text)

    # 2. converts the words into integer using tokenizer 
    x_new = Tokenizer(tf.constant([cleaned_text])).numpy()
 
    # 4. do prediction using bigru model 
    scores = Bigru_model.predict(x_new, verbose=0)[0]

    idx = int(scores.argmax())
    emotion = label_names[idx]
    emoji = EMOJIS.get(emotion, "🤔")

    return PredictionResponse(
        text=text_input.text,
        predicted_emotion=emotion,
        emoji = emoji ,
        confidence=float(scores[idx]),
    )