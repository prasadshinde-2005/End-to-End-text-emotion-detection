import json
import mlflow
import mlflow.keras
import dagshub
import tensorflow as tf

from tensorflow.keras.layers import TextVectorization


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


# Load model
model = mlflow.keras.load_model(
    f"models:/{MODEL_NAME}/{champion.version}"
)


# Download matching preprocessing file
path = client.download_artifacts(
    champion.run_id,
    "preprocessing/emotion_preprocessing.json"
)


# Load vocabulary and labels
with open(path, "r", encoding="utf-8") as file:
    config = json.load(file)

label_names = config["label_names"]


# Create vectorizer
vectorizer = TextVectorization(
    max_tokens=10000,
    standardize="lower_and_strip_punctuation",
    output_mode="int",
    output_sequence_length=config["max_length"],
    vocabulary=config["vocabulary"]
)


# Predict new sentences
while True:

    sentence = input("Enter a sentence: ").strip()

    if sentence.lower() == "quit":
        break

    if not sentence:
        continue

    x_new = vectorizer(tf.constant([sentence])).numpy()

    if x_new.max() <= 1:
        print("No recognizable words found.")
        continue

    scores = model.predict(x_new, verbose=0)[0]

    emotion_id = scores.argmax()

    print("Emotion:", label_names[emotion_id])

    print(f"Confidence: {scores[emotion_id]:.2%}")