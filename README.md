# End-to-End Text Emotion Detection

A deep learning-based NLP application that classifies English text into six emotions using a Bidirectional GRU (BiGRU) model. The project implements the complete MLOps lifecycle, from data collection and model training to experiment tracking, model versioning, API serving, automated testing and cloud deployment.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-945DD6?logo=dvc&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)
![Render](https://img.shields.io/badge/Render-000000?logo=render&logoColor=white)

## Overview

The goal of this project is not only to build an accurate emotion classification model, but also to demonstrate how a machine learning solution can be developed, versioned, tested and deployed as a real-world application.

The application accepts text and returns the predicted emotion, an emoji and the model's confidence score.

| Emotion | Example |
|---|---|
| 😢 Sadness | I feel lonely today. |
| 😄 Joy | I am so happy about this! |
| ❤️ Love | I truly care about you. |
| 😡 Anger | I am frustrated with what happened. |
| 😨 Fear | I am scared of what might happen. |
| 😲 Surprise | I did not expect that at all! |

## Model Performance

Reported performance on the held-out test set:

| Metric | Result |
|---|---:|
| Test accuracy | **92.0%** |
| Test macro F1-score | **0.879** |
| Test samples | 2,000 |
| Emotion classes | 6 |

Macro F1 is important for this task because it gives equal weight to all six emotion classes, including less frequent emotions. Validation macro F1 is used separately for model promotion.

## System Architecture

```mermaid
flowchart TD
    A["Hugging Face: dair-ai/emotion"] --> B["Data collection / AWS S3"]
    B --> C["Preprocessing / TextVectorization"]
    C --> D["Train BiGRU with TensorFlow and Keras"]
    D --> E["Model evaluation"]
    E --> F["MLflow tracking on DagsHub"]
    F --> G["Model registry: champion"]
    C -. "Version data and artifacts" .-> H["DVC + AWS S3"]
    G --> I["FastAPI inference service"]
    J["GitHub Actions: data, model and API tests"] --> K["Build and push Docker image"]
    K --> L["Docker Hub"]
    L --> M["Render deployment"]
    I --> M
    M --> N["Web interface / REST API"]
    O["Registered vocabulary and label mapping"] --> I
    G --> O
```

## Dataset

- **Source:** [dair-ai/emotion on Hugging Face](https://huggingface.co/datasets/dair-ai/emotion)
- **Task:** Multi-class text emotion classification
- **Total samples:** 20,000
- **Input:** English text
- **Output:** One of six emotion labels

| Split | Samples |
|---|---:|
| Training | 16,000 |
| Validation | 2,000 |
| Test | 2,000 |

## Deep Learning Model

The model uses a Bidirectional Gated Recurrent Unit (BiGRU) network to learn contextual information from both directions of a text sequence.

```text
Raw text
   ↓
TextVectorization (saved training vocabulary)
   ↓
Embedding layer
   ↓
Bidirectional GRU layers
   ↓
Dropout and dense layers
   ↓
Softmax (6 emotion classes)
```

- Vocabulary limit: 10,000 tokens
- Maximum sequence length: 66 tokens
- Early stopping and dropout to reduce overfitting
- Multi-class classification with softmax output

The original vocabulary, sequence length and label order are saved as preprocessing metadata. Inference restores these settings rather than learning a new vocabulary from user input, ensuring consistency between training and serving.

## MLOps Workflow

| Stage | Implementation |
|---|---|
| Data collection | Hugging Face datasets and AWS S3 |
| Data versioning | DVC with an S3-backed remote |
| Data preprocessing | Python, TensorFlow TextVectorization |
| Model training | TensorFlow / Keras, BiGRU, Google Colab |
| Model evaluation | Accuracy, macro/weighted F1, classification report and confusion matrix |
| Experiment tracking | MLflow on DagsHub |
| Model registry | Registered model `EmotionDetectionColab` with a `champion` alias |
| API serving | FastAPI |
| Automated testing | Data, model and API tests |
| CI/CD | GitHub Actions |
| Container registry | Docker Hub |
| Deployment | Render |
| Frontend | HTML, CSS and JavaScript |

### Model registry and inference

1. Evaluate the candidate model on the validation and test splits.
2. Log metrics, parameters, trained model and preprocessing artifacts to MLflow.
3. Register a new model version in DagsHub.
4. Promote the candidate to `champion` only if its validation macro F1 improves over the existing champion.
5. Resolve the champion version during API startup and retrieve its matching preprocessing artifact from the same MLflow run.
6. Load the resources into memory and serve predictions without downloading the model for each request.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/prasadshinde-2005/End-to-End-text-emotion-detection.git
cd End-to-End-text-emotion-detection
```

### 2. Install dependencies

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

### 3. Configure credentials

Configure a DagsHub token for model registry access:

```bash
# Linux / macOS
export DAGSHUB_USER_TOKEN="your_dagshub_token"
```

```powershell
# Windows PowerShell
$env:DAGSHUB_USER_TOKEN = "your_dagshub_token"
```

For data or pipeline reproduction, configure authorized AWS credentials for the DVC S3 remote, then restore the versioned artifacts:

```bash
dvc pull
```

Never commit access tokens or AWS credentials to GitHub.

### 4. Run the FastAPI application

```bash
python -m uvicorn emotion_api:app --host 0.0.0.0 --port 8000
```

- Web application: http://localhost:8000
- Swagger documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

The API initializes its model in the background. Wait until the health response reports `"model_loaded": true` before requesting a prediction. If the registry is private, valid DagsHub credentials are required.

### 5. Run inference from the terminal

```bash
# Use local trained artifacts (if available)
python src/prediction.py

# Load the registered champion
python src/prediction.py --champion
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web interface |
| GET | `/health` | Model readiness and loading status |
| POST | `/predict` | Predict emotion from input text |
| GET | `/docs` | Interactive OpenAPI documentation |

### Example request

```http
POST /predict
Content-Type: application/json
```

```json
{
  "text": "I feel so happy today!"
}
```

Illustrative response:

```json
{
  "text": "I feel so happy today!",
  "predicted_emotion": "joy",
  "emoji": "😄",
  "confidence": 0.98
}
```

The actual class and confidence are generated by the deployed model.

## Reproduce and Evaluate

Use the DVC pipeline to reproduce the stages defined in the repository:

```bash
dvc repro
```

Evaluate the Colab-trained model after restoring its artifacts:

```bash
python src/model_evaluation_colab.py
```

Optional: log evaluation results and compare a new model with the current champion:

```bash
python src/model_evaluation_colab.py --register
```

This registration command can change the champion model if the candidate performs better on the validation set.

## Docker and Deployment

Build and run the application locally:

```bash
docker build -t emotion-detection .
docker run --rm -p 8000:8000 -e DAGSHUB_USER_TOKEN emotion-detection
```

The deployment workflow uses GitHub Actions for automated checks and Docker image builds, Docker Hub for image storage, and Render for hosting.

```text
GitHub push
    ↓
GitHub Actions: data / model / API tests
    ↓
Docker build
    ↓
Push image to Docker Hub
    ↓
Deploy on Render
    ↓
FastAPI web application
```

For container deployment, configure the DagsHub token as a runtime secret and use the service's configured port. Cold starts may take longer while the registered model is downloaded and initialized.

## Limitations

- The model is trained on English-language text and predicts only one of six predefined emotions.
- Sarcasm, mixed emotions, unusual vocabulary and text from different domains can reduce accuracy.
- Softmax confidence is a model score, not a guarantee of correctness or a measure of a person's mental state.

## Developer

**Prasad Dnyaneshwar Shinde**

- [GitHub Profile](https://github.com/prasadshinde-2005)
- [Project Repository](https://github.com/prasadshinde-2005/End-to-End-text-emotion-detection)
- [DagsHub Project](https://dagshub.com/prasadshinde-2005/End-to-End-text-emotion-detection)

---

If you find this project useful, consider giving the repository a star.
