import requests

BASE_URL = "http://localhost:8000"


# Test 1. Check API health
def test_api_health():

    response = requests.get(f"{BASE_URL}/health", timeout=10)

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


# Test 2. Check emotion prediction
def test_prediction():

    data = {
        "text": "I feel so happy today"
    }

    response = requests.post(
        f"{BASE_URL}/predict",
        json=data,
        timeout=30
    )

    assert response.status_code == 200
    assert response.json()["predicted_emotion"] == "joy"


# Test 3. Check confidence score
def test_confidence():

    data = {
        "text": "I am feeling very sad"
    }

    response = requests.post(
        f"{BASE_URL}/predict",
        json=data,
        timeout=30
    )

    assert response.status_code == 200

    confidence = response.json()["confidence"]

    assert 0 <= confidence <= 1


# Test 4. Check empty input
def test_empty_input():

    data = {
        "text": ""
    }

    response = requests.post(
        f"{BASE_URL}/predict",
        json=data,
        timeout=10
    )

    assert response.status_code == 422


# Test 5. Check valid emotion labels
def test_emotion_labels():

    emotions = [
        "sadness", "joy", "love",
        "anger", "fear", "surprise"
    ]

    data = {
        "text": "I am scared of darkness"
    }

    response = requests.post(
        f"{BASE_URL}/predict",
        json=data,
        timeout=30
    )

    assert response.status_code == 200

    assert response.json()["predicted_emotion"] in emotions