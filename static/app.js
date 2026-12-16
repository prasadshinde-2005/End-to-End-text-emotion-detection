// 1. Access HTML elements

const inputText = document.getElementById("inputText");
const analyzeBtn = document.getElementById("analyzeBtn");
const counter = document.getElementById("counter");

const emotionName = document.getElementById("emotionName");
const confidenceText = document.getElementById("confidenceText");

const resultCard = document.getElementById("resultCard");
const face = document.getElementById("face");

const progressBar = document.getElementById("progressBar");
const progressFill = document.getElementById("progressFill");

const errorMessage = document.getElementById("errorMessage");

const popup = document.getElementById("popup");
const popupTitle = document.getElementById("popupTitle");
const popupContent = document.getElementById("popupContent");

let predictionHistory = [];


// 2. Emotion colours and facial expressions

const emotionStyles = {

    joy: {
        color: "#ffd470",
        dark: "#dc8525",
        light: "#fff3d6",
        face: "M19 34 Q25 23 31 34 M49 34 Q55 23 61 34 M24 46 Q40 71 56 46 Z"
    },

    sadness: {
        color: "#8dc5ff",
        dark: "#437bd9",
        light: "#e3f1ff",
        face: "M20 36 L30 30 M50 30 L60 36 M28 57 Q40 43 52 57"
    },

    love: {
        color: "#ff9bc5",
        dark: "#d94886",
        light: "#ffe7f0",
        face: "M24 41 C-1 23 24 18 24 28 C24 18 49 23 24 41 M56 41 C31 23 56 18 56 28 C56 18 81 23 56 41 M30 49 Q40 62 50 49"
    },

    anger: {
        color: "#ff947d",
        dark: "#d54e40",
        light: "#ffe6de",
        face: "M18 26 L31 33 M49 33 L62 26 M27 37 V39 M53 37 V39 M29 55 Q40 46 51 55"
    },

    fear: {
        color: "#bea3ff",
        dark: "#7c4fd2",
        light: "#f0e8ff",
        face: "M18 27 L29 22 M51 22 L62 27 M26 33 V38 M54 33 V38 M29 56 Q31 41 40 44 Q49 41 51 56 Z"
    },

    surprise: {
        color: "#81dfc6",
        dark: "#169d91",
        light: "#dbf9f4",
        face: "M24 27 V33 M56 27 V33 M40 42 A8 10 0 1 0 40.01 42"
    }
};


// 3. Check FastAPI server health

async function checkHealth() {

    const statusDot = document.getElementById("statusDot");
    const statusText = document.getElementById("statusText");

    try {

        const response = await fetch("/health");

        const data = await response.json();

        if (response.ok && data.model_loaded) {

            statusDot.style.background = "#20b383";
            statusText.textContent = "Model online";

        } else {

            statusDot.style.background = "orange";
            statusText.textContent = "Model loading";
        }

    } catch (error) {

        statusDot.style.background = "red";
        statusText.textContent = "Server offline";
    }
}

checkHealth();

setInterval(checkHealth, 30000);


// 4. Character counter

inputText.addEventListener("input", function () {

    counter.textContent = inputText.value.length + " / 2000";

    errorMessage.textContent = "";

    resetResult();
});


// 5. Example sentences

const examples = {

    joy: "I am so excited about my first job!",

    sadness: "I miss my best friend and feel so lonely.",

    love: "I feel so loved and cared for.",

    anger: "I am furious about what happened.",

    fear: "My hands are shaking and I feel terrified.",

    surprise: "I was shocked by the unexpected news!"
};


function setExample(emotion) {

    if (analyzeBtn.disabled) return;

    inputText.value = examples[emotion];

    counter.textContent = inputText.value.length + " / 2000";

    errorMessage.textContent = "";

    resetResult();

    inputText.focus();
}


// 6. Send text to FastAPI for prediction

async function predictEmotion() {

    if (analyzeBtn.disabled) return;

    const sentence = inputText.value.trim();

    // Validate user input

    if (!sentence || !/[a-zA-Z]/.test(sentence)) {

        errorMessage.textContent =
            "Please enter a valid English sentence.";

        return;
    }

    // Loading state

    analyzeBtn.disabled = true;
    inputText.readOnly = true;

    analyzeBtn.textContent = "Analyzing...";

    errorMessage.textContent = "";

    emotionName.textContent = "Analyzing...";

    confidenceText.textContent =
        "Reading your sentence.";

    progressBar.style.display = "none";

    try {

        // Send POST request to FastAPI

        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                text: sentence
            })
        });


        // Convert response into JavaScript object

        const data = await response.json();


        // Handle API errors

        if (!response.ok) {

            throw new Error(
                typeof data.detail === "string"
                    ? data.detail
                    : "Prediction failed."
            );
        }


        // Extract model output

        const emotion = data.predicted_emotion;

        const confidence = data.confidence * 100;


        // Display prediction

        displayResult(emotion, confidence);


        // Save prediction in history

        predictionHistory.unshift({

            text: sentence,

            emotion: emotion,

            confidence: confidence.toFixed(2)
        });

        // Keep last 10 predictions

        if (predictionHistory.length > 10) {

            predictionHistory.pop();
        }

    } catch (error) {

        resetResult();

        errorMessage.textContent = error.message;

        checkHealth();

    } finally {

        analyzeBtn.disabled = false;

        inputText.readOnly = false;

        analyzeBtn.textContent = "Analyze text →";
    }
}


// 7. Display prediction

function displayResult(emotion, confidence) {

    const style = emotionStyles[emotion];

    if (!style || !Number.isFinite(confidence)) {

        throw new Error("Unexpected model response.");
    }


    // Change emotion character colour

    resultCard.style.setProperty(
        "--orb-color",
        style.color
    );

    resultCard.style.setProperty(
        "--orb-dark",
        style.dark
    );

    resultCard.style.setProperty(
        "--orb-light",
        style.light
    );


    // Change facial expression

    face.setAttribute("d", style.face);


    // Capitalize emotion name

    emotionName.textContent =
        emotion.charAt(0).toUpperCase() + emotion.slice(1);


    // Display confidence

    confidenceText.textContent =
        confidence.toFixed(2) + "% model confidence";


    // Animate confidence bar

    progressBar.style.display = "block";

    progressFill.style.width = "0%";

    requestAnimationFrame(() => {

        requestAnimationFrame(() => {

            progressFill.style.width = confidence + "%";

        });
    });


    // Scroll to result on mobile

    if (window.innerWidth <= 768) {

        resultCard.scrollIntoView({
            behavior: "smooth",
            block: "nearest"
        });
    }
}


// 8. Reset result

function resetResult() {

    emotionName.textContent = "Ready when you are";

    confidenceText.textContent =
        "Your result will appear here.";

    progressBar.style.display = "none";

    progressFill.style.width = "0%";

    resultCard.style.removeProperty("--orb-color");

    resultCard.style.removeProperty("--orb-dark");

    resultCard.style.removeProperty("--orb-light");

    face.setAttribute(
        "d",
        "M16 33 Q22 41 29 33 M51 33 Q58 41 64 33 M31 47 Q40 57 49 47"
    );
}


// 9. Clear input text

function clearText() {

    if (analyzeBtn.disabled) return;

    inputText.value = "";

    counter.textContent = "0 / 2000";

    errorMessage.textContent = "";

    resetResult();

    inputText.focus();
}


// 10. Prediction history

function showHistory() {

    popupTitle.textContent = "Prediction History";

    popupContent.replaceChildren();

    if (predictionHistory.length === 0) {

        popupContent.textContent =
            "No predictions yet.";

    } else {

        predictionHistory.forEach(function (item) {

            const historyItem = document.createElement("div");

            historyItem.className = "history-item";

            const sentence = document.createElement("p");

            sentence.textContent = item.text;

            const result = document.createElement("span");

            result.textContent =
                item.emotion + " | " + item.confidence + "%";

            historyItem.append(sentence, result);

            popupContent.appendChild(historyItem);
        });
    }

    popup.showModal();
}


// 11. How it works popup

function showInfo() {

    popupTitle.textContent = "How it works";

    popupContent.textContent = `
        Enter an English sentence and click Analyze text.
        Your sentence is processed using TextVectorization
        and passed to a Bidirectional GRU model.

        The model predicts one of six emotions —
        joy, sadness, love, anger, fear or surprise.

        Confidence represents the model's score for its
        predicted emotion. Predictions can be incorrect.
    `;

    popup.showModal();
}


function closePopup() {

    popup.close();
}


// 12. Keyboard shortcut

inputText.addEventListener("keydown", function (event) {

    if (event.ctrlKey && event.key === "Enter") {

        event.preventDefault();

        predictEmotion();
    }
});