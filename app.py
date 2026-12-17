import os
import sys
import pickle
import numpy as np
import shap

from flask import Flask, request, jsonify
from flask_cors import CORS

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from lime.lime_text import LimeTextExplainer


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODULE_2 = os.path.join(BASE_DIR, "module_2")


MODEL_PATH = os.path.join(
    MODULE_2,
    "cyber_threat_bilstm_model.keras"
)

TOKENIZER_PATH = os.path.join(
    MODULE_2,
    "tokenizer.pkl"
)

LABEL_ENCODER_PATH = os.path.join(
    MODULE_2,
    "label_encoder.pkl"
)


THRESHOLD = 0.70


print("\n========================================")
print("   CYBER THREAT INTELLIGENCE API")
print("========================================")


print("\nLoading BiLSTM model...")

model = load_model(MODEL_PATH)

print("BiLSTM model loaded successfully!")


MAX_LEN = model.input_shape[1]

print("Model Input Length :", MAX_LEN)


print("\nLoading tokenizer...")

with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)

print("Tokenizer loaded successfully!")


print("\nLoading label encoder...")

with open(LABEL_ENCODER_PATH, "rb") as file:
    label_encoder = pickle.load(file)

print("Label encoder loaded successfully!")


print("\nCreating LIME explainer...")

lime_explainer = LimeTextExplainer(
    class_names=label_encoder.classes_.tolist()
)

print("LIME explainer ready!")


app = Flask(__name__)

CORS(app)


def predict_text(text):

    sequence = tokenizer.texts_to_sequences(
        [text]
    )

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LEN
    )

    prediction = model.predict(
        padded,
        verbose=0
    )

    predicted_class = np.argmax(
        prediction[0]
    )

    confidence = float(
        prediction[0][predicted_class]
    )

    threat = label_encoder.inverse_transform(
        [predicted_class]
    )[0]

    return (
        prediction,
        padded,
        threat,
        confidence,
        predicted_class
    )


def get_shap_explanation(
    text,
    padded,
    predicted_class
):

    token_positions = np.where(
        padded[0] != 0
    )[0]

    if len(token_positions) == 0:
        return []

    token_positions = token_positions[:10]

    token_ids = padded[0].copy()


    def prediction_function(mask_values):

        inputs = np.tile(
            token_ids,
            (len(mask_values), 1)
        )

        for row in range(
            len(mask_values)
        ):

            for col in range(
                len(token_positions)
            ):

                if mask_values[row][col] == 0:

                    inputs[
                        row,
                        token_positions[col]
                    ] = 0

        predictions = model.predict(
            inputs,
            verbose=0
        )

        return predictions[:, predicted_class]


    background = np.zeros(
        (1, len(token_positions))
    )

    original = np.ones(
        (1, len(token_positions))
    )


    explainer = shap.KernelExplainer(
        prediction_function,
        background
    )


    values = explainer.shap_values(
        original,
        nsamples=100
    )


    values = np.array(values)

    if values.ndim > 1:
        values = values.flatten()


    result = []


    for position in range(
        len(token_positions)
    ):

        token_position = token_positions[position]

        token_id = padded[
            0,
            token_position
        ]

        word = tokenizer.index_word.get(
            int(token_id),
            "unknown"
        )

        result.append({
            "word": word,
            "value": round(
                float(values[position]),
                6
            )
        })


    result.sort(
        key=lambda x: abs(x["value"]),
        reverse=True
    )


    return result


def get_lime_explanation(text):

    def predict_texts(texts):

        sequences = tokenizer.texts_to_sequences(
            texts
        )

        padded = pad_sequences(
            sequences,
            maxlen=MAX_LEN
        )

        return model.predict(
            padded,
            verbose=0
        )


    explanation = lime_explainer.explain_instance(
        text,
        predict_texts,
        num_features=10,
        num_samples=100
    )


    result = []


    for word, weight in explanation.as_list():

        result.append({
            "word": word,
            "value": round(
                float(weight),
                6
            )
        })


    return result


@app.route("/")
def home():

    return jsonify({
        "message":
        "Cyber Threat Intelligence API is running",
        "status": "success"
    })


@app.route(
    "/api/analyze",
    methods=["POST"]
)
def analyze():

    try:

        data = request.get_json()

        if not data:

            return jsonify({
                "error":
                "No input data provided"
            }), 400


        text = data.get(
            "text",
            ""
        )


        if not text.strip():

            return jsonify({
                "error":
                "Please enter threat intelligence text"
            }), 400


        print(
            "\nAnalyzing:",
            text
        )


        (
            prediction,
            padded,
            threat,
            confidence,
            predicted_class
        ) = predict_text(text)


        if confidence >= THRESHOLD:

            status = "THREAT DETECTED"
            level = "HIGH"
            action = "UPDATE THREAT PROFILE"

        else:

            status = "LOW CONFIDENCE"
            level = "LOW"
            action = "CONTINUE MONITORING"


        print(
            "Threat:",
            threat
        )

        print(
            "Confidence:",
            confidence
        )


        shap_result = get_shap_explanation(
            text,
            padded,
            predicted_class
        )


        lime_result = get_lime_explanation(
            text
        )


        return jsonify({

            "success": True,

            "input_text": text,

            "prediction": {
                "threat": threat,
                "confidence": round(
                    confidence,
                    4
                )
            },

            "threshold": {
                "value": THRESHOLD,
                "status": status,
                "level": level,
                "adaptive_action": action
            },

            "shap": shap_result,

            "lime": lime_result

        })


    except Exception as e:

        print(
            "\nERROR:",
            str(e)
        )

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":

    print("\n========================================")
    print("       SERVER STARTING")
    print("========================================")

    print(
        "URL: http://127.0.0.1:5000"
    )

    print("========================================\n")


    app.run(
    host="127.0.0.1",
    port=5000,
    debug=False,
    use_reloader=False
)