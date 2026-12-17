import os
import pickle
import numpy as np
import shap

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "module_2",
    "cyber_threat_bilstm_model.keras"
)

TOKENIZER_PATH = os.path.join(
    BASE_DIR,
    "module_2",
    "tokenizer.pkl"
)

LABEL_ENCODER_PATH = os.path.join(
    BASE_DIR,
    "module_2",
    "label_encoder.pkl"
)



print("\n========================================")
print("       SHAP EXPLAINABILITY MODULE")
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


text = input("\nEnter threat intelligence text: ")

if text.strip() == "":
    print("Please enter a valid threat text.")
    exit()


print("\nAnalyzing threat...")


sequence = tokenizer.texts_to_sequences([text])

padded_sequence = pad_sequences(
    sequence,
    maxlen=MAX_LEN
)


prediction = model.predict(
    padded_sequence,
    verbose=0
)


predicted_class = np.argmax(prediction[0])

confidence = float(
    prediction[0][predicted_class]
)

threat = label_encoder.inverse_transform(
    [predicted_class]
)[0]


print("\n========================================")
print("          MODEL PREDICTION")
print("========================================")

print("Detected Threat :", threat)
print("Confidence      :", round(confidence, 4))

print("========================================")


print("\nGenerating SHAP explanation...")


token_positions = np.where(
    padded_sequence[0] != 0
)[0]


if len(token_positions) == 0:

    print("No valid tokens found for SHAP explanation.")
    exit()


token_positions = token_positions[:10]


token_ids = padded_sequence[0].copy()


def prediction_function(mask_values):

    inputs = np.tile(
        token_ids,
        (len(mask_values), 1)
    )

    for row in range(len(mask_values)):

        for col in range(len(token_positions)):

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


print("Creating SHAP explainer...")


explainer = shap.KernelExplainer(
    prediction_function,
    background
)


shap_values = explainer.shap_values(
    original,
    nsamples=100
)


shap_values = np.array(shap_values)


if shap_values.ndim > 1:

    shap_values = shap_values.flatten()


print("\n========================================")
print("        SHAP EXPLANATION")
print("========================================")

print("Prediction      :", threat)
print("Confidence      :", round(confidence, 4))

print("SHAP explanation generated successfully!")

print("========================================")


print("\nImportant Tokens:")


importance_order = np.argsort(
    np.abs(shap_values)
)[::-1]


for position in importance_order:

    if position >= len(token_positions):
        continue

    token_position = token_positions[position]

    token_id = padded_sequence[0][token_position]

    word = tokenizer.index_word.get(
        int(token_id),
        "unknown"
    )

    importance = float(
        shap_values[position]
    )

    print(
        word,
        "->",
        round(importance, 6)
    )


print("\n========================================")
print("        MODULE 4 SHAP COMPLETED")
print("========================================")