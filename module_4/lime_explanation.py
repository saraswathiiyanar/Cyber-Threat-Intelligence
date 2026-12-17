import os
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from lime.lime_text import LimeTextExplainer


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)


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
print("       LIME EXPLAINABILITY MODULE")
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


text = input(
    "\nEnter threat intelligence text: "
)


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


predicted_class = np.argmax(
    prediction[0]
)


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


def predict_texts(texts):

    sequences = tokenizer.texts_to_sequences(
        texts
    )

    padded = pad_sequences(
        sequences,
        maxlen=MAX_LEN
    )

    predictions = model.predict(
        padded,
        verbose=0
    )

    return predictions


print("\nGenerating LIME explanation...")


class_names = label_encoder.classes_.tolist()


explainer = LimeTextExplainer(
    class_names=class_names
)


explanation = explainer.explain_instance(
    text,
    predict_texts,
    num_features=10,
    num_samples=100
)


print("\n========================================")
print("        LIME EXPLANATION")
print("========================================")

print("Prediction      :", threat)
print("Confidence      :", round(confidence, 4))

print("LIME explanation generated successfully!")

print("========================================")


print("\nImportant Words:")


for word, weight in explanation.as_list():

    print(
        word,
        "->",
        round(weight, 6)
    )


print("\n========================================")
print("        MODULE 4 LIME COMPLETED")
print("========================================")