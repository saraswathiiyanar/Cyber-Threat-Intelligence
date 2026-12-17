import os
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from threshold_check import check_threshold
from adaptive_output import display_adaptive_output
from adaptive_update import update_threat_profile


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

MAX_LEN = 100
THRESHOLD = 0.70


print("\n========================================")
print("      ADAPTIVE THREAT DETECTION")
print("========================================")

print("\nLoading BiLSTM model...")

model = load_model(MODEL_PATH)

print("BiLSTM model loaded successfully!")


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

confidence = float(prediction[0][predicted_class])

threat = label_encoder.inverse_transform(
    [predicted_class]
)[0]


status, level = check_threshold(
    confidence,
    THRESHOLD
)
update_threat_profile(
    threat,
    confidence,
    status
)

display_adaptive_output(
    threat,
    confidence,
    status,
    level
)


print("\n========================================")
print("          MODULE 3 COMPLETED")
print("========================================")

print("Threat            :", threat)
print("Confidence        :", round(confidence, 4))
print("Threshold         :", THRESHOLD)
print("Status            :", status)
print("Detection Level   :", level)

if status == "THREAT DETECTED":
    print("Adaptive Response : Threat profile updated")
else:
    print("Adaptive Response : Continuous monitoring")

print("========================================")