import pandas as pd
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix


# ==============================
# 1. LOAD DATA
# ==============================

train = pd.read_csv(
    "../cyber threat intelligence dataset/cyber-threat-intelligence-splited_train.csv"
)

test = pd.read_csv(
    "../cyber threat intelligence dataset/cyber-threat-intelligence-splited_test.csv"
)


# ==============================
# 2. CLEAN DATA
# ==============================

train = train[["text", "label"]].dropna()
test = test[["text", "label"]].dropna()

print("Train:", train.shape)
print("Test:", test.shape)


# ==============================
# 3. ENCODE LABELS
# ==============================

encoder = LabelEncoder()

encoder.fit(train["label"])

y_test = encoder.transform(test["label"])

print("\nNumber of classes:", len(encoder.classes_))


# ==============================
# 4. TOKENIZATION
# ==============================

tokenizer = Tokenizer(
    num_words=15000,
    oov_token="<OOV>"
)

# IMPORTANT:
# Fit tokenizer ONLY on training data
tokenizer.fit_on_texts(train["text"])

X_test = tokenizer.texts_to_sequences(test["text"])


# ==============================
# 5. PADDING
# ==============================

X_test = pad_sequences(
    X_test,
    maxlen=120,
    padding="post",
    truncating="post"
)

print("Test shape:", X_test.shape)


# ==============================
# 6. LOAD TRAINED MODEL
# ==============================

model = tf.keras.models.load_model(
    "../cyber_threat_bilstm_model.keras"
)

print("\nBiLSTM model loaded successfully!")


# ==============================
# 7. MODEL EVALUATION
# ==============================

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\n==============================")
print("MODEL EVALUATION")
print("==============================")

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")


# ==============================
# 8. PREDICTIONS
# ==============================

y_probability = model.predict(X_test)

y_pred = np.argmax(
    y_probability,
    axis=1
)


# ==============================
# 9. CLASSIFICATION REPORT
# ==============================

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================")

report = classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0
)

print(report)


# ==============================
# 10. CONFUSION MATRIX
# ==============================

print("\n==============================")
print("CONFUSION MATRIX")
print("==============================")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(encoder.classes_))
)

print(cm)


# ==============================
# 11. SAVE CLASSIFICATION REPORT
# ==============================

with open(
    "results/classification_report.txt",
    "w"
) as file:

    file.write("BiLSTM Model Evaluation\n\n")

    file.write(
        "Test Accuracy: "
        + str(test_accuracy * 100)
        + "%\n\n"
    )

    file.write("Classification Report:\n")
    file.write(report)

    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))


print("\n==============================")
print("RESULT SAVED SUCCESSFULLY")
print("==============================")

print("results/classification_report.txt")