import pandas as pd
import numpy as np
import tensorflow as tf
import pickle

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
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

validation = pd.read_csv(
    "../cyber threat intelligence dataset/cyber-threat-intelligence-splited_validate.csv"
)


# ==============================
# 2. CLEAN DATA
# ==============================

train = train[["text", "label"]].dropna()
test = test[["text", "label"]].dropna()
validation = validation[["text", "label"]].dropna()

print("Train:", train.shape)
print("Test:", test.shape)
print("Validation:", validation.shape)


# ==============================
# 3. ENCODE LABELS
# ==============================

encoder = LabelEncoder()

y_train = encoder.fit_transform(train["label"])
y_test = encoder.transform(test["label"])
y_val = encoder.transform(validation["label"])

print("\nNumber of classes:", len(encoder.classes_))

print("\nLabel Mapping:")
for i, label in enumerate(encoder.classes_):
    print(i, "=", label)


# ==============================
# 4. TOKENIZATION
# ==============================

tokenizer = Tokenizer(
    num_words=15000,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(train["text"])

X_train = tokenizer.texts_to_sequences(train["text"])
X_test = tokenizer.texts_to_sequences(test["text"])
X_val = tokenizer.texts_to_sequences(validation["text"])


# ==============================
# 5. PADDING
# ==============================

X_train = pad_sequences(
    X_train,
    maxlen=120,
    padding="post",
    truncating="post"
)

X_test = pad_sequences(
    X_test,
    maxlen=120,
    padding="post",
    truncating="post"
)

X_val = pad_sequences(
    X_val,
    maxlen=120,
    padding="post",
    truncating="post"
)

print("\nTokenized shapes:")
print("Train:", X_train.shape)
print("Test:", X_test.shape)
print("Validation:", X_val.shape)


# ==============================
# 6. CLASS WEIGHTS
# ==============================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

print("\nClass weights calculated.")


# ==============================
# 7. BUILD BiLSTM MODEL
# ==============================

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(120,)),

    tf.keras.layers.Embedding(
        input_dim=15000,
        output_dim=128
    ),

    tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(
            128,
            return_sequences=True
        )
    ),

    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(64)
    ),

    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(
        64,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(
        len(encoder.classes_),
        activation="softmax"
    )
])


# ==============================
# 8. COMPILE
# ==============================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


print("\nModel Summary:")
model.summary()


# ==============================
# 9. EARLY STOPPING
# ==============================

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)


# ==============================
# 10. TRAIN MODEL
# ==============================

print("\nStarting BiLSTM training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=32,
    class_weight=class_weights,
    callbacks=[early_stop]
)

# ==============================
# TRAINING GRAPHS
# ==============================

import matplotlib.pyplot as plt

# Accuracy Graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("BiLSTM Training and Validation Accuracy")
plt.legend()
plt.grid()
plt.show()


# Loss Graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("BiLSTM Training and Validation Loss")
plt.legend()
plt.grid()
plt.show()


# ==============================
# 11. TEST MODEL
# ==============================

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test
)

print("\n==============================")
print("FINAL TEST RESULTS")
print("==============================")

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# ==============================
# 12. PREDICTIONS
# ==============================

y_probability = model.predict(X_test)

y_pred = np.argmax(
    y_probability,
    axis=1
)


# ==============================
# 13. CLASSIFICATION REPORT
# ==============================

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_,
        zero_division=0
    )
)


# ==============================
# 14. CONFUSION MATRIX
# ==============================

print("\n==============================")
print("CONFUSION MATRIX")
print("==============================")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# ==============================
# 15. SAVE MODEL
# ==============================

model.save(
    "cyber_threat_bilstm_model.keras"
)

print("\nModel saved successfully!")


# ==============================
# 16. SAVE TOKENIZER
# ==============================

with open("tokenizer.pkl", "wb") as file:
    pickle.dump(tokenizer, file)

print("Tokenizer saved successfully!")


# ==============================
# 17. SAVE LABEL ENCODER
# ==============================

with open("label_encoder.pkl", "wb") as file:
    pickle.dump(encoder, file)

print("Label encoder saved successfully!")