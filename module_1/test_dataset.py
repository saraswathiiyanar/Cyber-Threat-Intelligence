import pandas as pd

file = "../cyber threat intelligence dataset/cyber-threat-intelligence-splited_train.csv"

df = pd.read_csv(file)

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nSample text:")
print(df["text"].iloc[0])

labelled_df = df.dropna(subset=["label"]).copy()

print("\nLabelled data shape:")
print(labelled_df.shape)

print("\nLabelled text sample:")
print(labelled_df[["text", "label"]].head(10))

train = pd.read_csv(
    "../cyber threat intelligence dataset/cyber-threat-intelligence-splited_train.csv"
)

test = pd.read_csv(
    "../cyber threat intelligence dataset/cyber-threat-intelligence-splited_test.csv"
)

validation = pd.read_csv(
    "../cyber threat intelligence dataset/cyber-threat-intelligence-splited_test.csv"
)

print("\nTrain:", train.shape)
print("Test:", test.shape)
print("Validation:", validation.shape)

print("\nTrain labels:")
print(train["label"].value_counts())

print("\nTest labels:")
print(test["label"].value_counts())

print("\nValidation labels:")
print(validation["label"].value_counts())

train = train[["text", "label"]].dropna()
test = test[["text", "label"]].dropna()
validation = validation[["text", "label"]].dropna()

print("\nAfter cleaning:")
print("Train:", train.shape)
print("Test:", test.shape)
print("Validation:", validation.shape)

print("\nMissing values:")
print("Train:", train.isnull().sum().sum())
print("Test:", test.isnull().sum().sum())
print("Validation:", validation.isnull().sum().sum())

from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

train["label_encoded"] = encoder.fit_transform(train["label"])
test["label_encoded"] = encoder.transform(test["label"])
validation["label_encoded"] = encoder.transform(validation["label"])

print("\nLabel mapping:")
for i, label in enumerate(encoder.classes_):
    print(i, "=", label)
    
    from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")

tokenizer.fit_on_texts(train["text"])

X_train = tokenizer.texts_to_sequences(train["text"])
X_test = tokenizer.texts_to_sequences(test["text"])
X_val = tokenizer.texts_to_sequences(validation["text"])

X_train = pad_sequences(X_train, maxlen=100, padding="post", truncating="post")
X_test = pad_sequences(X_test, maxlen=100, padding="post", truncating="post")
X_val = pad_sequences(X_val, maxlen=100, padding="post", truncating="post")

print("\nTokenized shape:")
print("Train:", X_train.shape)
print("Test:", X_test.shape)
print("Validation:", X_val.shape)

import tensorflow as tf

y_train = train["label_encoded"].values
y_test = test["label_encoded"].values
y_val = validation["label_encoded"].values

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(100,)),
    tf.keras.layers.Embedding(input_dim=10000, output_dim=128),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64)),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(20, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

from sklearn.utils.class_weight import compute_class_weight
import numpy as np

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights = dict(enumerate(class_weights))

print("\nClass weights:")
print(class_weights)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=32,
    callbacks=[early_stop],
    class_weight=class_weights
)

from sklearn.metrics import classification_report
import numpy as np

y_pred = np.argmax(model.predict(X_test), axis=1)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_,
    zero_division=0
))

test_loss, test_accuracy = model.evaluate(X_test, y_test)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

from sklearn.metrics import classification_report
import numpy as np

y_pred = np.argmax(model.predict(X_test), axis=1)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_,
    zero_division=0
))