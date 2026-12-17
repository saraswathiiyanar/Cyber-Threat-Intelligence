import pandas as pd
import numpy as np

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder


# ==============================
# 1. LOAD DATASET
# ==============================

data_path = "../cyber threat intelligence dataset/cyber-threat-intelligence_all.csv"

data = pd.read_csv(data_path)

print("Original Dataset Shape:", data.shape)


# ==============================
# 2. SELECT REQUIRED COLUMNS
# ==============================

data = data[["text", "label"]]


# ==============================
# 3. REMOVE MISSING VALUES
# ==============================

data = data.dropna()

print("After Removing Missing Values:", data.shape)


# ==============================
# 4. LABEL ENCODING
# ==============================

encoder = LabelEncoder()

data["label_encoded"] = encoder.fit_transform(data["label"])

print("\nNumber of Classes:", len(encoder.classes_))

print("\nLabel Mapping:")

for i, label in enumerate(encoder.classes_):
    print(i, "=", label)


# ==============================
# 5. TEXT TOKENIZATION
# ==============================

tokenizer = Tokenizer(
    num_words=15000,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(data["text"])

sequences = tokenizer.texts_to_sequences(data["text"])


# ==============================
# 6. PADDING
# ==============================

X = pad_sequences(
    sequences,
    maxlen=120,
    padding="post",
    truncating="post"
)

y = np.array(data["label_encoded"])


# ==============================
# 7. DISPLAY FINAL SHAPES
# ==============================

print("\nPreprocessing Completed!")

print("Text Data Shape:", X.shape)
print("Label Data Shape:", y.shape)

print("\nSample Tokenized Data:")
print(X[:2])

print("\nSample Labels:")
print(y[:10])