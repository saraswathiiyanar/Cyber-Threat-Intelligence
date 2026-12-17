import pandas as pd
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder


train = pd.read_csv(
    "../cyber threat intelligence dataset/cyber-threat-intelligence-splited_train.csv"
)

train = train[["text", "label"]].dropna()


encoder = LabelEncoder()
encoder.fit(train["label"])


tokenizer = Tokenizer(
    num_words=15000,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(train["text"])


model = tf.keras.models.load_model(
    "../cyber_threat_bilstm_model.keras"
)

print("Cyber Threat Prediction System")
print("BiLSTM model loaded successfully!")


text = input("\nEnter cyber threat text: ")


sequence = tokenizer.texts_to_sequences([text])

X = pad_sequences(
    sequence,
    maxlen=120,
    padding="post",
    truncating="post"
)


prediction = model.predict(X, verbose=0)

predicted_class = np.argmax(prediction, axis=1)[0]

confidence = np.max(prediction) * 100

predicted_label = encoder.inverse_transform(
    [predicted_class]
)[0]


print("\nPrediction Result")
print("Input Text:", text)
print("Predicted Threat:", predicted_label)
print("Confidence:", round(confidence, 2), "%")