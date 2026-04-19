import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =========================
# LOAD DATA
# =========================
df = pd.read_csv('data/data_labeled.csv')

df = df.dropna(subset=['clean', 'label'])

texts = df['clean'].astype(str)
labels = df['label']

# =========================
# ENCODE LABEL
# =========================
le = LabelEncoder()
labels = le.fit_transform(labels)

# =========================
# TOKENIZER
# =========================
tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)

X = tokenizer.texts_to_sequences(texts)
X = pad_sequences(X, maxlen=100, padding='post')

# =========================
# SPLIT DATA
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.2, random_state=42
)

# =========================
# MODEL LSTM (UPGRADE)
# =========================
model = Sequential()
model.add(Embedding(input_dim=5000, output_dim=128))
model.add(LSTM(128, return_sequences=True))
model.add(Dropout(0.3))
model.add(LSTM(64))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(3, activation='softmax'))

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# =========================
# TRAINING
# =========================
print("Training model...")
model.fit(X_train, y_train, epochs=10, batch_size=32)

# =========================
# EVALUASI
# =========================
loss, acc = model.evaluate(X_test, y_test)
print("Akurasi:", acc)

# =========================
# SIMPAN
# =========================
model.save('model_lstm.h5')

with open('tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("Model & tokenizer berhasil disimpan!")