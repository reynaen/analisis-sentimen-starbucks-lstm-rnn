from flask import Flask, render_template, request
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

model = load_model("model_lstm.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# 🔥 KEYWORD SAMA SEPERTI LABELING
negatif = [
    'boikot', 'mahal', 'buruk', 'jelek', 'parah',
    'ga suka', 'gak suka', 'stop', 'overpriced',
    'gaza', 'free palestine', 'dukung boikot',
    'tidak suka', 'benci', 'kecewa', 'tidak enak'
]

positif = [
    'enak', 'suka', 'bagus', 'mantap',
    'love', 'worth it', 'rekomendasi',
    'favorit', 'best', 'terbaik', 'nyaman'
]

def rule_based(text):
    text = text.lower()

    # PRIORITAS
    if "boikot" in text:
        return "negatif"

    score_neg = sum(word in text for word in negatif)
    score_pos = sum(word in text for word in positif)

    if "tapi" in text and score_neg > 0:
        return "negatif"

    if score_neg > score_pos:
        return "negatif"
    elif score_pos > score_neg:
        return "positif"
    else:
        return None  # lanjut ke model

def predict_sentiment(text):
    # 🔥 CEK RULE DULU
    rule = rule_based(text)
    if rule:
        return rule

    # 🔥 BARU MODEL
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=100)

    pred = model.predict(padded)
    label = le.inverse_transform([np.argmax(pred)])

    return label[0]

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        text = request.form.get("comment", "")

        if text.strip() != "":
            prediction = predict_sentiment(text)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)