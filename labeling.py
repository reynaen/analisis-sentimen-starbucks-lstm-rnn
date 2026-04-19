import pandas as pd

df = pd.read_csv('data/data_clean.csv')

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

def label_sentimen(text):
    text = str(text).lower()

    # 🔥 PRIORITAS BOIKOT
    if "boikot" in text:
        return "negatif"

    score_neg = sum(word in text for word in negatif)
    score_pos = sum(word in text for word in positif)

    # 🔥 HANDLE "TAPI"
    if "tapi" in text:
        if score_neg > 0:
            return "negatif"

    if score_neg > score_pos:
        return 'negatif'
    elif score_pos > score_neg:
        return 'positif'
    else:
        return 'netral'

df['label'] = df['clean'].apply(label_sentimen)

df.to_csv('data/data_labeled.csv', index=False)

print(df['label'].value_counts())