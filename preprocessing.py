import pandas as pd
import re
import nltk
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

nltk.download('stopwords')
from nltk.corpus import stopwords

df = pd.read_csv('data/data_raw.csv')

# hapus duplikat
df = df.drop_duplicates(subset='komentar')

# lowercase + clean
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df['clean'] = df['komentar'].apply(clean_text)

# stopword
stop_words = set(stopwords.words('indonesian'))
df['clean'] = df['clean'].apply(lambda x: ' '.join(
    [word for word in x.split() if word not in stop_words]
))

# stemming
factory = StemmerFactory()
stemmer = factory.create_stemmer()
df['clean'] = df['clean'].apply(lambda x: stemmer.stem(x))

df.to_csv('data/data_clean.csv', index=False)

print("Data setelah cleaning:", len(df))