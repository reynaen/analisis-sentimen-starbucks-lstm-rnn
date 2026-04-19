import pandas as pd
from wordcloud import WordCloud, STOPWORDS

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/data_clean.csv")

# =========================
# BERSIHKAN DATA
# =========================
df = df.dropna(subset=['clean'])  # hapus NaN

# gabung semua text
text = " ".join(df['clean'].astype(str))

# hapus sisa 'nan'
text = text.replace("nan", "")

# =========================
# STOPWORDS (INDONESIA + TAMBAHAN)
# =========================
stopwords = set(STOPWORDS)

stopwords.update([
    'yang', 'dan', 'di', 'ke', 'dari', 'itu', 'ini',
    'aja', 'nya', 'sih', 'dong', 'deh', 'lah',
    'ga', 'gak', 'nggak', 'ya', 'kok',
    'aku', 'kamu', 'dia', 'mereka',
    'dengan', 'untuk', 'pada', 'jadi',
    'karena', 'seperti', 'juga'
])

# =========================
# BUAT WORDCLOUD
# =========================
wc = WordCloud(
    width=800,
    height=400,
    background_color='white',
    stopwords=stopwords,
    collocations=False  # biar ga aneh kayak "yang dan"
).generate(text)

# =========================
# SIMPAN HASIL
# =========================
wc.to_file("static/wordcloud.png")

print("🔥 WordCloud berhasil dibuat di static/wordcloud.png")