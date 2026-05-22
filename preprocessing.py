# preprocessing.py

import re
import string
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory


# =====================================================
# CLEANING
# =====================================================

def cleaning_data(text):

    # ubah jadi string
    text = str(text)

    # hapus huruf berulang
    text = re.sub(r'(.)\1+', r'\1', text)

    # hapus URL
    text = re.sub(r'http\S+|www\S+', '', text)

    # hapus username
    text = re.sub(r'@\w+', '', text)

    # hapus hashtag
    text = re.sub(r'#\w+', '', text)

    # ganti simbol dengan spasi
    text = re.sub(r'[^\w\s]', ' ', text)

    # hapus angka
    text = re.sub(r'\d+', '', text)

    # hapus tanda baca
    text = text.translate(str.maketrans('', '', string.punctuation))

    # hapus spasi berlebih
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# =====================================================
# LOWERCASING / CASE FOLDING
# =====================================================

def lowercase_text(text):
    return text.lower()


# =====================================================
# STANDARIZING
# =====================================================

kamus_standar = {

    # negasi
    'gk': 'tidak',
    'ga': 'tidak',
    'gak': 'tidak',
    'nggak': 'tidak',
    'tdk': 'tidak',

    # kata umum
    'bgt': 'banget',
    'bgtt': 'banget',
    'udh': 'sudah',
    'uda': 'sudah',
    'udah': 'sudah',
    'sdh': 'sudah',

    # aplikasi
    'app': 'aplikasi',
    'apk': 'aplikasi',

    # lainnya
    'cht': 'chat',
    'bikin': 'buat',
    'kpala': 'kepala',
    'utk': 'untuk',
    'veryfikasi': 'verifikasi',
    'bgimna': 'bagaimana',
    'ttp': 'tetap',
    'tp': 'tetap',
    'yg': 'yang',
}

def standardizing_text(text):

    words = text.split()
    standardized_words = []

    for word in words:

        if word in kamus_standar:
            standardized_words.append(kamus_standar[word])

        else:
            standardized_words.append(word)

    return ' '.join(standardized_words)


# =====================================================
# TOKENIZING
# =====================================================

def tokenizing_text(text):
    return text.split()


# =====================================================
# STOPWORD REMOVAL
# =====================================================

stopword_list = [

    'di',
    'ke',
    'dari',
    'dan',
    'yang',
    'untuk',
    'pada',
    'nya',
    'lah',
    'kah',
    'itu',
    'ini',
    'adalah'

]

def stopword_removal(tokens):

    return [

        word for word in tokens
        if word not in stopword_list

    ]


# =====================================================
# STEMMING
# =====================================================

factory = StemmerFactory()
stemmer = factory.create_stemmer()

cache = {}

def stemming_text(tokens):

    hasil = []

    for word in tokens:

        if word in cache:

            hasil.append(cache[word])

        else:

            stemmed = stemmer.stem(word)

            cache[word] = stemmed

            hasil.append(stemmed)

    return hasil


# =====================================================
# PREPROCESSING UTAMA
# =====================================================

def preprocessing_text(df):

    # -------------------------
    # Cleaning
    # -------------------------
    df['Cleaning'] = df['Review'].apply(cleaning_data)

    # -------------------------
    # Lowercasing
    # -------------------------
    df['Lowercasing'] = df['Cleaning'].apply(lowercase_text)

    # -------------------------
    # Standarizing
    # -------------------------
    df['Standarizing'] = df['Lowercasing'].apply(standardizing_text)

    # -------------------------
    # Tokenizing
    # -------------------------
    df['Tokenizing'] = df['Standarizing'].apply(tokenizing_text)

    # -------------------------
    # Stopword Removal
    # -------------------------
    df['Removing Stopwords'] = df['Tokenizing'].apply(stopword_removal)

    # -------------------------
    # Stemming
    # -------------------------
    df['Stemming'] = df['Removing Stopwords'].apply(stemming_text)

    # -------------------------
    # Ubah list token menjadi string
    # -------------------------
    df['Stemming'] = df['Stemming'].apply(
        lambda tokens: ' '.join(tokens)
    )

    # -------------------------
    # Hapus data kosong
    # -------------------------
    df = df[df['Stemming'].str.strip() != '']

    # reset index
    df = df.reset_index(drop=True)

    return df