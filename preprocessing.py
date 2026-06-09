# preprocessing.py

import re
import string
import pandas as pd

from Sastrawi.Stemmer.StemmerFactory import (
    StemmerFactory
)

# =====================================================
# CLEANING
# =====================================================

def cleaning_data(text):

    text = str(text)

    # ganti koma menjadi spasi
    text = text.replace(',', ' ')

    # hapus URL
    text = re.sub(r'http\S+|www\S+', '', text)

    # hapus username
    text = re.sub(r'@\w+', '', text)

    # hapus hashtag
    text = re.sub(r'#\w+', '', text)

    # hapus angka
    text = re.sub(r'\d+', '', text)

    # ganti tanda pemisah menjadi spasi
    text = re.sub(
        r'[-_/\\|,;:.*]',
        ' ',
        text
    )

    # hapus tanda baca
    text = text.translate(
        str.maketrans(
            '',
            '',
            string.punctuation
        )
    )

    # hapus karakter selain huruf
    text = re.sub(
        r'[^a-zA-Z\s]',
        ' ',
        text
    )

    # hapus spasi berlebih
    text = re.sub(
        r'\s+',
        ' ',
        text
    ).strip()

    return text



# =====================================================
# CASE FOLDING
# =====================================================

def lowercase_text(text):

    return text.lower()


# =====================================================
# STANDARIZING
# FILE FORMAT:
# gk : tidak
# mantab : mantap
# =====================================================

slang_dict = {}

with open(
    'standarizing.csv',
    'r',
    encoding='utf-8'
) as file:

    for line in file:

        line = line.strip()

        if not line:
            continue

        if ':' in line:

            slang, formal = line.split(
                ':',
                1
            )

            slang_dict[
                slang.strip()
            ] = formal.strip()


def standardizing_text(text):

    words = text.split()

    hasil = []

    for word in words:

        if word in slang_dict:

            hasil.append(
                slang_dict[word]
            )

        else:

            hasil.append(word)

    return ' '.join(hasil)


# =====================================================
# TOKENIZING
# =====================================================

def tokenizing_text(text):

    return text.split()


# =====================================================
# STOPWORD REMOVAL
# FILE:
# stopwordbahasa.txt
# =====================================================

with open(
    'stopwordbahasa.txt',
    'r',
    encoding='utf-8'
) as file:

    stopword_list = set(

        line.strip()

        for line in file

        if line.strip()

    )


def stopword_removal(tokens):

    return [

        word

        for word in tokens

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

            hasil.append(
                cache[word]
            )

        else:

            stemmed = stemmer.stem(
                word
            )

            cache[word] = stemmed

            hasil.append(
                stemmed
            )

    return hasil


# =====================================================
# PREPROCESSING UTAMA
# =====================================================

def preprocessing_text(df):

    # CLEANING
    df['cleaning'] = df['Review'].apply(
        cleaning_data
    )

    # LOWERCASING
    df['lowercasing'] = df[
        'cleaning'
    ].apply(
        lowercase_text
    )

    # STANDARIZING
    df['standarizing'] = df[
        'lowercasing'
    ].apply(
        standardizing_text
    )

    # TOKENIZING
    df['tokenizing'] = df[
        'standarizing'
    ].apply(
        tokenizing_text
    )

    # STOPWORD REMOVAL
    df['removingstopwords'] = df[
        'tokenizing'
    ].apply(
        stopword_removal
    )

    # STEMMING
    df['stemming'] = df[
        'removingstopwords'
    ].apply(
        stemming_text
    )

    # LIST -> STRING
    df['stemming'] = df[
        'stemming'
    ].apply(
        lambda x: ' '.join(x)
    )

    # HAPUS DATA KOSONG
    df = df[
        df['stemming'].str.strip() != ''
    ]

    # RESET INDEX
    df = df.reset_index(
        drop=True
    )

    return df

    return df