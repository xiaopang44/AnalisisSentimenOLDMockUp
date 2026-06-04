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

    # hapus huruf berulang
    text = re.sub(
        r'(.)\1+',
        r'\1',
        text
    )

    # hapus URL
    text = re.sub(
        r'http\S+|www\S+',
        '',
        text
    )

    # hapus username
    text = re.sub(
        r'@\w+',
        '',
        text
    )

    # hapus hashtag
    text = re.sub(
        r'#\w+',
        '',
        text
    )

    # hapus angka
    text = re.sub(
        r'\d+',
        '',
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

    # =============================================
    # CLEANING
    # =============================================

    df['Cleaning'] = df['Review'].apply(
        cleaning_data
    )

    # =============================================
    # CASE FOLDING
    # =============================================

    df['Case Folding'] = df[
        'Cleaning'
    ].apply(
        lowercase_text
    )

    # =============================================
    # STANDARIZING
    # =============================================

    df['Standarizing'] = df[
        'Case Folding'
    ].apply(
        standardizing_text
    )

    # =============================================
    # TOKENIZING
    # =============================================

    df['Tokenizing'] = df[
        'Standarizing'
    ].apply(
        tokenizing_text
    )

    # =============================================
    # STOPWORD REMOVAL
    # =============================================

    df['Removing Stopwords'] = df[
        'Tokenizing'
    ].apply(
        stopword_removal
    )

    # =============================================
    # STEMMING
    # =============================================

    df['Stemming'] = df[
        'Removing Stopwords'
    ].apply(
        stemming_text
    )

    # =============================================
    # LIST -> STRING
    # =============================================

    df['Stemming'] = df[
        'Stemming'
    ].apply(

        lambda x: ' '.join(x)

    )

    # =============================================
    # HAPUS DATA KOSONG
    # =============================================

    df = df[
        df['Stemming'].str.strip() != ''
    ]

    # =============================================
    # RESET INDEX
    # =============================================

    df = df.reset_index(
        drop=True
    )

    return df