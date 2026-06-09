# app.py

from flask import Flask, render_template, request, send_file

import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import requests
import csv

from io import StringIO

from preprocessing import *

# =====================================================
# MACHINE LEARNING
# =====================================================

from sklearn.pipeline import Pipeline

from sklearn.svm import SVC

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import (
    train_test_split
)

from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from wordcloud import WordCloud

# =====================================================
# INISIALISASI
# =====================================================

app = Flask(__name__)

# =====================================================
# LEXICON INSET
# =====================================================

def read_inset_lexicon(url):

    lexicon = {}

    response = requests.get(url)

    if response.status_code == 200:

        reader = csv.reader(
            StringIO(response.text),
            delimiter='\t'
        )

        for row in reader:

            if len(row) >= 2:

                try:

                    lexicon[
                        row[0].strip()
                    ] = float(row[1])

                except:

                    pass

    return lexicon


lexicon_pos = read_inset_lexicon(
    'https://raw.githubusercontent.com/onpilot/sentimen-bahasa/master/leksikon/inset/positive.tsv'
)

lexicon_neg = read_inset_lexicon(
    'https://raw.githubusercontent.com/onpilot/sentimen-bahasa/master/leksikon/inset/negative.tsv'
)

print(
    f"Lexicon Positif : {len(lexicon_pos)}"
)

print(
    f"Lexicon Negatif : {len(lexicon_neg)}"
)

# =====================================================
# FOLDER UPLOAD
# =====================================================

UPLOAD_FOLDER = 'uploads'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

file_reset = [

    'hasil_preprocessing.csv'

]

for file in file_reset:

    path_file = os.path.join(

        UPLOAD_FOLDER,
        file

    )

    if os.path.exists(path_file):

        os.remove(path_file)

# =====================================================
# HAPUS WORDCLOUD LAMA
# =====================================================

wordcloud_path = os.path.join(

    'static',
    'wordcloud.png'
    

)

if os.path.exists(wordcloud_path):

    os.remove(wordcloud_path)
# =====================================================
# VARIABLE GLOBAL
# =====================================================

csv_path_global = None
nama_file_global = None
hasil_preprocessing_global = None

best_model_global = None
best_c_global = None

jumlah_data_global = 5

hasil_tampil_preprocessing_global = []
proses_global = None

hasil_training_global = None
# data_training_global = []
jumlah_training_global = 5
c_training_global = 1

hasil_validation_global = {}
best_f1_global = 0

hasil_testing_global = None

confusion_global = None

wordcloud_global = None

hasil_labeling_global = None
hasil_tampil_labeling_global = []


# =====================================================
# HOME
# =====================================================

@app.route('/', methods=['GET', 'POST'])

def home():

    global csv_path_global
    global nama_file_global
    global jumlah_data_global

    dataset_tampil = []

    # =============================================
    # UPLOAD FILE
    # =============================================

    if request.method == 'POST':

        file = request.files.get('file')

        if file and file.filename != '':

            if file.filename.endswith('.csv'):

                nama_file_global = file.filename

                csv_path_global = os.path.join(

                    app.config['UPLOAD_FOLDER'],
                    nama_file_global

                )

                file.save(csv_path_global)

        # =========================================
        # SIMPAN JUMLAH PILIHAN USER
        # =========================================

        jumlah_data_global = int(

            request.form.get('jumlah', 5)

        )

    # =============================================
    # TAMPILKAN DATASET
    # =============================================

    if csv_path_global and os.path.exists(csv_path_global):

        df = pd.read_csv(
            csv_path_global,
            sep=';',
            encoding='utf-8-sig',
            engine='python'

        )

        dataset_tampil = df.head(

            jumlah_data_global

        ).to_dict(

            orient='records'

        )

    return render_template(

        'home.html',

        dataset=dataset_tampil,

        nama_file=nama_file_global,

        jumlah_pilih=jumlah_data_global

    )

# =====================================================
# PREPROCESSING
# =====================================================

@app.route('/preprocessing', methods=['GET', 'POST'])

def preprocessing():

    global csv_path_global
    global hasil_preprocessing_global

    global hasil_tampil_preprocessing_global
    global proses_global

    hasil_preprocessing = hasil_tampil_preprocessing_global

    proses = proses_global

    # =============================================
    # CEK FILE DATASET
    # =============================================

    if csv_path_global and os.path.exists(csv_path_global):

        df = pd.read_csv(

            csv_path_global,
            sep=';',
            encoding='utf-8-sig',
            engine='python'

        )

        # =============================================
        # JIKA BUTTON DIKLIK
        # =============================================

        if request.method == 'POST':

            proses = request.form.get('proses')

            # =========================================
            # CLEANING
            # =========================================

            if proses == 'cleaning':

                df['Hasil'] = df['review'].apply(
                    cleaning_data
                )

            # =========================================
            # LOWERCASING
            # =========================================

            elif proses == 'lowercasing':

                df['Hasil'] = df['review'].apply(
                    cleaning_data
                )

                df['Hasil'] = df['Hasil'].apply(
                    lowercase_text
                )

            # =========================================
            # STANDARIZING
            # =========================================

            elif proses == 'standarizing':

                df['Hasil'] = df['review'].apply(
                    cleaning_data
                )

                df['Hasil'] = df['Hasil'].apply(
                    lowercase_text
                )

                df['Hasil'] = df['Hasil'].apply(
                    standardizing_text
                )

            # =========================================
            # TOKENIZING
            # =========================================

            elif proses == 'tokenizing':

                df['Hasil'] = df['review'].apply(
                    cleaning_data
                )

                df['Hasil'] = df['Hasil'].apply(
                    lowercase_text
                )

                df['Hasil'] = df['Hasil'].apply(
                    standardizing_text
                )

                df['Hasil'] = df['Hasil'].apply(
                    lambda x: ' '.join(
                        tokenizing_text(x)
                    )
                )

            # =========================================
            # STOPWORDS
            # =========================================

            elif proses == 'stopwords':

                df['Hasil'] = df['review'].apply(
                    cleaning_data
                )

                df['Hasil'] = df['Hasil'].apply(
                    lowercase_text
                )

                df['Hasil'] = df['Hasil'].apply(
                    standardizing_text
                )

                df['Hasil'] = df['Hasil'].apply(
                    tokenizing_text
                )

                df['Hasil'] = df['Hasil'].apply(
                    stopword_removal
                )

                df['Hasil'] = df['Hasil'].apply(
                    lambda x: ' '.join(x)
                )

            # =========================================
            # STEMMING
            # =========================================

            elif proses == 'stemming':

                df['Hasil'] = df['review'].apply(
                    cleaning_data
                )

                df['Hasil'] = df['Hasil'].apply(
                    lowercase_text
                )

                df['Hasil'] = df['Hasil'].apply(
                    standardizing_text
                )

                df['Hasil'] = df['Hasil'].apply(
                    tokenizing_text
                )

                df['Hasil'] = df['Hasil'].apply(
                    stopword_removal
                )

                df['Hasil'] = df['Hasil'].apply(
                    lambda x: ' '.join(
                        stemming_text(x)
                    )
                )

            # =========================================
            # START ALL
            # =========================================

            elif proses == 'startall':

                df['Cleaning'] = df['review'].apply(
                    cleaning_data
                )

                df['Lowercasing'] = df['Cleaning'].apply(
                    lowercase_text
                )

                df['Standarizing'] = df['Lowercasing'].apply(
                    standardizing_text
                )

                df['Tokenizing'] = df['Standarizing'].apply(
                    tokenizing_text
                )

                df['Removing Stopwords'] = df['Tokenizing'].apply(
                    stopword_removal
                )

                df['Stemming'] = df['Removing Stopwords'].apply(
                    lambda x: ' '.join(
                        stemming_text(x)
                    )
                )

                df['Hasil'] = df['Stemming']

            # =========================================
            # SIMPAN CSV
            # =========================================

            hasil_csv = os.path.join(
                app.config['UPLOAD_FOLDER'],
                'hasil_preprocessing.csv'
            )

            df.to_csv(
                hasil_csv,
                index=False,
                encoding='utf-8-sig',
                sep=';'
            )

            hasil_preprocessing_global = hasil_csv

            # =========================================
            # TAMPILKAN 10 DATA
            # =========================================

            hasil_preprocessing = df.head(10).to_dict(
                orient='records'
            )

            hasil_tampil_preprocessing_global = hasil_preprocessing

            proses_global = proses

    return render_template(

        'preprocessing.html',

        hasil=hasil_preprocessing,

        proses=proses

    )
# =====================================================
# DOWNLOAD PREPROCESSING
# =====================================================

@app.route('/download-preprocessing')

def download_preprocessing():

    global hasil_preprocessing_global

    if hasil_preprocessing_global:

        if os.path.exists(

            hasil_preprocessing_global

        ):

            return send_file(

                hasil_preprocessing_global,
                as_attachment=True

            )

    return "Belum ada hasil preprocessing"


# =====================================================
# PELABELAN
# =====================================================

@app.route(
    '/pelabelan',
    methods=['GET', 'POST']
)

def pelabelan():

    global hasil_labeling_global
    global hasil_tampil_labeling_global

    hasil = hasil_tampil_labeling_global

    path_preprocessing = os.path.join(

        app.config['UPLOAD_FOLDER'],
        'hasil_preprocessing.csv'

    )

    if os.path.exists(path_preprocessing):

        df = pd.read_csv(

            path_preprocessing,

            encoding='utf-8-sig',
            sep=';'

        )

        if request.method == 'POST':

            # =====================================
            # FUNGSI SENTIMEN
            # =====================================

            def hitung_sentimen(text):

                score = 0

                words = str(text).split()

                for word in words:

                    if word in lexicon_pos:

                        score += lexicon_pos[word]

                    elif word in lexicon_neg:

                        score += lexicon_neg[word]

                label = (

                    'Positif'

                    if score >= 0

                    else 'Negatif'

                )

                return pd.Series(

                    [score, label]

                )

            # =====================================
            # PROSES LABELING
            # =====================================

            df[['Skor', 'Label']] = df[
                'Stemming'
            ].apply(
                hitung_sentimen
            )

            # =====================================
            # SIMPAN CSV
            # =====================================

            hasil_csv = os.path.join(

                app.config['UPLOAD_FOLDER'],

                'hasil_pelabelan.csv'

            )

            df.to_csv(

                hasil_csv,

                index=False,

                encoding='utf-8-sig'

            )

            hasil_labeling_global = hasil_csv

            hasil = df.head(20).to_dict(

                orient='records'

            )

            hasil_tampil_labeling_global = hasil

    return render_template(

        'pelabelan.html',

        hasil=hasil

    )
# =====================================================
# DOWNLOAD PELABELAN
# =====================================================

@app.route('/download-pelabelan')

def download_pelabelan():

    global hasil_labeling_global

    if hasil_labeling_global:

        if os.path.exists(hasil_labeling_global):

            return send_file(

                hasil_labeling_global,

                as_attachment=True

            )

    return "Belum ada hasil pelabelan"

# =====================================================
# TRAINING
# =====================================================

@app.route('/training', methods=['GET', 'POST'])

def training():

    global hasil_training_global
    global data_training_global
    global jumlah_training_global
    global c_training_global

    hasil_training = hasil_training_global

    # data_training = data_training_global

    path_pelabelan = os.path.join(
        app.config['UPLOAD_FOLDER'],
        'hasil_pelabelan.csv'
    )

    if os.path.exists(path_pelabelan):

        df = pd.read_csv(path_pelabelan)

        # =========================================
        # DEFAULT DATA
        # =========================================

        jumlah = jumlah_training_global

        c_value = c_training_global

        # =========================================
        # JIKA POST
        # =========================================

        if request.method == 'POST':

            jumlah = int(

                request.form.get('jumlah', 5)

            )

            c_value = float(

                request.form.get('c_value', 1)

            )

            # simpan global
            jumlah_training_global = jumlah

            c_training_global = c_value

        # # =========================================
        # # TAMPILKAN DATA
        # # =========================================

        # data_training = df.head(jumlah).to_dict(

        #     orient='records'

        # )

        # data_training_global = data_training

        # =========================================
        # START TRAINING
        # =========================================

        if request.method == 'POST':

            # =====================================
            # FITUR DAN LABEL
            # =====================================

            X = df['Stemming']

            y = df['Label']

            # =====================================
            # LABEL ENCODER
            # =====================================

            le = LabelEncoder()

            y = le.fit_transform(y)

                        # =====================================
            # SPLIT DATA 70 : 15 : 15
            # =====================================

            X_train, x_temp, y_train, y_temp = train_test_split(

                X,
                y,

                test_size=0.3,
                random_state=42,
                stratify=y

            )

            X_val, X_test, y_val, y_test = train_test_split(

                x_temp,
                y_temp,

                test_size=0.5,
                random_state=42,
                stratify=y_temp

)

            # =====================================
            # PIPELINE
            # =====================================

            pipeline_svm = Pipeline([

                ('tfidf', TfidfVectorizer(

                    norm='l2',
                    sublinear_tf=True,
                    ngram_range=(1,2),
                    max_features=10000

                )),

                ('svm', SVC(

                    kernel='linear',
                    C=c_value,
                    class_weight='balanced',
                    random_state=42

                ))

            ])

            # =====================================
            # TRAINING
            # =====================================

            pipeline_svm.fit(

                X_train,
                y_train

            )

            # =====================================
            # SAVE MODEL
            # =====================================

            joblib.dump(

                pipeline_svm,
                'model_svm_baru.pkl'

            )

                        # =====================================
            # HASIL TRAINING
            # =====================================

            hasil_training = {

                'c_value': c_value,

                'jumlah_training': X_train.shape[0],

                'nama_model': 'model_svm_baru.pkl'

            }

            # =====================================
            # SIMPAN GLOBAL
            # =====================================

            hasil_training_global = hasil_training

    return render_template(

    'training.html',

    hasil_training=hasil_training,

    jumlah_training=jumlah_training_global,

    c_training=c_training_global

)

# =====================================================
# VALIDATION
# =====================================================

@app.route('/validation', methods=['GET', 'POST'])

def validation():

    global best_model_global
    global best_c_global

    global hasil_validation_global
    global best_f1_global

    hasil_validation = hasil_validation_global

    best_c = best_c_global

    best_f1 = best_f1_global

    path_pelabelan = os.path.join(
        app.config['UPLOAD_FOLDER'],
        'hasil_pelabelan.csv'
    )

    if os.path.exists(path_pelabelan):

        df = pd.read_csv(path_pelabelan)

        # =====================================
        # JIKA BUTTON VALIDATION DIKLIK
        # =====================================

        if request.method == 'POST':

            hasil_validation = {}

            best_c = None

            best_f1 = 0

            # =====================================
            # FITUR DAN LABEL
            # =====================================

            X = df['Stemming']

            y = df['Label']

            # =====================================
            # LABEL ENCODER
            # =====================================

            le = LabelEncoder()

            y = le.fit_transform(y)

                        # =====================================
            # SPLIT DATA 70 : 15 : 15
            # =====================================

            X_train, x_temp, y_train, y_temp = train_test_split(

                X,
                y,

                test_size=0.3,
                random_state=42,
                stratify=y

            )

            X_val, X_test, y_val, y_test = train_test_split(

                x_temp,
                y_temp,

                test_size=0.5,
                random_state=42,
                stratify=y_temp

            )

            # =====================================
            # LIST NILAI C
            # =====================================

            daftar_c = [0.1, 1, 10, 100]

            # =====================================
            # VALIDATION
            # =====================================

            for c in daftar_c:

                pipeline_svm = Pipeline([

                    ('tfidf', TfidfVectorizer(

                        norm='l2',
                        sublinear_tf=True,
                        ngram_range=(1,2),
                        max_features=10000

                    )),

                    ('svm', SVC(

                        kernel='linear',
                        C=c,
                        class_weight='balanced',
                        random_state=42

                    ))

                ])

                # =================================
                # TRAINING
                # =================================

                pipeline_svm.fit(

                    X_train,
                    y_train

                )

                # =================================
                # PREDIKSI VALIDASI
                # =================================

                y_pred = pipeline_svm.predict(

                    X_val

                )

                # =================================
                # F1 SCORE
                # =================================

                f1 = f1_score(

                    y_val,
                    y_pred,
                    average='macro'

                )

                hasil_validation[c] = round(

                    f1 * 100,
                    2

                )

                # =================================
                # MODEL TERBAIK
                # =================================

                if f1 > best_f1:

                    best_f1 = f1

                    best_c = c

                    best_model_global = pipeline_svm

                    best_c_global = c

            # =====================================
            # SIMPAN GLOBAL
            # =====================================

            hasil_validation_global = hasil_validation

            best_f1_global = round(best_f1 * 100, 2)

    return render_template(

        'validation.html',

        hasil_validation=hasil_validation,

        best_c=best_c,

        best_f1=best_f1_global

    )


# =====================================================
# TESTING
# =====================================================

# =====================================================
# TESTING
# =====================================================

@app.route('/testing', methods=['GET', 'POST'])

def testing():

    global hasil_testing_global
    global confusion_global
    global wordcloud_global

    hasil_testing = hasil_testing_global

    confusion = confusion_global

    wordcloud_image = wordcloud_global

    if request.method == 'POST':

        path_pelabelan = os.path.join(
            app.config['UPLOAD_FOLDER'],
            'hasil_pelabelan.csv'
        )

        if os.path.exists(path_pelabelan):

            df = pd.read_csv(path_pelabelan)

            # =====================================
            # FITUR DAN LABEL
            # =====================================

            X = df['Stemming']

            y = df['Label']

            # =====================================
            # LABEL ENCODER
            # =====================================

            le = LabelEncoder()

            y = le.fit_transform(y)

                        # =====================================
            # SPLIT DATA 70 : 15 : 15
            # =====================================

            X_train, x_temp, y_train, y_temp = train_test_split(

                X,
                y,

                test_size=0.3,
                random_state=42,
                stratify=y

            )

            X_val, X_test, y_val, y_test = train_test_split(

                x_temp,
                y_temp,

                test_size=0.5,
                random_state=42,
                stratify=y_temp

            )

            # =====================================
            # CEK MODEL VALIDATION
            # =====================================

            if best_model_global is None:

                return "Silahkan lakukan validation terlebih dahulu"

            # =====================================
            # PREDIKSI TESTING
            # =====================================

            y_pred = best_model_global.predict(

                X_test

            )

            # =====================================
            # METRIK
            # =====================================

            accuracy = accuracy_score(

                y_test,
                y_pred

            )

            precision = precision_score(

                y_test,
                y_pred,
                average='macro'

            )

            recall = recall_score(

                y_test,
                y_pred,
                average='macro'

            )

            f1 = f1_score(

                y_test,
                y_pred,
                average='macro'

            )

            # =====================================
            # CONFUSION MATRIX
            # =====================================

            confusion = confusion_matrix(

                y_test,
                y_pred,
                labels=[0, 1]

            )

            # =====================================
            # WORDCLOUD
            # =====================================

            all_text = ' '.join(

                df['Stemming'].astype(str)

            )

            wordcloud = WordCloud(

                width=1000,
                height=500,
                background_color='white'

            ).generate(all_text)

            wordcloud_path = os.path.join(

                'static',
                'wordcloud.png'

            )

            wordcloud.to_file(

                wordcloud_path

            )

            # =====================================
            # HASIL TESTING
            # =====================================

            hasil_testing = {

                'accuracy': round(accuracy * 100, 2),

                'precision': round(precision * 100, 2),

                'recall': round(recall * 100, 2),

                'f1': round(f1 * 100, 2)

            }

            # =====================================
            # SIMPAN GLOBAL
            # =====================================

            hasil_testing_global = hasil_testing

            confusion_global = confusion

            wordcloud_global = 'wordcloud.png'

            wordcloud_image = wordcloud_global

    return render_template(

        'testing.html',

        hasil_testing=hasil_testing,

        confusion=confusion,

        best_c=best_c_global,

        wordcloud_image=wordcloud_image

    )

@app.route(
    '/analisisTeks',
    methods=['GET', 'POST']
)
def analisis_teks():

    hasil = None
    input_user = ""

    if request.method == 'POST':

        input_user = request.form['text']

        # ====================================
        # PILIH MODEL
        # ====================================

        if os.path.exists(
            'model_svm_baru.pkl'
        ):

            model_path = (
                'model_svm_baru.pkl'
            )

        else:

            model_path = (
                'model_svm_terbaik_70.pkl'
            )

        model = joblib.load(
            model_path
        )

        # ====================================
        # PREPROCESSING
        # ====================================

        teks = cleaning_data(
            input_user
        )

        teks = lowercase_text(
            teks
        )

        teks = standardizing_text(
            teks
        )

        token = tokenizing_text(
            teks
        )

        token = stopword_removal(
            token
        )

        token = stemming_text(
            token
        )

        teks_final = ' '.join(
            token
        )

        # ====================================
        # PREDIKSI
        # ====================================

        prediksi = model.predict(
            [teks_final]
        )[0]

        if str(prediksi).lower() in [
            'positif',
            '1'
        ]:

            hasil = 'Positif'

        else:

            hasil = 'Negatif'

    return render_template(

        'analisisTeks.html',

        hasil=hasil,

        input_user=input_user

    )

# =====================================================
# RUN
# =====================================================

if __name__ == '__main__':

    app.run(debug=True)