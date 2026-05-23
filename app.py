# app.py

from flask import Flask, render_template, request, send_file

import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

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
# FOLDER UPLOAD
# =====================================================

UPLOAD_FOLDER = 'uploads'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =====================================================
# VARIABLE GLOBAL
# =====================================================

csv_path_global = None
nama_file_global = None
hasil_preprocessing_global = None

best_model_global = None
best_c_global = None

# =====================================================
# HOME
# =====================================================

@app.route('/', methods=['GET', 'POST'])

def home():

    global csv_path_global
    global nama_file_global

    dataset_tampil = []

    if request.method == 'POST':

        # =============================================
        # UPLOAD FILE
        # =============================================

        file = request.files.get('file')

        if file and file.filename != '':

            if file.filename.endswith('.csv'):

                nama_file_global = file.filename

                csv_path_global = os.path.join(

                    app.config['UPLOAD_FOLDER'],
                    nama_file_global

                )

                file.save(csv_path_global)

        # =============================================
        # TAMPILKAN DATASET
        # =============================================

        if csv_path_global and os.path.exists(csv_path_global):

            df = pd.read_csv(

                csv_path_global,
                sep=';',
                encoding='latin1',
                engine='python'

            )

            jumlah = int(

                request.form.get('jumlah', 5)

            )

            dataset_tampil = df.head(jumlah).to_dict(

                orient='records'

            )

    return render_template(

        'home.html',

        dataset=dataset_tampil,

        nama_file=nama_file_global

    )

# =====================================================
# PREPROCESSING
# =====================================================

@app.route('/preprocessing', methods=['GET', 'POST'])

def preprocessing():

    global csv_path_global
    global hasil_preprocessing_global

    hasil_preprocessing = []

    proses = None

    if csv_path_global and os.path.exists(csv_path_global):

        df = pd.read_csv(

            csv_path_global,
            sep=';',
            encoding='latin1',
            engine='python'

        )

        # =============================================
        # POST
        # =============================================

        if request.method == 'POST':

            proses = request.form.get('proses')

            # =========================================
            # CLEANING
            # =========================================

            if proses == 'cleaning':

                df['Hasil'] = df['Review'].apply(

                    cleaning_data

                )

            # =========================================
            # LOWERCASING
            # =========================================

            elif proses == 'lowercasing':

                df['Hasil'] = df['Review'].apply(

                    lowercase_text

                )

            # =========================================
            # STANDARIZING
            # =========================================

            elif proses == 'standarizing':

                df['Hasil'] = df['Review'].apply(

                    standardizing_text

                )

            # =========================================
            # TOKENIZING
            # =========================================

            elif proses == 'tokenizing':

                df['Hasil'] = df['Review'].apply(

                    lambda x: ' '.join(

                        tokenizing_text(x)

                    )

                )

            # =========================================
            # STOPWORDS
            # =========================================

            elif proses == 'stopwords':

                df['Token'] = df['Review'].apply(

                    tokenizing_text

                )

                df['Hasil'] = df['Token'].apply(

                    lambda x: ' '.join(

                        stopword_removal(x)

                    )

                )

            # =========================================
            # STEMMING
            # =========================================

            elif proses == 'stemming':

                df['Token'] = df['Review'].apply(

                    tokenizing_text

                )

                df['Hasil'] = df['Token'].apply(

                    lambda x: ' '.join(

                        stemming_text(x)

                    )

                )

            # =========================================
            # START ALL
            # =========================================

            elif proses == 'startall':

                df = preprocessing_text(df)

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
                encoding='utf-8-sig'

            )

            hasil_preprocessing_global = hasil_csv

            hasil_preprocessing = df.head(10).to_dict(

                orient='records'

            )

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
# TRAINING
# =====================================================

@app.route('/training', methods=['GET', 'POST'])

def training():

    hasil_training = None

    data_training = []

    path_preprocessing = os.path.join(

        app.config['UPLOAD_FOLDER'],
        'hasil_preprocessing.csv'

    )

    if os.path.exists(path_preprocessing):

        df = pd.read_csv(path_preprocessing)

        jumlah = 5

        if request.method == 'POST':

            jumlah = int(

                request.form.get('jumlah', 5)

            )

        data_training = df.head(jumlah).to_dict(

            orient='records'

        )

        # =========================================
        # START TRAINING
        # =========================================

        if request.method == 'POST':

            c_value = float(

                request.form.get('c_value')

            )

            # =====================================
            # FITUR DAN LABEL
            # =====================================

            X = df['Stemming']

            y = df['Kategori']

            # =====================================
            # LABEL ENCODER
            # =====================================

            le = LabelEncoder()

            y = le.fit_transform(y)

            # =====================================
            # SPLIT DATA
            # =====================================

            X_train, x_temp, y_train, y_temp = train_test_split(

                X,
                y,

                test_size=0.2,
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

            hasil_training = f'''

Training berhasil

Nilai C : {c_value}

Jumlah Data Training : {X_train.shape[0]}

Model berhasil disimpan
menjadi model_svm_baru.pkl

'''

    return render_template(

        'training.html',

        hasil_training=hasil_training,

        data_training=data_training

    )

# =====================================================
# VALIDATION
# =====================================================

@app.route('/validation', methods=['GET', 'POST'])

def validation():

    global best_model_global
    global best_c_global

    hasil_validation = {}

    best_c = None

    best_f1 = 0

    path_preprocessing = os.path.join(

        app.config['UPLOAD_FOLDER'],
        'hasil_preprocessing.csv'

    )

    if os.path.exists(path_preprocessing):

        df = pd.read_csv(path_preprocessing)

        if request.method == 'POST':

            # =====================================
            # FITUR DAN LABEL
            # =====================================

            X = df['Stemming']

            y = df['Kategori']

            # =====================================
            # LABEL ENCODER
            # =====================================

            le = LabelEncoder()

            y = le.fit_transform(y)

            # =====================================
            # SPLIT DATA
            # =====================================

            X_train, x_temp, y_train, y_temp = train_test_split(

                X,
                y,

                test_size=0.2,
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

    return render_template(

        'validation.html',

        hasil_validation=hasil_validation,

        best_c=best_c,
        best_f1=round(best_f1 * 100, 2)

    )


# =====================================================
# TESTING
# =====================================================

@app.route('/testing', methods=['GET', 'POST'])

def testing():

    hasil_testing = None

    confusion = None

    if request.method == 'POST':

        path_preprocessing = os.path.join(

            app.config['UPLOAD_FOLDER'],
            'hasil_preprocessing.csv'

        )

        if os.path.exists(path_preprocessing):

            df = pd.read_csv(path_preprocessing)

            # =====================================
            # FITUR DAN LABEL
            # =====================================

            X = df['Stemming']

            y = df['Kategori']

            # =====================================
            # LABEL ENCODER
            # =====================================

            le = LabelEncoder()

            y = le.fit_transform(y)

            # =====================================
            # SPLIT DATA
            # =====================================

            X_train, x_temp, y_train, y_temp = train_test_split(

                X,
                y,

                test_size=0.2,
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

            confusion = confusion_matrix(

                y_test,
                y_pred,
                labels=[0,1]
                

            )
            # =====================================
            # WORDCLOUD
            # =====================================

            all_text = ' '.join(df['Stemming'])

            wordcloud = WordCloud(

                width=800,
                height=400,
                background_color='white'

            ).generate(all_text)

            wordcloud_path = os.path.join(

                'static',
                'wordcloud.png'

            )

            wordcloud.to_file(wordcloud_path)

            
            hasil_testing = {

                'accuracy': round(accuracy * 100, 2),
                'precision': round(precision * 100, 2),
                'recall': round(recall * 100, 2),
                'f1': round(f1 * 100, 2)

            }

    return render_template(

        'testing.html',

        hasil_testing=hasil_testing,

        confusion=confusion,

        best_c=best_c_global,
        wordcloud_image='wordcloud.png'

    )

# =====================================================
# RUN
# =====================================================

if __name__ == '__main__':

    app.run(debug=True)