# app.py

from flask import Flask, render_template, request, send_file
import pandas as pd
import joblib
import os

from preprocessing import *

# =====================================================
# MACHINE LEARNING
# =====================================================

from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# =====================================================
# INISIALISASI
# =====================================================

app = Flask(__name__)

# =====================================================
# LOAD MODEL
# =====================================================

model = joblib.load('model_svm_70.pkl')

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
    global nama_file_global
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

            # =========================================
            # TAMPILKAN DATA
            # =========================================

            hasil_preprocessing = df.head(10).to_dict(

                orient='records'

            )

    return render_template(

        'preprocessing.html',

        hasil=hasil_preprocessing,

        nama_file=nama_file_global,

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

    # =============================================
    # CEK FILE PREPROCESSING
    # =============================================

    if os.path.exists(path_preprocessing):

        df = pd.read_csv(

            path_preprocessing

        )

        # =========================================
        # TAMPILKAN DATA
        # =========================================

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

            # =====================================
            # NILAI C
            # =====================================

            c_value = float(

                request.form.get('c_value')

            )

            # =====================================
            # FITUR DAN LABEL
            # =====================================

            X = df['Stemming']

            y = df['Kategori']

            # =====================================
            # CEK JUMLAH KELAS
            # =====================================

            jumlah_kelas = y.nunique()

            if jumlah_kelas < 2:

                hasil_training = '''

Dataset harus memiliki
minimal 2 label berbeda

'''

            else:

                # =================================
                # TF-IDF
                # =================================

                tfidf = TfidfVectorizer()

                X_tfidf = tfidf.fit_transform(X)

                # =================================
                # SPLIT DATA
                # =================================

                X_train, X_test, y_train, y_test = train_test_split(

                    X_tfidf,
                    y,
                    test_size=0.3,
                    random_state=42

                )

                # =================================
                # MODEL SVM
                # =================================

                model = SVC(

                    kernel='linear',
                    C=c_value

                )

                # =================================
                # TRAINING
                # =================================

                model.fit(

                    X_train,
                    y_train

                )

                # =================================
                # SIMPAN MODEL
                # =================================

                joblib.dump(

                    model,
                    'model_svm_baru.pkl'

                )

                # =================================
                # HASIL
                # =================================

                hasil_training = f'''

Training berhasil

Nilai C : {c_value}

Jumlah data training : {X_train.shape[0]}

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

    hasil_validation = {}

    best_c = None

    best_accuracy = 0

    path_preprocessing = os.path.join(

        app.config['UPLOAD_FOLDER'],
        'hasil_preprocessing.csv'

    )

    # =============================================
    # CEK FILE PREPROCESSING
    # =============================================

    if os.path.exists(path_preprocessing):

        df = pd.read_csv(

            path_preprocessing

        )

        # =========================================
        # JIKA BUTTON VALIDATION DIKLIK
        # =========================================

        if request.method == 'POST':

            # =====================================
            # FITUR DAN LABEL
            # =====================================

            X = df['Stemming']

            y = df['Kategori']

            # =====================================
            # TF-IDF
            # =====================================

            tfidf = TfidfVectorizer()

            X_tfidf = tfidf.fit_transform(X)

            # =====================================
            # SPLIT DATA
            # =====================================

            X_train, X_test, y_train, y_test = train_test_split(

                X_tfidf,
                y,
                test_size=0.3,
                random_state=42

            )

            # =====================================
            # LIST NILAI C
            # =====================================

            daftar_c = [0.1, 1, 10, 100]

            # =====================================
            # VALIDATION
            # =====================================

            for c in daftar_c:

                model = SVC(

                    kernel='linear',
                    C=c

                )

                # training
                model.fit(

                    X_train,
                    y_train

                )

                # prediksi
                y_pred = model.predict(

                    X_test

                )

                # accuracy
                acc = accuracy_score(

                    y_test,
                    y_pred

                )

                # simpan accuracy
                hasil_validation[c] = round(

                    acc * 100,
                    2

                )

                # model terbaik
                if acc > best_accuracy:

                    best_accuracy = acc

                    best_c = c

    return render_template(

        'validation.html',

        hasil_validation=hasil_validation,

        best_c=best_c

    )
# =====================================================
# RUN FLASK
# =====================================================

if __name__ == '__main__':

    app.run(debug=True)