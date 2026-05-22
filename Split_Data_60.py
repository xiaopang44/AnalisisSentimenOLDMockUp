X = df['Stemming']
y = df['Kategori']
 
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(y)
 
 
#pembagian dataset
from sklearn.model_selection import train_test_split
 
X_train, x_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size = 0.4,
    random_state = 42,
    stratify = y
)
 
X_val, X_test, y_val, y_test = train_test_split(
    x_temp, y_temp,
    test_size = 0.5,
    random_state = 42,
    stratify= y_temp
)
print(f"Training  :  {X_train.shape[0]}")
print(f"Validasi  :  {X_val.shape[0]}")
print(f"Testing   :  {X_test.shape[0]}")
 
#Proporsi data positif dan negatif untuk tiap pembagian data
print("Training : ", pd.Series(y_train).value_counts(normalize=True))
print("Validasi : ", pd.Series(y_val).value_counts(normalize=True))
print("Testing  : ", pd.Series(y_test).value_counts(normalize=True))
 
#Reset Index
X_train.reset_index(drop=True, inplace=True)
X_val.reset_index(drop=True, inplace=True)
X_test.reset_index(drop=True, inplace=True)
y_train = pd.Series(y_train).reset_index(drop=True)
y_val = pd.Series(y_val).reset_index(drop=True)
y_test = pd.Series(y_test).reset_index(drop=True)
 
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
 
#Pipeline TF-IDF
pipeline_svm = Pipeline([
    ('tfidf', TfidfVectorizer(
        norm ='l2',
        sublinear_tf = True,
        ngram_range = (1,2),
        max_features = 10000
    )),
    ('svm', SVC(
        kernel = 'linear',
        C = 1.0,
        class_weight = 'balanced',
        random_state = 42,
    ))
 
])
 
#Training
pipeline_svm.fit(X_train, y_train)
 
#Prediksi
y_val_pred = pipeline_svm.predict(X_val)
 
print(f"Akurasi Baseline (sebelum tuning): {accuracy_score(y_val, y_val_pred):.4f}")
 
parameter_grid = {
    'tfidf__ngram_range':[(1,2), (1,3)],
    'tfidf__max_features':[10000, 20000],
    'tfidf__min_df':[1,2,3],
    'tfidf__max_df':[0.85,0.90,1.0],
 
    'svm__C':[0.1,1,10],
    'svm__class_weight': [
        'balanced',
    ]
}
 
from sklearn.model_selection import GridSearchCV
 
grid_search = GridSearchCV(
    estimator = pipeline_svm,
    param_grid = parameter_grid,
    cv = 5,
    scoring = 'f1_macro',
    n_jobs = -1,
    verbose = 1
)
 
grid_search.fit(X_train, y_train)
 
best_model = grid_search.best_estimator_
print("Parameter Terbaik:", grid_search.best_params_)
print("Scrore CV Terbaik:", grid_search.best_score_)
 
 
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
 
y_test_pred = best_model.predict(X_test)
y_val_pred_best = best_model.predict(X_val)
 
print(classification_report(y_test, y_test_pred, target_names=['Negatif', 'Positif']))
print(confusion_matrix(y_test, y_test_pred))
 
#Evaluasi
print(f"Akurasi Validasi : {accuracy_score(y_val, y_val_pred_best):.4f}")
print(f"Akurasi Testing : {accuracy_score(y_test, y_test_pred):.4f}")
 