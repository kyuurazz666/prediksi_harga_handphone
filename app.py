import os
import time
import pickle
from io import BytesIO

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ---------- Config ----------
DATA_PATH = "data/Cellphone.csv" 
MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"
CLASSES_PATH = "classes.pkl"
STATIC_IMG_DIR = os.path.join("static", "images")
os.makedirs(STATIC_IMG_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "replace-with-a-random-secret"

# ---------- Utility functions ----------
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    # Pilih fitur numerik yang relevan 
    # Columns found in dataset: ['Product_id','Price','Sale','weight','resoloution','ppi',
    # 'cpu core','cpu freq','internal mem','ram','RearCam','Front_Cam','battery','thickness']
    # Kita gunakan fitur numerik selain Product_id dan Price (target)
    cols = ['Sale','weight','resoloution','ppi','cpu core','cpu freq','internal mem','ram','RearCam','Front_Cam','battery','thickness']
    X = df[cols].copy()
    # Jika ada missing values -> fill with median
    X = X.fillna(X.median())
    # Ensure numeric types
    X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
    y_raw = df['Price'].copy().astype(float)

    # Create classification bins for Price (Low / Medium / High)
    # You can adjust bins; here we use tertiles (quantiles)
    bins = np.quantile(y_raw, [0, 0.33, 0.66, 1.0])
    
    # If bins have duplicates (many same price), adjust to unique edges
    bins = np.unique(bins)
    if len(bins) < 4:
        # fallback to fixed bins
        bins = [y_raw.min()-1, y_raw.median(), y_raw.mean(), y_raw.max()+1]

    labels = ['Low', 'Medium', 'High'][:len(bins)-1]
    y = pd.cut(y_raw, bins=bins, labels=labels, include_lowest=True)
    # If any NA after cut, fill with 'Low' as fallback

    # pastikan y adalah category
    y = y.astype('category')

    # jika 'Low' sudah ada, jangan ditambah lagi
    if 'Low' not in y.cat.categories:
        y = y.cat.add_categories(['Low'])

    # isi nilai NaN dengan Low
    y = y.fillna('Low')


    return X, y, labels

def train_and_evaluate(X, y, random_state=42):
    t0 = time.time()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=random_state, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    clf.fit(X_train_scaled, y_train)

    train_acc = clf.score(X_train_scaled, y_train)
    test_acc = clf.score(X_test_scaled, y_test)

    # Predictions
    y_pred = clf.predict(X_test_scaled)

    # Classification report & confusion matrix
    clf_report = classification_report(y_test, y_pred, output_dict=False)
    cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)

    # ROC & AUC (multiclass -> One-vs-Rest)
    classes = clf.classes_
    y_test_b = label_binarize(y_test, classes=classes)
    if y_test_b.shape[1] == 1:
        # binary case
        y_test_b = np.hstack([1 - y_test_b, y_test_b])
    y_score = clf.predict_proba(X_test_scaled)
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i, cls in enumerate(classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_b[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    # macro
    all_fpr = np.unique(np.concatenate([fpr[i] for i in fpr]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in fpr:
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= len(fpr)
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    elapsed = time.time() - t0

    # Save model, scaler, classes
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(list(classes), CLASSES_PATH)

    results = {
        "clf": clf,
        "scaler": scaler,
        "classes": classes,
        "train_acc": train_acc,
        "test_acc": test_acc,
        "classification_report": clf_report,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": roc_auc,
        "elapsed": elapsed
    }
    return results

def plot_confusion_matrix(cm, classes, out_path):
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_roc(fpr, tpr, roc_auc, classes, out_path):
    plt.figure(figsize=(7,6))
    # plot each class ROC
    for i, cls in enumerate(classes):
        plt.plot(fpr[i], tpr[i], lw=2, label=f'ROC {cls} (AUC = {roc_auc[i]:.2f})')
    # plot macro
    plt.plot(fpr["macro"], tpr["macro"], color='navy', lw=2, linestyle='--', label=f'Macro ROC (AUC = {roc_auc["macro"]:.2f})')
    plt.plot([0,1], [0,1], 'k--', lw=1)
    plt.xlim([0.0,1.0])
    plt.ylim([0.0,1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Multi-class')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def ensure_model_loaded():
    """Load existing model and scaler if present, otherwise train on the dataset."""
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(CLASSES_PATH):
        clf = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        classes = joblib.load(CLASSES_PATH)
        return clf, scaler, classes
    else:
        # Train now
        df = load_data()
        X, y, _ = preprocess(df)
        res = train_and_evaluate(X, y)
        return res['clf'], res['scaler'], res['classes']

# ---------- Routes ----------
@app.route("/")
def index():
    # load model info to show available features
    df = load_data()
    X, y, labels = preprocess(df)
    feature_names = X.columns.tolist()
    feature_names = X.columns.tolist()
    return render_template("index.html", features=feature_names)

@app.route("/train", methods=["GET"])
def train():
    df = load_data()
    X, y, labels = preprocess(df)
    results = train_and_evaluate(X, y)
    # plots
    cm_path = os.path.join(STATIC_IMG_DIR, "confusion_matrix.png")
    roc_path = os.path.join(STATIC_IMG_DIR, "roc_curve.png")
    plot_confusion_matrix(results['confusion_matrix'], results['classes'], cm_path)
    plot_roc(results['fpr'], results['tpr'], results['roc_auc'], results['classes'], roc_path)

    # Pass metrics to template
    return render_template("train_result.html",
                           train_acc=results['train_acc'],
                           test_acc=results['test_acc'],
                           elapsed=results['elapsed'],
                           classes=results['classes'],
                           classification_report=results['classification_report'],
                           cm_image=url_for('static', filename=f'images/confusion_matrix.png'),
                           roc_image=url_for('static', filename=f'images/roc_curve.png'))

@app.route("/predict", methods=["POST"])
def predict():
    # ensure model loaded
    clf, scaler, classes = ensure_model_loaded()
    # get features from form
    df = load_data()
    X_all, _, _ = preprocess(df)
    feature_names = X_all.columns.tolist()
    input_vals = []
    for f in feature_names:
        val = request.form.get(f)
        try:
            val = float(val)
        except:
            val = 0.0
        input_vals.append(val)
    X_input = np.array(input_vals).reshape(1, -1)
    X_input_scaled = scaler.transform(X_input)
    pred = clf.predict(X_input_scaled)[0]
    proba = clf.predict_proba(X_input_scaled)[0]
    # build dict of class:prob
    prob_dict = {cls: float(p) for cls, p in zip(clf.classes_, proba)}
    return render_template("result.html", prediction=pred, probabilities=prob_dict, features=feature_names, values=input_vals)

@app.route('/download_model')
def download_model():
    if os.path.exists(MODEL_PATH):
        return send_from_directory(".", MODEL_PATH, as_attachment=True)
    else:
        flash("Model tidak ditemukan, silakan train dahulu.")
        return redirect(url_for('index'))

if __name__ == "__main__":
    app.run(debug=True)