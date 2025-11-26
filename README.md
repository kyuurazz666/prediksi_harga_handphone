📱 Prediksi Harga Smartphone Bekas Menggunakan Random Forest
UTS Pembelajaran Mesin – Machine Learning Web App

Proyek ini merupakan implementasi algoritma Random Forest untuk memprediksi harga smartphone bekas berdasarkan spesifikasi perangkat. Aplikasi dikembangkan menggunakan Python, Flask, dan dapat dideploy pada hosting gratis seperti Render atau Railway.

🚀 Fitur Utama

Preprocessing dataset Cellphone.csv

Training model Random Forest

Evaluasi model:

Classification Report

Confusion Matrix

ROC Curve & AUC Score

Web App berbasis Flask dengan input fitur smartphone

Interface HTML + CSS + JavaScript

Prediksi harga dalam kategori (Low, Mid, High)

Probabilitas untuk tiap kategori

Siap di-deploy secara gratis

📂 Struktur Folder Proyek
📦 smartphone-price-prediction
│
├── app.py
├── model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
│
├── static/
│   ├── style.css
│   └── script.js
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── dataset/
│   └── Cellphone.csv
│
└── utils/
    └── preprocess.py

📊 Dataset

Dataset yang digunakan: Cellphone.csv

Berisi fitur seperti:

Brand

Model

Storage

RAM

Camera

Battery

Condition

Price

Target (Y):
Kategori harga smartphone bekas: Low, Mid, High

🧠 Model Machine Learning

Model yang digunakan: Random Forest Classifier

Menghasilkan:

Akurasi model

Classification Report

Confusion Matrix

ROC & AUC

Model disimpan sebagai model.pkl

💻 Menjalankan Proyek di Lokal
1️⃣ Clone Repository
git clone https://github.com/username/smartphone-price-prediction.git
cd smartphone-price-prediction

2️⃣ Buat Virtual Environment
python -m venv venv
venv\Scripts\activate

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Jalankan Aplikasi
python app.py


Lalu buka browser:

http://127.0.0.1:5000

🌐 Deployment Gratis (Render / Railway)
🔹 1. Render Deployment Steps

Push project ke GitHub

Buka: https://render.com

New → Web Service

Pilih repo GitHub kamu

Atur:

Environment: Python

Build Command:

pip install -r requirements.txt


Start Command:

gunicorn app:app


Deploy

Pastikan:

Tambahkan file Procfile

web: gunicorn app:app

📦 requirements.txt

Pastikan file ini ada untuk deployment:

Flask
pandas
numpy
scikit-learn
gunicorn
matplotlib
seaborn
joblib
jinja2

🎨 Tampilan Web App

Aplikasi memiliki dua halaman:

1️⃣ index.html

Berisi form input fitur smartphone.

2️⃣ result.html

Berisi:

Hasil prediksi

Probabilitas

Tabel fitur yang dimasukkan

Tampilan modern dengan CSS

🧪 Evaluasi Model

Program Python menghasilkan:

✔ Classification Report

Berbasis precision, recall, f1-score

✔ Confusion Matrix

Visualisasi dalam bentuk heatmap

✔ ROC Curve

Menampilkan performa klasifikasi

✔ AUC Score

Area under curve dari model

Semua grafik otomatis tersimpan ke folder /static/.

📘 Cara Kerja Singkat

Dataset dibersihkan (preprocessing)

Fitur diskalakan

Random Forest dilatih

Model disimpan

Flask menerima input dari pengguna

Model memprediksi kategori harga

Hasil ditampilkan di browser

🧑‍💻 Teknologi yang Digunakan

Python

Flask

HTML

CSS

JavaScript

Random Forest

Scikit-Learn

Render Hosting
