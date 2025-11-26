import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_curve,
    auc,
    RocCurveDisplay
)
from sklearn.preprocessing import LabelBinarizer


data = pd.read_csv("data/Cellphone.csv") 

print("\n===== 5 Data Teratas =====")
print(data.head())


data['price_range'] = pd.qcut(data['Price'], q=4, labels=[0, 1, 2, 3])
print("\n===== 'price_range' column created successfully =====")
print(data[['Price', 'price_range']].head())


X = data.drop("price_range", axis=1)  # price_range: 0,1,2,3 (kelas)
y = data["price_range"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n===== AKURASI MODEL =====")
print("Akurasi:", accuracy)


print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))


cm = confusion_matrix(y_test, y_pred)
print("\n===== CONFUSION MATRIX =====")
print(cm)

plt.figure(figsize=(6, 4))
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix")
plt.colorbar()
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()


lb = LabelBinarizer()
y_test_binarized = lb.fit_transform(y_test)
y_prob = model.predict_proba(X_test)

plt.figure(figsize=(8, 6))

for i in range(y_prob.shape[1]):
    fpr, tpr, _ = roc_curve(y_test_binarized[:, i], y_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"Class {i} (AUC = {roc_auc:.3f})")

plt.plot([0, 1], [0, 1], "k--")
plt.title("ROC Curve - Random Forest")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

print("\n===== ROC & AUC SUKSES DIBUAT =====\n")