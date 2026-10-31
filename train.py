import csv
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

X, y = [], []
with open("data.csv") as f:
    for row in csv.reader(f):
        y.append(row[0])
        X.append([float(v) for v in row[1:]])
X, y = np.array(X), np.array(y)

print("Samples per gesture:", {g: int((y == g).sum()) for g in sorted(set(y))})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Test accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))
print("Confusion matrix (rows = true, columns = predicted):")
print(confusion_matrix(y_test, pred))

scores = cross_val_score(RandomForestClassifier(n_estimators=200, random_state=42), X, y, cv=5)
print("5-fold cross-validation accuracy:", scores.mean())

model.fit(X, y)
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)