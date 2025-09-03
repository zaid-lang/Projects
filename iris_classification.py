"""
Iris Flower Classification using Random Forest
---------------------------------------------
This script trains a machine learning model on the Iris dataset
to classify flowers into three species:
    - Iris-setosa
    - Iris-versicolor
    - Iris-virginica
"""

# ---------------------------
# 1. Import libraries
# ---------------------------
import pandas as pd
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")

# ---------------------------
# 2. Load the Iris dataset
# ---------------------------
df = pd.read_csv("Iris.csv")
print("Sample Data:\n", df.head(), "\n")

# ---------------------------
# 3. Split features and target
# ---------------------------
X = df.drop(["Id", "Species"], axis=1)  # Features
y = df["Species"]                       # Target labels

# ---------------------------
# 4. Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# 5. Train Random Forest model
# ---------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ---------------------------
# 6. Predictions
# ---------------------------
y_pred = model.predict(X_test)

# ---------------------------
# 7. Evaluation
# ---------------------------
print("✅ Model Evaluation")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ---------------------------
# 8. Sample predictions
# ---------------------------
print("\n✅ Sample Predictions:")
print("Predicted:", model.predict(X_test[:10]))
print("Actual:   ", y_test[:10].values)
