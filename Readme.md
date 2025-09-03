# 🌸 Iris Flower Classification (Random Forest)

This project demonstrates a **Machine Learning classification model** using the famous [Iris dataset] 
The model classifies iris flowers into three species based on their sepal and petal measurements:

- **Iris-setosa**
- **Iris-versicolor**
- **Iris-virginica**

---

## 📂 Project Files
- `iris_classification.py` → Main Python code for training and testing the model.
- `Iris.csv` → Dataset used for training/testing.
- `README.md` → Explanation of the project.

---

## ⚙️ How It Works
1. Load the dataset (`Iris.csv`).
2. Split the data into:
   - **Features (X):** Sepal length, sepal width, petal length, petal width.
   - **Target (y):** Flower species.
3. Divide dataset into **80% training** and **20% testing** using `train_test_split`.
4. Train a **Random Forest Classifier** with 100 trees.
5. Test the model on unseen data.
6. Display accuracy, classification report, confusion matrix, and sample predictions.

---

## ▶️ Run the Project
1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/iris-classification.git
   cd iris-classification
