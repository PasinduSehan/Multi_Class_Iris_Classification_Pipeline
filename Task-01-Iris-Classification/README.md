# 🧠 Multi-Class Benchmark Classification Pipeline (Iris Dataset)

An end-to-end supervised Machine Learning classification pipeline built with **Python** and **Scikit-Learn** to benchmark multi-class classification performance on the classic **Iris Dataset**.

---

## 📁 Repository Structure

```text
├── Task-01-Iris-Classification/
│   └── iris_classification_pipeline.ipynb   # Complete Jupyter Notebook (EDA, Preprocessing, Training, Evaluation)
└── README.md
```

---

## 🛠️ Tech Stack & Libraries
* **Language:** Python 3
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (`StandardScaler`, `LogisticRegression`, `DecisionTreeClassifier`, `train_test_split`)
* **Visualization:** Matplotlib, Seaborn

---

## 🚀 Pipeline Workflow

1. **Exploratory Data Analysis (EDA):**
   * Loaded the Iris dataset (`150` samples, `4` numerical features, `3` target classes: *Setosa*, *Versicolor*, *Virginica*).
   * Visualized feature distributions and class separability using **Seaborn Pairplots**.
2. **Data Preprocessing & Splitting:**
   * Encoded categorical species labels using `LabelEncoder`.
   * Performed an **80/20 stratified train-test split** (`random_state=42`).
   * Applied feature normalization using **`StandardScaler()`** fitted strictly on the training set.
3. **Model Training & Benchmarking:**
   * Trained and compared **Logistic Regression** and **Decision Tree Classifier** models.
   * Evaluated models using **Accuracy, Precision, Recall, and F1-Score**.
4. **Visual Evaluation:**
   * Plotted **Confusion Matrix Heatmaps** for both models to inspect class-level predictions.
   * Visualized 2D **Decision Boundaries** across standardized petal dimensions (`petal_length` vs. `petal_width`).

---

## 📊 How to Run
1. Open `Task-01-Iris-Classification/iris_classification_pipeline.ipynb` in **Google Colab**, **Jupyter Notebook**, or **VS Code**.
2. Ensure required packages are installed (`pip install pandas numpy scikit-learn matplotlib seaborn`).
3. Run all cells sequentially to reproduce the metrics and plots.