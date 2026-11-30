# 🧠 AI & Machine Learning Engineering Portfolio

Welcome to my Machine Learning & Natural Language Processing repository. This repository showcases four end-to-end supervised learning and NLP pipelines built using **Python**, **Scikit-Learn**, **XGBoost**, **Imbalanced-Learn (SMOTE)**, and **NLTK**.

---

## 📁 Repository Structure

```text
├── Task-01-Iris-Classification/
│   └── iris_classification_pipeline.ipynb       # Multi-Class Classification (Logistic Regression & Decision Tree)
├── Task-02-Housing-Price-Prediction/
│   └── housing_price_regression.ipynb           # Continuous Regression & Regularization (OLS, Ridge, Lasso)
├── Task-03-Customer-Churn-Classifier/
│   └── customer_churn_classifier.ipynb          # Imbalanced Classification (SMOTE, Random Forest, XGBoost)
├── Task-04-NLP-Sentiment-Classification/
│   ├── sentiment_reviews.csv                    # Raw Customer Review Dataset
│   └── nlp_sentiment_classification.ipynb       # NLP Text Preprocessing, TF-IDF & Naive Bayes Classifier
└── README.md
```

---

## 🛠️ Completed Tasks & Pipelines Overview

| Task | Project Title | Algorithms & Techniques | Key Evaluation Metrics | Notebook |
| :--- | :--- | :--- | :--- | :--- |
| **Task 01** | **Multi-Class Benchmark Classification (Iris)** | `StandardScaler`, Logistic Regression, Decision Tree | Accuracy, Precision, Recall, F1-Score, Confusion Matrix | [View Notebook](./Task-01-Iris-Classification/iris_classification_pipeline.ipynb) |
| **Task 02** | **Real Estate Housing Price Prediction** | Feature Engineering, `GridSearchCV`, OLS, Ridge (L2), Lasso (L1) | RMSE, MAE, $R^2$ Score, Residual Error Analysis | [View Notebook](./Task-02-Housing-Price-Prediction/housing_price_regression.ipynb) |
| **Task 03** | **Predictive Customer Churn Classifier** | `OneHotEncoder`, SMOTE Oversampling, Random Forest, XGBoost | ROC-AUC (>80%), 5-Fold Cross-Validation, Feature Importance | [View Notebook](./Task-03-Customer-Churn-Classifier/customer_churn_classifier.ipynb) |
| **Task 04** | **NLP Sentiment Classification (TF-IDF)** | NLTK Tokenization & Lemmatization, `TfidfVectorizer`, Multinomial NB | Classification Accuracy, Confusion Matrix, Live Inference | [View Notebook](./Task-04-NLP-Sentiment-Classification/nlp_sentiment_classification.ipynb) |

---

## ✨ Technical Highlights

### 1. Multi-Class Benchmark Classification Pipeline (`Task-01-Iris-Classification`)
- Conducted exploratory feature analysis using **Seaborn Pairplots** across all three Iris species.
- Applied **80/20 stratified train-test splitting** and feature standardization via `StandardScaler()`.
- Benchmarked **Logistic Regression** and **Decision Tree** models with confusion matrix heatmaps and 2D decision boundary visualizations.

### 2. Real Estate Housing Price Prediction (`Task-02-Housing-Price-Prediction`)
- Engineered domain-specific interaction features (`rooms_per_household`, `bedrooms_per_room`, `population_per_household`) and imputed missing values via `SimpleImputer`.
- Tuned regularization hyperparameters ($\alpha$) for **Ridge (L2)** and **Lasso (L1)** models using 5-fold `GridSearchCV`.
- Evaluated continuous prediction accuracy using **RMSE, MAE, and $R^2$**, supported by Predicted vs. Actual scatter plots and residual error distributions.

### 3. Predictive Customer Churn Classifier (`Task-03-Customer-Churn-Classifier`)
- Cleaned and preprocessed telecom customer subscription data, converting `TotalCharges` to numeric and encoding categorical attributes with `OneHotEncoder`.
- Mitigated severe class imbalance strictly on the training split using **SMOTE** oversampling.
- Trained **Random Forest** and **XGBoost** ensemble classifiers, achieving **>80% ROC-AUC** and extracting the top 10 most influential churn predictors.

### 4. NLP Sentiment Classification on Customer Reviews (`Task-04-NLP-Sentiment-Classification`)
- Built a text cleaning pipeline using **Regex** and **NLTK** (lowercasing, punctuation/HTML stripping, stopword removal, and WordNet lemmatization).
- Extracted unigram and bigram numerical embeddings using `TfidfVectorizer(max_features=5000)`.
- Benchmarked **Multinomial Naive Bayes** and **Logistic Regression** classifiers and implemented an interactive `predict_sentiment()` helper function for live custom text testing.

---

## 🚀 How to Run Locally or in Google Colab

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/PasinduSehan/Multi_Class_Iris_Classification_Pipeline.git](https://github.com/PasinduSehan/Multi_Class_Iris_Classification_Pipeline.git)
   ```
2. **Install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn xgboost imbalanced-learn nltk matplotlib seaborn jupyter
   ```
3. **Launch any `.ipynb` notebook** in **Jupyter Notebook**, **VS Code**, or **Google Colab** and run all cells sequentially.