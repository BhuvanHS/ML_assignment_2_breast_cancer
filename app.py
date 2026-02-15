import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, matthews_corrcoef
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

st.title("Breast Cancer Classification - 6 Models")

feature_names = [
    'mean radius', 'mean texture', 'mean perimeter', 'mean area',
    'mean smoothness', 'mean compactness', 'mean concavity',
    'mean concave points', 'mean symmetry', 'mean fractal dimension',
    'radius error', 'texture error', 'perimeter error', 'area error',
    'smoothness error', 'compactness error', 'concavity error',
    'concave points error', 'symmetry error', 'fractal dimension error',
    'worst radius', 'worst texture', 'worst perimeter', 'worst area',
    'worst smoothness', 'worst compactness', 'worst concavity',
    'worst concave points', 'worst symmetry', 'worst fractal dimension'
]

# Load the 6 saved models
model_paths = {
    'Logistic Regression': 'model/logistic_regression.pkl',
    'Decision Tree Classifier': 'model/decision_tree_classifier.pkl',
    'K-Nearest Neighbor Classifier': 'model/k_nearest_neighbor_classifier.pkl',
    'Naive Bayes Classifier': 'model/naive_bayes_classifier.pkl',
    'Random Forest': 'model/random_forest.pkl',
    'XGBoost': 'model/xgboost.pkl'
}
models = {name: joblib.load(path) for name, path in model_paths.items()}

uploaded_file = st.file_uploader("Upload test CSV (must have same 30 features + 'target' column)", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Preview:", df.head())
    
    if 'target' not in df.columns:
        st.error("CSV must contain a column named 'target'")
    else:
        X_test = df[feature_names]
        y_test = df['target']
        
        model_name = st.selectbox("Choose Model", list(models.keys()))
        model = models[model_name]
        
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        mcc = matthews_corrcoef(y_test, y_pred)
        
        st.subheader("Evaluation Metrics")
        st.write(f"**Accuracy**: {acc:.4f}")
        st.write(f"**AUC**: {auc:.4f}")
        st.write(f"**Precision**: {prec:.4f}")
        st.write(f"**Recall**: {rec:.4f}")
        st.write(f"**F1 Score**: {f1:.4f}")
        st.write(f"**MCC**: {mcc:.4f}")
        
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
        st.pyplot(fig)