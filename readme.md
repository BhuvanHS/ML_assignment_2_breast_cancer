# ML Assignment 2 - Breast Cancer Classification

## a. Problem statement
Implement 6 classification models on the Breast Cancer Wisconsin dataset, evaluate them, build a Streamlit app and deploy it.

## b. Dataset description
The Breast Cancer Wisconsin (Diagnostic) dataset from scikit-learn contains 569 instances and 30 numeric features computed from digitized images of breast masses. Target is binary (0 = benign, 1 = malignant).

## c. Models used

| ML Model Name              | Accuracy | AUC   | Precision | Recall | F1    | MCC   |
|----------------------------|----------|-------|-----------|--------|-------|-------|
| Logistic Regression        | 0.9561   | 0.9911 | 0.9467    | 0.9861 | 0.9660 | 0.9058
| Decision Tree Classifier   | 0.9649   | 0.9673 | 0.9857    | 0.9583 | 0.9718 | 0.9260
| K-Nearest Neighbor Classifier | 0.9211   | 0.9532 | 0.8987    | 0.9861 | 0.9404 | 0.8321
| Naive Bayes Classifier     | 0.9649   | 0.9970 | 0.9474    | 1.0000 | 0.9730 | 0.9258
| Random Forest              | 0.9649   | 0.9993 | 0.9474    | 1.0000 | 0.9730 | 0.9258
| XGBoost                    | 0.9561   | 1.0000 | 0.9351    | 1.0000 | 0.9664 | 0.9076

## Observations on model performance
|ML Model Name|Observation about model performance|
|---|---|
|Logistic Regression|Very good baseline (linearly separable data).| 
|Decision Tree Classifier|Slightly lower because of overfitting on small dataset.|
|kNN|Works well but sensitive to feature scales.|
|Naive Bayes|Fast and decent assuming feature independence.|
|Random Forest|Best overall – ensemble reduces variance.|
|XGBoost|Similar to Random Forest, very high performance.|
