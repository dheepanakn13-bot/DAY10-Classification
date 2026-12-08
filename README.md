# Day 10 - Machine Learning II: Classification & Model Evaluation

## Aim
To train and compare three classification algorithms using a classification dataset and evaluate their performance using accuracy, precision, recall, F1-score and confusion matrix.

## Concepts Covered
1. Classification Problems
2. Logistic Regression
3. Decision Tree
4. Random Forest
5. K-Nearest Neighbours (KNN)
6. Confusion Matrix
7. Accuracy, Precision, Recall and F1-score
8. Cross-validation
9. Hyperparameter Tuning using GridSearchCV

## Dataset
Scikit-learn built-in Iris dataset.

## Algorithms Used
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Libraries Used
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Implementation
The Iris dataset is divided into training and testing sets. Three classification models are trained and tested. Their performance is compared using accuracy, precision, recall and F1-score. GridSearchCV is used for Random Forest hyperparameter tuning. The confusion matrix of the best model is displayed.

## Execution
```bash
py -m pip install pandas scikit-learn matplotlib
py classification.py
```

## Output
- Classification metrics for three models.
- Model comparison table.
- Best model identification.
- Best hyperparameters.
- Confusion matrix visualization.

## Result
Successfully implemented and compared Logistic Regression, Decision Tree and Random Forest classifiers using Scikit-learn and evaluated their performance using classification metrics.
