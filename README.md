# Land Cover Classification using Machine Learning

## Overview

This project focuses on **multi-class land-cover classification** using numerical feature data. The objective is to classify each sample into one of six land-cover categories:

* Farm
* Orchard
* Grass
* Forest
* Water
* Impervious

The project explores a classical machine learning approach combining **feature selection, feature engineering, and Logistic Regression** to model the relationship between the input features and land-cover classes.

## Approach

The main idea of the project was to enhance a relatively simple classifier through **feature engineering and transformation** rather than directly relying on a complex model.

### Feature Selection

Low-variance features were removed using `VarianceThreshold` with a threshold of `0.01`.

This reduces features that provide very little variation across the dataset and helps focus the model on more informative input dimensions.

### Feature Scaling

The selected features were standardized using `StandardScaler`.

This ensures that features with different numerical scales contribute more appropriately to the model.

### Polynomial Feature Engineering

A major part of the approach was the use of **third-degree polynomial features**.

```python
PolynomialFeatures(
    degree=3,
    interaction_only=False,
    include_bias=False
)
```

This expands the original feature space by introducing:

* Higher-order terms
* Pairwise feature interactions
* Higher-order interactions

The motivation was to allow Logistic Regression to capture more complex relationships between the features and the land-cover classes.

### Classification

A **Logistic Regression** classifier was used as the final classification model:

```python
LogisticRegression(
    C=0.1,
    solver="lbfgs",
    max_iter=10000
)
```

The model was trained and evaluated using an **80:20 train-validation split** with `random_state=42`.

## Results

The model achieved the following validation performance:

| Metric            |      Score |
| ----------------- | ---------: |
| Accuracy          | **93.81%** |
| Weighted F1-score | **93.51%** |

The results show that the combination of **feature selection + standardization + degree-3 polynomial feature expansion + Logistic Regression** provides strong performance for this classification problem.

## Prediction

After validation, the trained preprocessing transformations and classifier were applied to the unseen test dataset.

The predicted class labels were converted back to their original land-cover categories and formatted into the required submission structure.

The final predictions were saved as:

```text
Y_submission.csv
```

## Pipeline

```text
Numerical Features
        ↓
Low-Variance Feature Removal
        ↓
Feature Standardization
        ↓
Degree-3 Polynomial Feature Expansion
        ↓
Logistic Regression
        ↓
Land-Cover Classification
```

## Technologies

* Python
* NumPy
* Pandas
* Scikit-learn

## Key Idea

Rather than using a highly complex classifier, this project investigates how **careful feature transformation can increase the expressive power of a relatively simple model**.

The degree-3 polynomial expansion enables Logistic Regression to model non-linear relationships and interactions present in the original feature space.
