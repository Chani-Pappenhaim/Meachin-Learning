# Machine Learning Models

A collection of Jupyter notebooks implementing classical machine learning models for classification, clustering, and regression, organized by task type.

## Structure

```
סיווג/       (Classification)
  ├── decision_tree.ipynb
  ├── knn.ipynb
  ├── logistic_regression.ipynb
  ├── random_forest.ipynb
  ├── svm.ipynb
  ├── tree.ipynb
  ├── clean_date.ipynb
  ├── kmeans.ipynb
  └── Titanic-Dataset.csv / Titanic-Relevant.csv

אשכול/       (Clustering)
  ├── dbscan.ipynb
  ├── kmeans.ipynb
  ├── normalize_avocado.ipynb
  └── Avocado-Dataset.csv / Avocado-Relevant.csv

רגרסיה/      (Regression)
  ├── linear_regression.ipynb
  ├── knn.ipynb
  ├── random_forest.ipynb
  ├── svm.ipynb
  ├── tree.ipynb
  ├── normalize_avocado.ipynb
  └── Avocado-Dataset.csv / Avocado-Relevant.csv

normalize_data.py
```

## What's inside

- **Classification** — decision trees, KNN, logistic regression, random forest, and SVM applied to the Titanic dataset (survival prediction).
- **Clustering** — K-Means and DBSCAN applied to the Avocado dataset, including data normalization as a preprocessing step.
- **Regression** — linear regression, KNN, random forest, and SVM applied to Avocado price prediction.
- **normalize_data.py** — a standalone preprocessing script that loads the Avocado dataset and normalizes numeric columns (price, volume, bag counts) using scikit-learn's `StandardScaler`.

## Tech stack

Python · pandas · NumPy · scikit-learn · Jupyter Notebook

## Running

Open any notebook in Jupyter:

```bash
pip install pandas numpy scikit-learn jupyter
jupyter notebook
```

Each notebook is self-contained and loads its dataset from the relative path shown in the structure above.
