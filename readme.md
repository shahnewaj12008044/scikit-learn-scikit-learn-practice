# Scikit-learn Practice and Problem Solving

Scikit-learn from basics to advanced — theory notes and problem solving,
written while learning. Everything here runs offline with the datasets
that come with scikit-learn, no downloads needed.

## Setup

```bash
pip install scikit-learn
```

## How it is organised

### `theory/`
Short files, one topic each. Read them in order.

| File | Topic |
| --- | --- |
| `01-datasets-and-loading.py` | Bundled datasets: iris, wine, breast cancer, diabetes |
| `02-train-test-split.py` | Splitting data into train and test sets |
| `03-preprocessing-and-standardscaler.py` | StandardScaler, mean 0 and std 1 |
| `04-encoding-categorical-data.py` | One-hot and ordinal encoding |
| `05-linear-regression.py` | LinearRegression on the diabetes dataset |
| `06-logistic-regression.py` | LogisticRegression on breast cancer |
| `07-k-nearest-neighbours.py` | KNeighborsClassifier, k = 3 |
| `08-decision-trees.py` | DecisionTreeClassifier, depth and leaves |
| `09-random-forest.py` | RandomForestClassifier, feature importances |
| `10-support-vector-machines.py` | SVC with the rbf kernel |
| `11-k-means-clustering.py` | KMeans on made-up blobs |
| `12-model-evaluation-and-pipelines.py` | Accuracy, confusion matrix, cross-validation, Pipeline |

### `problem-solving/`
Problems with solutions. Each file has the problem at the top —
try it yourself first, then check the solution.

- `easy/` — load and describe a dataset, train/test split, first classifier, accuracy score, predict new data
- `medium/` — scaling vs no scaling, logistic regression on breast cancer, kNN with different k, tree depth, k-means on blobs
- `hard/` — pipeline + GridSearchCV, cross-validation of 3 models, regression metrics, end-to-end mini project

## How to run

```bash
python3 theory/01-datasets-and-loading.py
python3 problem-solving/easy/01-load-and-describe-dataset.py
```

Change the test values at the top of a file and run it again to see
how the output changes.
