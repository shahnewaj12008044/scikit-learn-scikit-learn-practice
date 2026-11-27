# problem: compare 3 models with cross validation

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

iris = load_iris()
X, y = iris.data, iris.target

models = {
    "logistic regression": LogisticRegression(max_iter=1000),
    "kNN (k=3)": KNeighborsClassifier(n_neighbors=3),
    "decision tree": DecisionTreeClassifier(random_state=42),
}

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5)
    print(name, "mean:", round(scores.mean(), 4),
          "scores:", scores.round(4))


# Sample output:
# logistic regression mean: 0.9733 scores: [0.9667 1.     0.9333 0.9667 1.    ]
# kNN (k=3) mean: 0.9667 scores: [0.9667 0.9667 0.9333 0.9667 1.    ]
# decision tree mean: 0.9533 scores: [0.9667 0.9667 0.9    0.9333 1.    ]
