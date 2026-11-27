# model evaluation and pipelines

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("accuracy:", round(accuracy_score(y_test, pred), 4))
print("confusion matrix:")
print(confusion_matrix(y_test, pred))

# cross validation - 5 folds, each takes a turn as the test set
scores = cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=5)
print("cv scores:", scores.round(4))
print("cv mean:", round(scores.mean(), 4))

# pipeline - scaling + model as one step, so scaling never leaks
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000)),
])
pipe.fit(X_train, y_train)
print("pipeline accuracy:", round(pipe.score(X_test, y_test), 4))


# Sample output:
# accuracy: 1.0
# confusion matrix:
# [[10  0  0]
#  [ 0  9  0]
#  [ 0  0 11]]
# cv scores: [0.9667 1.     0.9333 0.9667 1.    ]
# cv mean: 0.9733
# pipeline accuracy: 1.0
