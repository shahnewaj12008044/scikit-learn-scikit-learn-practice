# problem: tune an SVM with a pipeline and grid search

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC()),
])

# grid of settings to try - svc__ means "the svc step's setting"
grid = {
    "svc__C": [0.1, 1, 10],
    "svc__kernel": ["linear", "rbf"],
}
search = GridSearchCV(pipe, grid, cv=5)
search.fit(X_train, y_train)

print("best settings:", search.best_params_)
print("best cv score:", round(search.best_score_, 4))
print("test accuracy:", round(search.score(X_test, y_test), 4))


# Sample output:
# best settings: {'svc__C': 0.1, 'svc__kernel': 'linear'}
# best cv score: 0.9736
# test accuracy: 0.9825
