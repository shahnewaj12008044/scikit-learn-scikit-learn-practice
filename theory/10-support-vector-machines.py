# support vector machines

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = SVC(kernel="rbf", random_state=42)
model.fit(X_train, y_train)

print("accuracy:", round(model.score(X_test, y_test), 4))


# Sample output:
# accuracy: 1.0
