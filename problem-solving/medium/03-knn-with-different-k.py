# problem: try kNN with different values of k

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

for k in [1, 3, 5, 7, 9]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    print("k =", k, "accuracy:", round(model.score(X_test, y_test), 4))


# Sample output:
# k = 1 accuracy: 1.0
# k = 3 accuracy: 1.0
# k = 5 accuracy: 1.0
# k = 7 accuracy: 0.9667
# k = 9 accuracy: 1.0
