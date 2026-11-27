# problem: fit your first classifier and check its predictions

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test[:5])
print("predicted:", pred)
print("actual:   ", y_test[:5])


# Sample output:
# predicted: [1 0 2 1 1]
# actual:    [1 0 2 1 1]
