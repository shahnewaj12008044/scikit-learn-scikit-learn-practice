# decision trees

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

print("accuracy:", round(model.score(X_test, y_test), 4))
print("depth:", model.get_depth())
print("leaves:", model.get_n_leaves())


# Sample output:
# accuracy: 1.0
# depth: 6
# leaves: 10
