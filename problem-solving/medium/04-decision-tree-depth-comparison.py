# problem: how does tree depth change the result?

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

wine = load_wine()
X, y = wine.data, wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

for depth in [1, 2, 3, 5, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    train_acc = round(model.score(X_train, y_train), 4)
    test_acc = round(model.score(X_test, y_test), 4)
    print("depth:", depth, "train:", train_acc, "test:", test_acc)


# Sample output:
# depth: 1 train: 0.6408 test: 0.6667
# depth: 2 train: 0.9366 test: 0.8611
# depth: 3 train: 0.993 test: 0.9444
# depth: 5 train: 1.0 test: 0.9444
# depth: None train: 1.0 test: 0.9444
