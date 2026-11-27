# train test split

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X, y = iris.data, iris.target

# 80% for training, 20% for testing
# random_state fixes the shuffle so the split is the same every run
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)


# Sample output:
# (120, 4)
# (30, 4)
# (120,)
# (30,)
