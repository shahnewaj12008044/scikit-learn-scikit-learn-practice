# problem: split a dataset into train and test sets

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import numpy as np

wine = load_wine()
X, y = wine.data, wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1)

print("train:", X_train.shape, "test:", X_test.shape)
print("train classes:", np.bincount(y_train))
print("test classes:", np.bincount(y_test))


# Sample output:
# train: (142, 13) test: (36, 13)
# train classes: [45 58 39]
# test classes: [14 13  9]
