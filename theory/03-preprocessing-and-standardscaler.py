# preprocessing and standard scaler

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import numpy as np

iris = load_iris()
X = iris.data

print("before scaling:")
print("mean:", np.round(X.mean(axis=0), 2))
print("std: ", np.round(X.std(axis=0), 2))

# scaler makes every feature mean 0 and std 1
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("after scaling:")
print("mean:", np.round(X_scaled.mean(axis=0), 2))
print("std: ", np.round(X_scaled.std(axis=0), 2))


# Sample output:
# before scaling:
# mean: [5.84 3.06 3.76 1.2 ]
# std:  [0.83 0.43 1.76 0.76]
# after scaling:
# mean: [-0. -0. -0. -0.]
# std:  [1. 1. 1. 1.]
