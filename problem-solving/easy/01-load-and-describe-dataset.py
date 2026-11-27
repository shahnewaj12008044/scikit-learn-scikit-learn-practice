# problem: load a dataset and describe it

from sklearn.datasets import load_iris
import numpy as np

iris = load_iris()
X, y = iris.data, iris.target

print("shape:", X.shape)
print("features:", iris.feature_names)
print("classes:", iris.target_names)
print("first 3 rows:")
print(X[:3])
print("samples per class:", np.bincount(y))


# Sample output:
# shape: (150, 4)
# features: ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
# classes: ['setosa' 'versicolor' 'virginica']
# first 3 rows:
# [[5.1 3.5 1.4 0.2]
#  [4.9 3.  1.4 0.2]
#  [4.7 3.2 1.3 0.2]]
# samples per class: [50 50 50]
