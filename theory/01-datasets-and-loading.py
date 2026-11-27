# datasets and loading data

from sklearn.datasets import load_iris, load_wine

# iris is the classic small dataset - 150 flowers, 4 measurements
iris = load_iris()
print(iris.data.shape)  # (rows, columns)
print(iris.feature_names)
print(iris.target_names)
print(iris.data[0])  # first flower
print(iris.target[0])  # its class, 0 = setosa

# wine dataset - 178 samples, 13 measurements, 3 classes
wine = load_wine()
print(wine.data.shape)
print(wine.target_names)


# Sample output:
# (150, 4)
# ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
# ['setosa' 'versicolor' 'virginica']
# [5.1 3.5 1.4 0.2]
# 0
# (178, 13)
# ['class_0' 'class_1' 'class_2']
