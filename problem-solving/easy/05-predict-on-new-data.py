# problem: predict the class of new flowers

from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()
X, y = iris.data, iris.target

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

# two new flowers, same 4 measurements as iris
new_flowers = [
    [5.1, 3.5, 1.4, 0.2],  # looks like a setosa
    [6.3, 3.3, 6.0, 2.5],  # looks like a virginica
]

pred = model.predict(new_flowers)
for flower, p in zip(new_flowers, pred):
    print(flower, "->", iris.target_names[p])


# Sample output:
# [5.1, 3.5, 1.4, 0.2] -> setosa
# [6.3, 3.3, 6.0, 2.5] -> virginica
