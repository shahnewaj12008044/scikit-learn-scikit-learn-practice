# problem: cluster blobs with k-means and count the sizes

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
import numpy as np

X, _ = make_blobs(n_samples=150, centers=3, random_state=42)

model = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = model.fit_predict(X)

print("cluster sizes:", np.bincount(labels))
print("inertia:", round(model.inertia_, 2))
print("centres:")
print(model.cluster_centers_.round(2))


# Sample output:
# cluster sizes: [50 50 50]
# inertia: 283.6
# centres:
# [[-2.7   8.9 ]
#  [-6.75 -6.89]
#  [ 4.58  2.14]]
