# k-means clustering

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# 150 points around 3 centres, no labels given
X, _ = make_blobs(n_samples=150, centers=3, random_state=42)

model = KMeans(n_clusters=3, n_init=10, random_state=42)
model.fit(X)

print("cluster centres:")
print(model.cluster_centers_.round(2))
print("inertia:", round(model.inertia_, 2))


# Sample output:
# cluster centres:
# [[-2.7   8.9 ]
#  [-6.75 -6.89]
#  [ 4.58  2.14]]
# inertia: 283.6
