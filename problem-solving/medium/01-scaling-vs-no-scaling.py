# problem: does scaling change the result for kNN?

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# kNN without scaling
plain = KNeighborsClassifier(n_neighbors=5)
plain.fit(X_train, y_train)
print("no scaling:", round(plain.score(X_test, y_test), 4))

# kNN with scaling - features are on very different scales here
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

scaled = KNeighborsClassifier(n_neighbors=5)
scaled.fit(X_train_s, y_train)
print("scaled:   ", round(scaled.score(X_test_s, y_test), 4))


# Sample output:
# no scaling: 0.9561
# scaled:    0.9474
