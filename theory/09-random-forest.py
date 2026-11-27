# random forest

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

wine = load_wine()
X, y = wine.data, wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 100 trees, each trained on a random part of the data
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("accuracy:", round(model.score(X_test, y_test), 4))
print("feature importances:", model.feature_importances_.round(2))


# Sample output:
# accuracy: 1.0
# feature importances: [0.11 0.04 0.02 0.03 0.04 0.03 0.2  0.01 0.02 0.17 0.07 0.11 0.14]
