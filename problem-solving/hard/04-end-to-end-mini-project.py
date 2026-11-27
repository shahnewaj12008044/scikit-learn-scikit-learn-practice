# problem: end to end mini project - wine classification
# load the data, split it, scale it, train a model,
# check the result, then predict new samples

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. load
wine = load_wine()
X, y = wine.data, wine.target

# 2. split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 3. build the pipeline: scale, then random forest
model = Pipeline([
    ("scaler", StandardScaler()),
    ("forest", RandomForestClassifier(n_estimators=100, random_state=42)),
])
model.fit(X_train, y_train)

# 4. check
pred = model.predict(X_test)
print("accuracy:", round(accuracy_score(y_test, pred), 4))
print("confusion matrix:")
print(confusion_matrix(y_test, pred))

# 5. predict new samples - first 3 rows of the test set
new_samples = X_test[:3]
new_pred = model.predict(new_samples)
print("new samples ->", [wine.target_names[p] for p in new_pred])
print("actual      ->", [wine.target_names[t] for t in y_test[:3]])


# Sample output:
# accuracy: 1.0
# confusion matrix:
# [[14  0  0]
#  [ 0 14  0]
#  [ 0  0  8]]
# new samples -> ['class_0', 'class_0', 'class_2']
# actual      -> ['class_0', 'class_0', 'class_2']
