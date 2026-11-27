# problem: logistic regression on the breast cancer dataset

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# scale first - these features are on very different scales
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("accuracy:", round(accuracy_score(y_test, pred), 4))
print("confusion matrix:")
print(confusion_matrix(y_test, pred))


# Sample output:
# accuracy: 0.9737
# confusion matrix:
# [[41  2]
#  [ 1 70]]
