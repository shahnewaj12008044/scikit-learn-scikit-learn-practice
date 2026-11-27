# linear regression

from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

data = load_diabetes()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("coefficients:", model.coef_.round(2))
print("intercept:", round(model.intercept_, 2))
print("score (R2):", round(model.score(X_test, y_test), 4))


# Sample output:
# coefficients: [  37.9  -241.96  542.43  347.7  -931.49  518.06  163.42  275.32  736.2
#    48.67]
# intercept: 151.35
# score (R2): 0.4526
