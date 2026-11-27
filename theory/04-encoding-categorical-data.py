# encoding categorical data

from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
import numpy as np

# small table: colour and size are words, not numbers
data = np.array([
    ["red", "small"],
    ["blue", "large"],
    ["green", "medium"],
    ["red", "large"],
])

# ordinal encoding - gives each word a number (only when order matters)
ordinal = OrdinalEncoder()
print(ordinal.fit_transform(data))

# one hot encoding - one column per word, 1 if it matches, else 0
onehot = OneHotEncoder(sparse_output=False)
print(onehot.fit_transform(data))


# Sample output:
# [[2. 2.]
#  [0. 0.]
#  [1. 1.]
#  [2. 0.]]
# [[0. 0. 1. 0. 0. 1.]
#  [1. 0. 0. 1. 0. 0.]
#  [0. 1. 0. 0. 1. 0.]
#  [0. 0. 1. 1. 0. 0.]]
