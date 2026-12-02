import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from sklearn.metrics import precision_score, recall_score, f1_score

# read the data from a CSV file (included in the repository)
df = pd.read_csv("data/train.csv")

# ## Step 3
# 1. Remove the columns "Name" and "PassengerId" (because we know they are irrelevant for our problem).
df = df.drop("Name", axis=1)
df = df.drop("PassengerId", axis=1)

# 2. Convert all non-numeric columns into numeric ones. The non-numeric columns are "Sex", "Cabin", "Ticket" and "Embarked".
def make_numeric(df):
  df["Sex"] = pd.factorize(df["Sex"])[0]
  df["Cabin"] = pd.factorize(df["Cabin"])[0]
  df["Ticket"] = pd.factorize(df["Ticket"])[0]
  df["Embarked"] = pd.factorize(df["Embarked"])[0]
  return df
df = make_numeric(df)

# 3. Remove all rows that contain missing values
df = df.dropna()

# ## Step 4
# 1. As a next step, we need to split the input features from the training labels. This can be done easily with `pandas`.
y = df["Survived"]
x = df.drop("Survived", axis=1)

# 2. Secondly, we need to split training and test data. This can be done with the function [`sklearn.model_selection.train_test_split()`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html#sklearn.model_selection.train_test_split) from the `scikit-learn` library.

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=0, test_size=0.1)

# 3. Finally, initialize a LogisticRegression object with a `liblinear` solver, and fit it to the training data.
model1 = Sequential([
    Input(shape=(9,)),                    
    Dense(10, activation="softmax"),      
    Dense(2, activation="softmax")        
])
model1.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model1.fit(x_train, y_train, epochs=50, batch_size=32, verbose=1)


model2 = Sequential([
    Input(shape=(9,)),
    Dense(20, activation="sigmoid"),      # 1. Hidden Layer: 20 Neuronen, Sigmoid
    Dense(10, activation="relu"),         # 2. Hidden Layer: 10 Neuronen, ReLU
    Dense(2, activation="softmax")        # Output Layer: 2 Klassen, Softmax
])

model2.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model2.fit(x_train, y_train, epochs=50, batch_size=32, verbose=1)

y_pred = np.argmax(model2.predict(x_test), axis=1)

y_pred_probs = model1.predict(x_test)
y_pred = np.argmax(y_pred_probs,axis=1)
print("F1-Score Modell 2:", f1_score(y_test, y_pred, zero_division=0))
print("Pre:", precision_score(y_test, y_pred))
print("call:", recall_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))