import pandas as pd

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
from sklearn.linear_model import LogisticRegression

classifier = LogisticRegression(random_state=0, solver="liblinear")
classifier.fit(x_train, y_train)

# 4. Lastly, calculate precision/recall/f-score on the test data using the appropriate functions from `scikit-learn`.
y_pred = classifier.predict(x_test)

from sklearn.metrics import precision_score, recall_score, f1_score

print("precision: "+ str(precision_score(y_test, y_pred)))
print("recall: "+ str(recall_score(y_test, y_pred)))
print("f1: "+ str(f1_score(y_test, y_pred)))

import torch
import torch.nn as nn

torch.manual_seed(0)
print("x_train shape:", x_train.shape)
input_size = x_train.shape[1]
output_size = 2

# Convert pandas DataFrames/Series to PyTorch tensors
x_train_t = torch.tensor(x_train.values, dtype=torch.float32)
y_train_t = torch.tensor(y_train.values, dtype=torch.long)
x_test_t = torch.tensor(x_test.values, dtype=torch.float32)
#1
model1 = nn.Sequential(
    nn.Linear(input_size, 10),
    nn.Softmax(dim=1),
    nn.Linear(10, output_size),
    nn.Softmax(dim=1)
)
loss_fn = nn.CrossEntropyLoss()
optimizer1 = torch.optim.Adam(model1.parameters(), lr=0.01)
for epoch in range(200):
    y_pred_train = model1(x_train_t)
    loss = loss_fn(y_pred_train, y_train_t)
    optimizer1.zero_grad()
    loss.backward()
    optimizer1.step()
with torch.no_grad():
    y_pred1 = torch.argmax(model1(x_test_t), dim=1).numpy()
print("--- Model 1 (1 hidden layer) ---")
print("precision: " + str(precision_score(y_test, y_pred1, zero_division=0)))
print("recall: " + str(recall_score(y_test, y_pred1, zero_division=0)))
print("f1: " + str(f1_score(y_test, y_pred1, zero_division=0)))
#2
model2 = nn.Sequential(
    nn.Linear(input_size, 20),
    nn.Sigmoid(),
    nn.Linear(20, 10),
    nn.ReLU(),
    nn.Linear(10, output_size),
    nn.Softmax(dim=1)
)
optimizer2 = torch.optim.Adam(model2.parameters(), lr=0.01)
for epoch in range(200):
    y_pred_train = model2(x_train_t)
    loss = loss_fn(y_pred_train, y_train_t)
    optimizer2.zero_grad()
    loss.backward()
    optimizer2.step()
with torch.no_grad():
    y_pred2 = torch.argmax(model2(x_test_t), dim=1).numpy()
print("--- Model 2 (2 hidden layers) ---")
print("precision: " + str(precision_score(y_test, y_pred2, zero_division=0)))
print("recall: " + str(recall_score(y_test, y_pred2, zero_division=0)))
print("f1: " + str(f1_score(y_test, y_pred2, zero_division=0)))
#3
model3 = nn.Sequential(
    nn.Linear(input_size, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, output_size)
)
optimizer3 = torch.optim.Adam(model3.parameters(), lr=0.01)
for epoch in range(500):
    y_pred_train = model3(x_train_t)
    loss = loss_fn(y_pred_train, y_train_t)
    optimizer3.zero_grad()
    loss.backward()
    optimizer3.step()
with torch.no_grad():
    y_pred3 = torch.argmax(model3(x_test_t), dim=1).numpy()
print("--- Model 3 (Experiment) ---")
print("precision: " + str(precision_score(y_test, y_pred3, zero_division=0)))
print("recall: " + str(recall_score(y_test, y_pred3, zero_division=0)))
print("f1: " + str(f1_score(y_test, y_pred3, zero_division=0)))

#Das überleben der Passagiere wird bei Sigmoid und Softmax "überschattet" von den anderen Werten, sodass das Überleben nicht mehr wichtig ist
