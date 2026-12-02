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

# 4

import torch
from torch import nn
from sklearn.metrics import precision_score, recall_score, f1_score

torch.manual_seed(0)

print("Input shape:", x_train.shape)

input_size = x_train.shape[1]

x_train = torch.tensor(x_train.to_numpy(), dtype=torch.float32)
x_test = torch.tensor(x_test.to_numpy(), dtype=torch.float32)

y_train = torch.tensor(y_train.to_numpy(), dtype=torch.long)
y_test = torch.tensor(y_test.to_numpy(), dtype=torch.long)

# 4.1

# Network 1

model1 = nn.Sequential(
    nn.Linear(input_size, 10),
    nn.Softmax(dim=1),
    nn.Linear(10, 2),
    nn.Softmax(dim=1)
)

def train_and_test(model, epochs, learning_rate):

    loss_function = nn.NLLLoss()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate
    )

    # Training
    model.train()

    for epoch in range(epochs):

        optimizer.zero_grad()

        prediction = model(x_train)

        loss = loss_function(
            torch.log(prediction.clamp(min=1e-8)), y_train
        )

        loss.backward()
        optimizer.step()

    # Testing
    model.eval()

    with torch.no_grad():
        prediction = model(x_test)
        y_pred = torch.argmax(prediction, dim=1)

    print("Precision:", precision_score(y_test, y_pred, zero_division=0))
    print("Recall:", recall_score(y_test, y_pred, zero_division=0))
    print("F1:", f1_score(y_test, y_pred, zero_division=0))

print("\nNetwork 1:")
train_and_test(model1, 200, 0.01)

# 4.2

# Network 2

model2 = nn.Sequential(
    nn.Linear(input_size, 20),
    nn.Sigmoid(),
    nn.Linear(20, 10),
    nn.ReLU(),
    nn.Linear(10, 2),
    nn.Softmax(dim=1)
)

print("\nNetwork 2:")
train_and_test(model2, 200, 0.01)

# 4.3

mean = x_train.mean(dim=0)
std = x_train.std(dim=0)

x_train = (x_train - mean) / (std + 0.000001)
x_test = (x_test - mean) / (std + 0.000001)

# Network 3
model3 = nn.Sequential(
    nn.Linear(input_size, 20),
    nn.ReLU(),
    nn.Linear(20, 10),
    nn.ReLU(),
    nn.Linear(10, 2),
    nn.Softmax(dim=1)
)

print("\nNetwork 3:")
train_and_test(model3, 300, 0.005)

# Ergebnisse:
# Network 1: F1 = 38.89%
# Network 2: F1 = 69.09%
# Network 3: F1 = 71.19%