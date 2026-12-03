import pandas as pd

# read the data from a CSV file (included in the repository)
df = pd.read_csv("data/train.csv")

# ## Step 3
# Preparations copied from last exercise
df = df.drop("Name", axis=1)
df = df.drop("PassengerId", axis=1)

def make_numeric(df):
  df["Sex"] = pd.factorize(df["Sex"])[0]
  df["Cabin"] = pd.factorize(df["Cabin"])[0]
  df["Ticket"] = pd.factorize(df["Ticket"])[0]
  df["Embarked"] = pd.factorize(df["Embarked"])[0]
  return df
df = make_numeric(df)

df = df.dropna()
y = df["Survived"]
x = df.drop("Survived", axis=1)

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, 
  random_state=0, test_size=0.1)



# ## Step 4
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import precision_score, recall_score, f1_score
# because we're doing it twice, wrap the evaluation into a function
def evalu(model):
  with torch.no_grad():
    y_pred = (model(x_test_t) > 0.5).int().numpy().ravel()
  print(y_test)
  print(y_pred)
  print("precision: "+ str(precision_score(y_test, y_pred)))
  print("recall: "+ str(recall_score(y_test, y_pred)))
  print("f1: "+ str(f1_score(y_test, y_pred)))

x_train_t = torch.tensor(x_train.to_numpy(dtype="float32"))
y_train_t = torch.tensor(y_train.to_numpy(dtype="float32")).reshape(-1, 1)
x_test_t = torch.tensor(x_test.to_numpy(dtype="float32"))
loader = DataLoader(TensorDataset(x_train_t, y_train_t), batch_size=25, shuffle=True)

# model 1
model_1 = torch.nn.Sequential(
  nn.Linear(9,10),
  nn.Softmax(),
  nn.Linear(10, 1),
  nn.Softmax(dim=1)
)
loss_fn = nn.BCELoss()
optimizer = torch.optim.SGD(model_1.parameters(), lr=0.01)

for epoch in range(20):
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = loss_fn(model_1(xb), yb)
        loss.backward()
        optimizer.step()

evalu(model_1)

#model 2
model_1 = torch.nn.Sequential(
  nn.Linear(9,10),
  nn.Softmax(),
  nn.Linear(10, 1),
  nn.Softmax(dim=1)
)

# model 2
model_2 = torch.nn.Sequential(
  nn.Linear(9,20),
  nn.Sigmoid(),
  nn.Linear(20, 1),
    nn.ReLU(),
  nn.Softmax(dim=1)
)

loss_fn = nn.BCELoss()
optimizer = torch.optim.SGD(model_2.parameters(), lr=0.01)


for epoch in range(20):
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = loss_fn(model_2(xb), yb)
        loss.backward()
        optimizer.step()
evalu(model_2)

