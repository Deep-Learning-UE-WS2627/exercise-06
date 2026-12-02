import pandas as pd
import torch
import torch.nn as nn
import sklearn.model_selection as ms
from sklearn.metrics import precision_score, recall_score, f1_score
from torch.utils.data import TensorDataset, DataLoader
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

# 3. Remove all rows that contain missing values; Hence "Age" column is dropped
df = df.dropna()

# ## Step 4
# 1. As a next step, we need to split the input features from the training labels. This can be done easily with `pandas`.
y = df["Survived"]
x = df.drop("Survived", axis=1)

# 2. Secondly, we need to split training and test data. This can be done with the function [`sklearn.model_selection.train_test_split()`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html#sklearn.model_selection.train_test_split) from the `scikit-learn` library.
# Den Teil von scikit-learn brauche ich noch. Das LogisticRegression Modul nicht.

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=0, test_size=0.1)

# 3. Finally, initialize a LogisticRegression object with a `liblinear` solver, and fit it to the training data.
#from sklearn.linear_model import LogisticRegression
#classifier = LogisticRegression(random_state=0, solver="liblinear")
#classifier.fit(x_train, y_train)
# 4. Lastly, calculate precision/recall/f-score on the test data using the appropriate functions from `scikit-learn`.
#y_pred = classifier.predict(x_test)
#from sklearn.metrics import precision_score, recall_score, f1_score


# in x ist der df schon verfügbar, 9 Dimensionen, am Beispiel der Folie orientieren, rot90 nicht nötig
# float32 statt normalem float um Rechenzeit zu sparen, anscheinend
tensor1 = torch.tensor(x_train, dtype=torch.float32)

# The .unsqueeze() function in PyTorch inserts a new dimension of size 1 at the specified position in a tensor.
# This is particularly useful for adjusting tensor shapes to meet the input requirements of neural network operations
# (e.g., adding a batch dimension or aligning dimensions for broadcasting).
tensor2 = torch.tensor(y_train, dtype=torch.float32).unsqueeze(dim=1)

# Die tensorTests bräuchte man anscheinend nur für die spätere Evaluation? Gehören nicht in den DataLoader.
tensorTest1 = torch.tensor(x_test, dtype=torch.float32)
tensorTest2 = torch.tensor(y_test, dtype=torch.float32)

# DataLoader, aus Folie kopiert. batch_size unklar, wahrscheinlich Wert senken.
loader = DataLoader(TensorDataset(tensor1, tensor2), batch_size=64, shuffle=True)

# Define 1st model Hidden and Output Layer; both SoftMax!:
model1 = nn.Sequential(nn.Linear(9,10), nn.Softmax(dim=1),
                       nn.Linear(10,2), nn.Softmax(dim=1))

# 2nd Model; Sigmoid und ReLU:
model2 = nn.Sequential(nn.Linear(9,20),nn.Sigmoid(),
                       nn.Linear(20,10),nn.ReLU())

# Loss Function: Used by all models. 2 variants.
#loss_fn_0 = nn.CrossEntropyLoss()
loss_fn_1 = nn.NLLLoss()

# Optimizer for both networks separately
optimizer1 = torch.optim.SGD(model1.parameters(), lr=0.001)
optimizer2 = torch.optim.SGD(model2.parameters(), lr=0.001)

# Trainieren des Netzwerkes, Folie kopiert, das ist noch nicht ausreichend eigentlich
def train_network(model, loss_fn, optimizer, epochs):
  for epoch in range(epochs):
    for xb, yb in loader:
      optimizer.zero_grad()
      loss = loss_fn(model(xb), yb)
      loss.backward()
      optimizer.step()


# Hier fehlt noch der Aufruf der Trainingsfunktionen.
train_network(model1, loss_fn_1, optimizer1, epochs=50)
train_network(model2, loss_fn_1, optimizer2, epochs=50)
'''
print("precision: "+ str(precision_score(y_test, tensor2)))
print("recall: "+ str(recall_score(y_test, tensor2)))
print("f1: "+ str(f1_score(y_test, tensor2)))
'''
