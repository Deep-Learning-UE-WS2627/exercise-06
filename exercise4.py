import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

torch.manual_seed(42)

# Daten laden und in Features (x) und Label (y) aufteilen
data = pd.read_csv("titanic1.csv")
y_all = data['Survived'].to_numpy()
x_all = data.drop(columns=['Survived']).to_numpy(dtype=np.float32)

# Split-Routine (wie in Übung 5): Train/Test
x_train, x_test, y_train, y_test = train_test_split(
    x_all, y_all, test_size=0.2, random_state=42, stratify=y_all
)

# Standardisieren
mean, std = x_train.mean(axis=0), x_train.std(axis=0) + 1e-8
x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

# In Tensoren umwandeln
x_train_t = torch.tensor(x_train, dtype=torch.float32)
x_test_t = torch.tensor(x_test, dtype=torch.float32)
y_train_t = torch.nn.functional.one_hot(torch.tensor(y_train, dtype=torch.long), 2).float()

loader = DataLoader(TensorDataset(x_train_t, y_train_t), batch_size=5, shuffle=True)

n_features = x_train_t.shape[1] 


def train_and_evaluate(model, epochs=100, lr=0.01):
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

    # Evaluation auf dem Testset
    model.eval()
    with torch.no_grad():
        pred = model(x_test_t).argmax(dim=1).numpy()
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    print(f"Accuracy: {acc:.3f} | F-Score: {f1:.3f}")
    return f1


# 1. Ein Hidden Layer (Größe 10), Softmax in Hidden- und Output-Schicht
print("Modell 1: 1 Hidden Layer (10), softmax")
model1 = nn.Sequential(
    nn.Linear(n_features, 10),
    nn.Softmax(dim=1),
    nn.Linear(10, 2),
    nn.Softmax(dim=1),
)
train_and_evaluate(model1)

# 2. Zwei Hidden Layer (20 sigmoid, 10 relu), Output softmax
print("Modell 2: 20 (sigmoid) -> 10 (relu) -> softmax")
model2 = nn.Sequential(
    nn.Linear(n_features, 20),
    nn.Sigmoid(),
    nn.Linear(20, 10),
    nn.ReLU(),
    nn.Linear(10, 2),
    nn.Softmax(dim=1),
)
train_and_evaluate(model2)

# 3. Experimente: andere Aktivierungen, Größen, Lernrate, Epochen
print("Modell 3: 32 (relu) -> 16 (relu) -> softmax, lr=0.05, 200 Epochen")
model3 = nn.Sequential(
    nn.Linear(n_features, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, 2),
    nn.Softmax(dim=1),
)
train_and_evaluate(model3, epochs=200, lr=0.05)
