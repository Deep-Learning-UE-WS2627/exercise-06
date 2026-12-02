import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score

df = pd.read_csv("data/train.csv")
df = df.drop(columns=["Name", "PassengerId"])

for column in ["Sex", "Cabin", "Ticket", "Embarked"]:
    df[column] = pd.factorize(df[column])[0]

df = df.dropna()
x = df.drop(columns=["Survived"])
y = df["Survived"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, random_state=0, test_size=0.1
)

# Step 4: determine the input size
input_size = x_train.shape[1]
print("Input shape:", x_train.shape)
print("Features per passenger:", input_size)

# Scale the input values
scaler = StandardScaler()

x_train = torch.tensor(
    scaler.fit_transform(x_train), dtype=torch.float32
)
x_test = torch.tensor(
    scaler.transform(x_test), dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train.to_numpy(), dtype=torch.long
)

torch.manual_seed(0)

# Network 1: one hidden layer with 10 neurons
network_1 = nn.Sequential(
    nn.Linear(input_size, 10),
    nn.Softmax(dim=1),
    nn.Linear(10, 2),
    nn.Softmax(dim=1),
)

# Network 2: two hidden layers with 20 and 10 neurons
network_2 = nn.Sequential(
    nn.Linear(input_size, 20),
    nn.Sigmoid(),
    nn.Linear(20, 10),
    nn.ReLU(),
    nn.Linear(10, 2),
    nn.Softmax(dim=1),
)

# Train and evaluate each network
def train_and_evaluate(network, name):
    optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
    loss_function = nn.NLLLoss()

    network.train()

    for epoch in range(400):
        optimizer.zero_grad()

        probabilities = network(x_train)
        loss = loss_function(
            torch.log(probabilities.clamp(min=1e-8)),
            y_train_tensor
        )

        loss.backward()
        optimizer.step()

    network.eval()

    with torch.no_grad():
        probabilities = network(x_test)
        predictions = probabilities.argmax(dim=1).numpy()

    print("\n" + name)
    print("Precision:", round(precision_score(
        y_test, predictions, zero_division=0
    ), 4))
    print("Recall:", round(recall_score(
        y_test, predictions, zero_division=0
    ), 4))
    print("F1-Score:", round(f1_score(
        y_test, predictions, zero_division=0
    ), 4))


train_and_evaluate(network_1, "Network 1: 10 / softmax")
train_and_evaluate(network_2, "Network 2: 20 / sigmoid -> 10 / ReLU")
