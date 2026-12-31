import torch
from torch import nn
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('TkAgg')

from pathlib import Path

import numpy as np



# check pytorch version
print(torch.__version__)

# Data (preparing and loading)

# linear regression formula to make straight line with known params
weight = 0.7
bias = 0.3

#create 
start = 0
end = 1
step = 0.02
X = torch.arange(start, end, step).unsqueeze(dim=1)
y = (weight * X) + bias

print(X[:10], y[:10])
print(len(X), len(y))

# splitting data into training and test set
train_split = int(0.8 * len(X))
X_train, y_train = X[:train_split], y[:train_split]
X_test, y_test = X[train_split:], y[train_split:]

print(len(X_train), len(y_train), len(X_test), len(y_test))

def plot_predictions(train_data=X_train, 
                    train_labels=y_train,
                    test_data=X_test, 
                    test_labels=y_test,
                    predictions = None):
    """
    Plots training data, test data and compares predictions
    """

    plt.figure(figsize=(10,7))

    # plot training data in blue
    plt.scatter(train_data, train_labels, c="b", s=4, label="training data")

    # plot test data in green
    plt.scatter(test_data, test_labels, c="g", s=4, label="testing data")

    # are there predictions?
    if predictions is not None:

        # plot predictions if they exist
        plt.scatter(test_data, predictions, c="r", s=4, label="predictions")

    # show the legend
    plt.legend(prop={"size":14})
    plt.show()


# create linear regression model class
class LinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.weights = nn.Parameter(torch.randn(1,
                                                requires_grad=True,
                                                dtype=torch.float))
        self.bias = nn.Parameter(torch.randn(   1,
                                                requires_grad=True,
                                                dtype=torch.float))

    # forward method to define computation in model
    def forward(self, x: torch.Tensor) ->torch.Tensor:
        return self.weights * x + self.bias

# check the contents of model

# create a random seed
torch.manual_seed(42)

#instantiate model
model_0 = LinearRegressionModel()

print(list(model_0.parameters()))


# make predictions with model
with torch.inference_mode():
    y_preds = model_0(X_test)

print(y_preds)

# training the model
# set up loss function

loss_fn = nn.L1Loss()
print(loss_fn)

#set up optimizer
optimizer = torch.optim.SGD(params=model_0.parameters(),
                            lr=0.01)
print(optimizer)

# building a training loop
epochs = 200

epoch_count = []
loss_values = []
test_loss_values = []

print(model_0.state_dict())

for epoch in range(epochs):
    # set model to training mode
    model_0.train() # train mode sets all params requiring grad 

    # forward pass
    y_pred = model_0(X_train)

    # calculate loss
    loss = loss_fn(y_pred, y_train)

    # optimizer zero grad
    optimizer.zero_grad()

    # perform back-propagation on loss with respect to model params
    loss.backward()

    # step the optimizer (perform gradient descent)
    optimizer.step()

    model_0.eval()

    with torch.inference_mode():

        # do forward pass
        test_pred = model_0(X_test)

        # calculate the loss
        test_loss = loss_fn(test_pred, y_test)

    if epoch % 10 == 0:
        epoch_count.append(epoch)
        loss_values.append(loss)
        test_loss_values.append(test_loss)
        print(f"Model state: {model_0.state_dict()}")
        print(f"Epoch: {epoch} | Loss: {loss} | Test loss: {test_loss}")

# plot the loss curves

plt.plot(epoch_count, np.array(torch.tensor(loss_values).numpy()), label="train loss")
plt.plot(epoch_count, test_loss_values, label="test loss")
plt.title("training and test loss curve")
plt.ylabel("loss")
plt.xlabel("epochs")
plt.legend()

# saving a model in pytorch

MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "01_pytorch_workflow_model_0.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

print(f"saving to {MODEL_SAVE_PATH}")

torch.save(obj=model_0.state_dict(), f=MODEL_SAVE_PATH)

# loading a saved model
loaded_model_0 = LinearRegressionModel()

loaded_model_0.load_state_dict(torch.load(f=MODEL_SAVE_PATH))
print(loaded_model_0.state_dict())

loaded_model_0.eval()
with torch.inference_mode():
    loaded_model_preds = loaded_model_0(X_test)

print(loaded_model_preds == test_pred)