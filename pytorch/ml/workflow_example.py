import torch
from torch import nn
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
from pathlib import Path

from util import plot_predictions
from LinearRegressionModel import LinearRegressionModelV2

matplotlib.use('TkAgg')

# set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using Device: {device}")

# set some known params to create sample data
bias = 0.5
weight = 0.5

# create sample data
sample_x = torch.arange(1., 10., step=0.1).unsqueeze(dim=1)
sample_y = (weight * sample_x) + bias

# splitting data into training and test set
train_split = int(0.8 * len(sample_x))
X_train, y_train = sample_x[:train_split], sample_y[:train_split]
X_test, y_test = sample_x[train_split:], sample_y[train_split:]

# put data on right device 
X_train = X_train.to(device)
y_train = y_train.to(device)
X_test = X_test.to(device)
y_test = y_test.to(device)

torch.manual_seed(42)
model_1 = LinearRegressionModelV2()
model_1.to(device)

loss_fn = nn.L1Loss()

optimizer = torch.optim.SGD(params=model_1.parameters(), lr=0.01)

# training loop

epoch_count = []
loss_values = []
test_loss_values = []

torch.manual_seed(42)
epochs = 200

for epoch in range(epochs):
    model_1.train()

    # forward pass
    y_pred = model_1(X_train)
    y_pred.to(device)

    # calculate the loss
    loss = loss_fn(y_pred, y_train)

    # zero the optimizer
    optimizer.zero_grad()

    # back propagate
    loss.backward()

    # step the optimizer
    optimizer.step()

    # testing 

    model_1.eval()
    with torch.inference_mode():
        test_pred = model_1(X_test)

        test_loss = loss_fn(test_pred, y_test)

    if epoch % 10 == 0:
        epoch_count.append(epoch)
        loss_values.append(loss)
        test_loss_values.append(test_loss)
        print(f"Epoch: {epoch} | Loss: {loss} | Test Loss: {test_loss} | State: {model_1.state_dict()}")

model_1.eval()

with torch.inference_mode():
    y_preds = model_1(X_test)


#plot everything
plt.plot(epoch_count, torch.tensor(loss_values).cpu(), label="train loss")
plt.plot(epoch_count, torch.tensor(test_loss_values).cpu(), label="test loss")
plt.title("training and test loss curve")
plt.ylabel("loss")
plt.xlabel("epochs")
plt.legend()

plot_predictions(train_data=X_train.cpu(), train_labels=y_train.cpu(), test_data=X_test.cpu(), test_labels=y_test.cpu(), predictions=y_preds.cpu())


# save model
MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True, exist_ok = True)

MODEL_NAME = "01_pytorch_workflow_model_1.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

print(f"saving model to {MODEL_SAVE_PATH}")
torch.save(obj=model_1.state_dict(), f=MODEL_SAVE_PATH)

# load the model
loaded_model_1 = LinearRegressionModelV2()

loaded_model_1.load_state_dict(torch.load(MODEL_SAVE_PATH))

loaded_model_1.to(device)

loaded_model_1.eval()
with torch.inference_mode():
    loaded_model_1_preds = loaded_model_1(X_test)

print(loaded_model_1_preds == y_preds)