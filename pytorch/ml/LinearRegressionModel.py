import torch
from torch import nn

class LinearRegressionModelV2(nn.Module):
    def __init__(self):
        super().__init__()

        # use nn.linear() for model params

        self.linear_layer = nn.Linear(  in_features=1,
                                        out_features=1)


    # forward method to define computation in model
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer(x)