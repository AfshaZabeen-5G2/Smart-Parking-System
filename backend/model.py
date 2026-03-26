import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

class ParkingMLP(nn.Module):
    def __init__(self, input_size=5, hidden_sizes=[64, 32], output_size=2):
        super(ParkingMLP, self).__init__()
        layers = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, output_size))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

def get_model():
    return ParkingMLP()

def get_weights(model):
    return [param.data.clone() for param in model.parameters()]

def set_weights(model, weights):
    for param, weight in zip(model.parameters(), weights):
        param.data.copy_(torch.tensor(weight))

def get_scaler():
    return StandardScaler()
