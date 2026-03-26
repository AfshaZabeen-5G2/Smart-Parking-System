import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import flwr as fl
from model import get_model, get_weights, set_weights, get_scaler

class ParkingClient(fl.client.NumPyClient):
    def __init__(self, client_id):
        self.client_id = client_id
        self.model = get_model()
        self.scaler = get_scaler()
        self.load_data()
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def load_data(self):
        # Load client data
        data_file = os.path.join(os.path.dirname(__file__), f"../client_data/client_{self.client_id}.csv")
        df = pd.read_csv(data_file)

        # Features and target
        features = ['hour', 'day', 'location_id', 'slot_id', 'capacity']
        target = 'occupied'

        X = df[features].values
        y = df[target].values

        # Fit scaler on training data
        self.scaler.fit(X)

        # Scale features
        X_scaled = self.scaler.transform(X)

        # Convert to tensors
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)

        # Create dataset and dataloader
        dataset = TensorDataset(X_tensor, y_tensor)
        self.trainloader = DataLoader(dataset, batch_size=32, shuffle=True)

    def get_parameters(self, config):
        return get_weights(self.model)

    def fit(self, parameters, config):
        try:
            set_weights(self.model, parameters)
            self.model.train()

            # Train for a few epochs
            num_epochs = 5
            for epoch in range(num_epochs):
                for inputs, labels in self.trainloader:
                    self.optimizer.zero_grad()
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)
                    loss.backward()
                    self.optimizer.step()

            return get_weights(self.model), len(self.trainloader.dataset), {}
        except Exception as e:
            print("❌ ERROR in client training:", e)
            raise e

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        self.model.eval()

        correct = 0
        total = 0
        loss = 0.0

        with torch.no_grad():
            for inputs, labels in self.trainloader:
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                loss += self.criterion(outputs, labels).item()

        accuracy = correct / total
        return loss, len(self.trainloader.dataset), {"accuracy": accuracy}

def start_client(client_id):
    client = ParkingClient(client_id)
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=client)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        client_id = int(sys.argv[1])
    else:
        client_id = 1  # Default for testing
    start_client(client_id)
