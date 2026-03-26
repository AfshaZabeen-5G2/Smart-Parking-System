import flwr as fl
import torch
from model import get_model, get_weights, set_weights

class SaveModelStrategy(fl.server.strategy.FedAvg):
    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)

        if aggregated_parameters is not None and server_round == 10:  # Save after last round
            # Save the model
            model = get_model()
            weights = fl.common.parameters_to_ndarrays(aggregated_parameters)
            set_weights(model, weights)
            torch.save(model.state_dict(), 'federated_model.pth')
            print("Federated model saved as federated_model.pth")

        return aggregated_parameters, aggregated_metrics

def main():
    # Create initial model
    model = get_model()
    initial_weights = get_weights(model)

    # Define strategy
    strategy = SaveModelStrategy(
        fraction_fit=1.0,  # Sample 100% of available clients for training
        fraction_evaluate=1.0,  # Sample 100% of available clients for evaluation
        min_fit_clients=5,  # Minimum number of clients to be sampled for training
        min_evaluate_clients=5,  # Minimum number of clients to be sampled for evaluation
        min_available_clients=5,  # Minimum number of clients that need to be connected
        initial_parameters=fl.common.ndarrays_to_parameters(initial_weights),
    )

    # Start server
    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=fl.server.ServerConfig(num_rounds=10),  # Run for 10 rounds
        strategy=strategy,
    )

if __name__ == "__main__":
    main()
