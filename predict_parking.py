import torch
import joblib
from fl.model import ParkingMLP

def main():
    # Load the trained federated model
    model = ParkingMLP()
    model.load_state_dict(torch.load('federated_model.pth'))
    model.eval()

    # Load the scaler (using the centralized scaler as approximation)
    scaler = joblib.load('scaler.pkl')

    # Sample input: simulated parking sensor reading
    # Example: Mid-afternoon on day 5, location 1, slot 3, capacity 10
    sample_input = {
        'hour': 14,        # 2 PM
        'day': 5,          # Day 5
        'location_id': 1,  # Location 1
        'slot_id': 3,      # Slot 3
        'capacity': 10     # Total capacity 10
    }

    # Convert to feature array
    features = ['hour', 'day', 'location_id', 'slot_id', 'capacity']
    input_array = [[sample_input[feat] for feat in features]]

    # Scale the input
    input_scaled = scaler.transform(input_array)

    # Convert to tensor
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

    # Make prediction
    with torch.no_grad():
        output = model(input_tensor)
        prediction = torch.argmax(output, dim=1).item()

    # Interpret prediction
    status = "Parking Occupied (1)" if prediction == 1 else "Parking Available (0)"

    print("🚗 Parking Prediction Demo")
    print("=" * 30)
    print(f"Input: {sample_input}")
    print(f"Prediction: {status}")
    print(f"Raw output: {output.numpy()}")

if __name__ == "__main__":
    main()
