import pandas as pd
import os

# Load the dataset
data_file = 'parking_data.csv'
df = pd.read_csv(data_file)

# Get unique location_ids
unique_locations = df['location_id'].unique()

# Create a directory for client data if it doesn't exist
client_dir = 'client_data'
if not os.path.exists(client_dir):
    os.makedirs(client_dir)

# Split data by location_id and save each client's data
for location_id in unique_locations:
    client_df = df[df['location_id'] == location_id]
    client_file = os.path.join(client_dir, f'client_{location_id}.csv')
    client_df.to_csv(client_file, index=False)
    print(f"Saved client {location_id} data to {client_file} ({len(client_df)} rows)")

print(f"\nData split into {len(unique_locations)} clients.")
print("Client files saved in the 'client_data' directory.")
