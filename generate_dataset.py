import csv
import random

# Set random seed for reproducibility
random.seed(42)

# Parameters for synthetic data generation
NUM_LOCATIONS = 5  # Number of parking locations (FL clients)
SLOTS_PER_LOCATION = 10  # Number of parking slots per location
NUM_DAYS = 30  # Number of days to simulate
HOURS_PER_DAY = 24  # Hours in a day

# Peak hours (8 AM to 6 PM) have higher occupancy probability
PEAK_HOURS = set(range(8, 19))
PEAK_OCCUPANCY_PROB = 0.7  # Probability of slot being occupied during peak
OFF_PEAK_OCCUPANCY_PROB = 0.3  # Probability of slot being occupied during off-peak

# Output CSV file
output_file = 'parking_data.csv'

# Open CSV file for writing
with open(output_file, 'w', newline='') as csvfile:
    fieldnames = ['location_id', 'slot_id', 'hour', 'day', 'capacity', 'occupied']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

    # Write header
    writer.writeheader()

    # Generate and write data for each location
    total_rows = 0
    for location_id in range(1, NUM_LOCATIONS + 1):
        capacity = SLOTS_PER_LOCATION

        # Generate data for each day
        for day in range(NUM_DAYS):
            # Generate data for each hour
            for hour in range(HOURS_PER_DAY):
                # Determine occupancy probability based on hour
                prob = PEAK_OCCUPANCY_PROB if hour in PEAK_HOURS else OFF_PEAK_OCCUPANCY_PROB

                # Generate data for each slot
                for slot_id in range(1, SLOTS_PER_LOCATION + 1):
                    # Randomly determine if slot is occupied based on probability
                    occupied = 1 if random.random() < prob else 0

                    # Write row to CSV
                    writer.writerow({
                        'location_id': location_id,
                        'slot_id': slot_id,
                        'hour': hour,
                        'day': day,
                        'capacity': capacity,
                        'occupied': occupied
                    })
                    total_rows += 1

print(f"Synthetic parking occupancy dataset generated and saved to {output_file}")
print(f"Total rows: {total_rows}")
print(f"Columns: {fieldnames}")
print("Sample data (first 5 rows):")

# Read and print first 5 rows to verify
with open(output_file, 'r') as csvfile:
    reader = csv.reader(csvfile)
    for i, row in enumerate(reader):
        if i < 6:  # Header + 5 rows
            print(row)
        else:
            break
