import pandas as pd
import numpy as np
from filterpy.kalman import UnscentedKalmanFilter as UKF
from filterpy.kalman import MerweScaledSigmaPoints
import argparse
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# -------- Argument Parsing --------
parser = argparse.ArgumentParser()
parser.add_argument("--file_name", help="File name for csv data", type=str, required=True)
parser.add_argument("-f", "--filtering", help="Filtering data with UKF", default=False, action='store_true')
parser.add_argument("-p", "--plot", help="Plot trajectories", default=False, action='store_true')
args = parser.parse_args()

filtering = args.filtering
file_name = args.file_name # 'AKLWI_2025-01-24_11-49-37_AM_001'
plotting = args.plot

# -------- Constants and Parameters --------
goal_position = [80.0, -100.0, 65.0] # Fixed goal position
optitrack_fps = 120  # Frames per second for Optitrack
control_policy_hz = 10  # Frequency of actions in Hz
frames_per_action = 1  # Since we now have data directly at control frequency
DT = 1.0 / control_policy_hz  # Time step matching control policy

# -------- UKF Setup --------
def fx(x, dt):
    """State transition function."""
    F = np.array([
        [1, 0, 0, dt,  0,  0],
        [0, 1, 0,  0, dt,  0],
        [0, 0, 1,  0,  0, dt],
        [0, 0, 0,  1,  0,  0],
        [0, 0, 0,  0,  1,  0],
        [0, 0, 0,  0,  0,  1]
    ])
    return np.dot(F, x)

def hx(x):
    """Measurement function."""
    return x[:3]  # Assume we only measure position

def initialize_ukf():
    """Initialize UKF with appropriate parameters."""
    points = MerweScaledSigmaPoints(n=6, alpha=0.1, beta=2.0, kappa=0)
    ukf = UKF(dim_x=6, dim_z=3, fx=fx, hx=hx, dt=DT, points=points)
    ukf.Q *= 0.001  # Process noise covariance
    ukf.R *= 0.1    # Measurement noise covariance
    return ukf

def apply_ukf(data):
    """Apply UKF to smooth the positional data."""
    # Handle missing values by forward-filling and backward-filling
    data = pd.DataFrame(data).fillna(method='ffill').fillna(method='bfill').values

    ukf = initialize_ukf()
    smoothed_data = []

    # Initialize UKF state using the first observation
    initial_position = data[0]
    ukf.x = np.hstack((initial_position, [0, 0, 0]))  # Assume initial velocity is zero
    ukf.P *= 10  # Initial covariance

    for measurement in data:
        ukf.predict()
        ukf.update(measurement)
        smoothed_data.append(ukf.x[:3])

    return np.array(smoothed_data)

def plot_trajectory_comparison(raw, filtered, title='Trajectory Comparison'):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(raw[:, 0], raw[:, 1], raw[:, 2], label='Raw', alpha=0.6)
    ax.plot(filtered[:, 0], filtered[:, 1], filtered[:, 2], label='Filtered', alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    plt.show()

# -------- Data Loading --------
# Load the CSV file using the provided script
csv_file_path = f'optitrack_data/{file_name}.csv'  # Assuming the CSV file is this one
data = pd.read_csv(csv_file_path)
initial_observation = data.iloc[0] # Keep the first row for initial observation
data = data.iloc[1:].reset_index(drop=True)  # Remove first row for actions

# Extract necessary columns
rigidbody_positions_raw = [data[[f'x{i}', f'y{i}', f'z{i}']].values for i in range(1, 5)]
goal_array = np.tile(goal_position, (len(data), 1))
rigidbody_05_position_raw  = data[['x5', 'y5', 'z5']].values
rigidbody_05_rotation = data[['rot_x5', 'rot_y5', 'rot_z5', 'rot_w5']].values

# Extract actions
actions = data['action'].values

# -------- Filtering & Optional Plotting --------
if filtering:
    rigidbody_positions = []
    for i, raw in enumerate(rigidbody_positions_raw):
        filtered = apply_ukf(raw)
        if plotting:
            plot_trajectory_comparison(raw, filtered, title=f'RigidBody 0{i+1}')
        rigidbody_positions.append(filtered)

    filtered_r5 = apply_ukf(rigidbody_05_position_raw)
    if plotting:
        plot_trajectory_comparison(rigidbody_05_position_raw, filtered_r5, title='RigidBody 05')
    rigidbody_05_position = filtered_r5
else:
    rigidbody_positions = rigidbody_positions_raw
    rigidbody_05_position = rigidbody_05_position_raw

# -------- Observation Assembly --------
observations = np.hstack([
    *rigidbody_positions,
    goal_array,
    rigidbody_05_position,
    rigidbody_05_rotation
])

# Add initial observation at the beginning
initial_observation_values = np.hstack([
    initial_observation[[f'x{i}', f'y{i}', f'z{i}']].values for i in range(1, 5)] + 
    [goal_position] + initial_observation[['x5', 'y5', 'z5']].values.tolist() + 
    initial_observation[['rot_x5', 'rot_y5', 'rot_z5', 'rot_w5']].values.tolist())

observations = np.vstack([initial_observation_values, observations])
next_observations = np.roll(observations, shift=-1, axis=0)[:-1] # Create next_observations by shifting observations
terminals = np.zeros(len(actions), dtype=bool) # Generate terminals array
terminals[-1] = True

# -------- Save Dataset --------
new_dataset = {
    'observations': observations[:-1],  # Match the number of actions
    'actions': actions,
    'next_observations': next_observations,
    'terminals': terminals,
}

output_file_path = f'optitrack_data/{file_name}_filtered.npy' if filtering else f'optitrack_data/{file_name}.npy'
np.save(output_file_path, new_dataset)
print(f"Saved dataset into {output_file_path}")