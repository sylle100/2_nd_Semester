import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

# Resolve file path relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, 'output', 'camera_poses.csv')

# Skip metadata header rows to get numeric data
# Data begins after 7 rows in this CSV export format.
data = pd.read_csv(csv_path, skiprows=7)

# Use explicit time and position columns
if 'Time (Seconds)' in data.columns:
    t = data['Time (Seconds)']
else:
    t = np.arange(len(data))

if {'X', 'Y', 'Z'}.issubset(data.columns):
    x = data['X']
    y = data['Y']
    z = data['Z']
else:
    # Fallback to first 3 numeric columns after frame/time
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) >= 3:
        x, y, z = numeric_cols[0], numeric_cols[1], numeric_cols[2]
        x = data[x]
        y = data[y]
        z = data[z]
    else:
        raise ValueError('Could not find numeric position columns in data.')

# Determine a time axis
if 'time' in data.columns:
    t = data['time']
elif 'timestamp' in data.columns:
    t = pd.to_datetime(data['timestamp'])
else:
    # Fallback to sample index as time (assuming uniform sampling)
    t = np.arange(len(data))

# Plot X position in separate figure
figx, axsx = plt.subplots(1, 1, figsize=(10, 4))
axsx.plot(t, x, color='tab:red')
axsx.set_title('Camera X position over time')
axsx.set_ylabel('X position')
axsx.set_xlabel('Time' if 'time' in data.columns or 'timestamp' in data.columns or 'Time (Seconds)' in data.columns else 'Sample index')
axsx.grid(True)

# Plot Y position in separate figure
figy, axsy = plt.subplots(1, 1, figsize=(10, 4))
axsy.plot(t, y, color='tab:green')
axsy.set_title('Camera Y position over time')
axsy.set_ylabel('Y position')
axsy.set_xlabel('Time' if 'time' in data.columns or 'timestamp' in data.columns or 'Time (Seconds)' in data.columns else 'Sample index')
axsy.grid(True)

# Plot Z position in separate figure
figz, axsz = plt.subplots(1, 1, figsize=(10, 4))
axsz.plot(t, z, color='tab:blue')
axsz.set_title('Camera Z position over time')
axsz.set_ylabel('Z position')
axsz.set_xlabel('Time' if 'time' in data.columns or 'timestamp' in data.columns or 'Time (Seconds)' in data.columns else 'Sample index')
axsz.grid(True)

plt.show()

