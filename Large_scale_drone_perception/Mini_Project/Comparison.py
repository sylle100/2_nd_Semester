import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

# Resolve file path relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path1 = os.path.join(script_dir, 'output', 'camera_poses.csv')
csv_path2 = os.path.join(script_dir, 'Data_til_calibreringsproject', 'dict_4x4_250_01.csv')

# Load data
# camera_poses uses values in tvec_x,tvec_y,tvec_z (no explicit time column)
data1 = pd.read_csv(csv_path1)
# dict_4x4 export contains header + maybe metadata; real data starts at row 8 here
data2 = pd.read_csv(csv_path2, skiprows=7, skipinitialspace=True)

# Time arrays
t1 = np.arange(len(data1))
if 'Time (Seconds)' in data2.columns:
    t2 = data2['Time (Seconds)']
else:
    t2 = np.arange(len(data2))

# Position arrays
if {'tvec_x', 'tvec_y', 'tvec_z'}.issubset(data1.columns):
    x1 = data1['tvec_x']
    y1 = data1['tvec_y']
    z1 = data1['tvec_z']
else:
    raise ValueError('camera_poses.csv must contain tvec_x/tvec_y/tvec_z')

if {'X', 'Y', 'Z'}.issubset(data2.columns):
    x2 = data2['X']
    y2 = data2['Y']
    z2 = data2['Z']
else:
    numeric_cols2 = data2.select_dtypes(include=[np.number]).columns
    if len(numeric_cols2) >= 3:
        x2 = data2[numeric_cols2[0]]
        y2 = data2[numeric_cols2[1]]
        z2 = data2[numeric_cols2[2]]
    else:
        raise ValueError('Could not find X/Y/Z in second CSV')

# Plot X comparison in one figure with two subplots
figX, axsX = plt.subplots(2, 1, figsize=(12, 8), sharex=False)
axsX[0].plot(t1, x1, color='tab:red')
axsX[0].set_title('camera_poses.csv X (tvec_x)')
axsX[0].set_ylabel('X')
axsX[0].grid(True)
axsX[1].plot(t2, x2, color='tab:red', linestyle='--')
axsX[1].set_title('dict_4x4_250_01.csv X')
axsX[1].set_ylabel('X')
axsX[1].set_xlabel('Frame index / Time (sec)')
axsX[1].grid(True)
figX.suptitle('X Position Comparison (one figure, two subplots)')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

# Plot Y comparison in one figure with two subplots
figY, axsY = plt.subplots(2, 1, figsize=(12, 8), sharex=False)
axsY[0].plot(t1, y1, color='tab:green')
axsY[0].set_title('camera_poses.csv Y (tvec_y)')
axsY[0].set_ylabel('Y')
axsY[0].grid(True)
axsY[1].plot(t2, y2, color='tab:green', linestyle='--')
axsY[1].set_title('dict_4x4_250_01.csv Y')
axsY[1].set_ylabel('Y')
axsY[1].set_xlabel('Frame index / Time (sec)')
axsY[1].grid(True)
figY.suptitle('Y Position Comparison (one figure, two subplots)')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

# Plot Z comparison in one figure with two subplots
figZ, axsZ = plt.subplots(2, 1, figsize=(12, 8), sharex=False)
axsZ[0].plot(t1, z1, color='tab:blue')
axsZ[0].set_title('camera_poses.csv Z (tvec_z)')
axsZ[0].set_ylabel('Z')
axsZ[0].grid(True)
axsZ[1].plot(t2, z2, color='tab:blue', linestyle='--')
axsZ[1].set_title('dict_4x4_250_01.csv Z')
axsZ[1].set_ylabel('Z')
axsZ[1].set_xlabel('Frame index / Time (sec)')
axsZ[1].grid(True)
figZ.suptitle('Z Position Comparison (one figure, two subplots)')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

plt.show()

