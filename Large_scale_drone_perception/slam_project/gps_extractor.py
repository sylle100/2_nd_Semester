# Extract GPS data from csv file and plot the trajectory of the drone
import csv
import numpy as np
import matplotlib.pyplot as plt
from pyproj import Proj

file_path = 'Large_scale_drone_perception/slam_project/2026-03-27_Drone_flights/2026-03-27_Drone_flights/DJI_202603271403_003/2026-03-27-14-11-13-Flight-Airdata.csv'

# Read the CSV file
latitudes = []
longitudes = []

with open(file_path, 'r', encoding='latin-1') as file:
    reader = csv.reader(file)
    header = [h.strip() for h in next(reader)]  # Normalize header values

    # Support both DJI CSV headers and OSD-style headers
    lat_candidates = ['OSD.latitude', 'latitude', 'lat']
    lon_candidates = ['OSD.longitude', 'longitude', 'lon']

    lat_idx = next((header.index(name) for name in lat_candidates if name in header), None)
    lon_idx = next((header.index(name) for name in lon_candidates if name in header), None)

    if lat_idx is None or lon_idx is None:
        raise ValueError(f"Could not find latitude/longitude columns in header: {header}")

    for row in reader:
        if len(row) > max(lat_idx, lon_idx) and row[lat_idx] and row[lon_idx]:
            latitudes.append(float(row[lat_idx]))
            longitudes.append(float(row[lon_idx]))

# Convert to UTM
utm_eastings = []
utm_northings = []

# UTM zone for Denmark (around 55N, 9E) is 32N
proj = Proj(proj='utm', zone=32, ellps='WGS84')

for lat, lon in zip(latitudes, longitudes):
    easting, northing = proj(lon, lat)
    utm_eastings.append(easting)
    utm_northings.append(northing)

# Plot the trajectory
plt.figure(figsize=(10, 8))
plt.plot(utm_eastings, utm_northings, marker='o', linestyle='-', color='b', markersize=2)
plt.title('Drone Flight Trajectory (UTM Zone 32N)')
plt.xlabel('Easting (m)')
plt.ylabel('Northing (m)')
plt.grid(True)
plt.axis('equal')
plt.show()
