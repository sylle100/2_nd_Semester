import cv2
import math
import numpy as np
import pandas as pd
import os
from camera_calibration_with_large_chessboards import corner_detector


def aruco_detection(dict_type, parameters):
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_type)
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
    return detector


def load_calibration(calib_file):
    with open(calib_file, 'r') as f:
        lines = f.readlines()
    fx = fy = cx = cy = k1 = k2 = p1 = p2 = k3 = None
    for i, line in enumerate(lines):
        if 'Matrix parameters (fx fy cx cy):' in line:
            values_line = lines[i+1].strip()
            fx, fy, cx, cy = map(float, values_line.split())
        elif 'Distortion parameters (k1 k2 p1 p2 k3):' in line:
            values_line = lines[i+1].strip()
            k1, k2, p1, p2, k3 = map(float, values_line.split())
    camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    dist_coeffs = np.array([k1, k2, p1, p2, k3])
    return camera_matrix, dist_coeffs

def calculate_camera_position(corners, marker_length, camera_matrix, dist_coeffs):
    rvecs = []
    tvecs = []
    obj_points = np.array([[0, 0, 0], [marker_length, 0, 0], [marker_length, marker_length, 0], [0, marker_length, 0]], dtype=np.float32)
    for corner in corners:
        corner = corner.reshape(4, 2)
        success, rvec, tvec = cv2.solvePnP(obj_points, corner, camera_matrix, dist_coeffs)
        if success:
            rvecs.append(rvec)
            tvecs.append(tvec)
    return np.array(rvecs), np.array(tvecs)
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    video_path = os.path.join(script_dir, 'Data_til_calibreringsproject', 'dict_4x4_250_01.mov')
    calib_path = os.path.join(script_dir, 'Calibrated', 'calibration_2026-03-06_09-27-51.txt')

    cap = cv2.VideoCapture(video_path)  # Open the 4x4 ArUco marker video
    preview_scale = 0.5

    cv2.namedWindow('Camera Position Estimation', cv2.WINDOW_NORMAL)

    poses = []
    frame_idx = 0

    detector = aruco_detection(cv2.aruco.DICT_4X4_250, cv2.aruco.DetectorParameters())
    marker_length = 0.1  # Assuming the marker length is 10 cm

    # Load camera calibration parameters
    camera_matrix, dist_coeffs = load_calibration(calib_path)

    while True:
        success, frame = cap.read()
        if not success:
            break

        time_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None:
            rvecs, tvecs = calculate_camera_position(corners, marker_length, camera_matrix, dist_coeffs)
            for rvec, tvec in zip(rvecs, tvecs):
                cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, marker_length * 0.5)
                poses.append({
                    'frame': frame_idx,
                    'time_s': time_s,
                    'rvec_x': rvec[0][0],
                    'rvec_y': rvec[1][0],
                    'rvec_z': rvec[2][0],
                    'tvec_x': tvec[0][0],
                    'tvec_y': tvec[1][0],
                    'tvec_z': tvec[2][0]
                })

        frame_idx += 1

        preview_frame = cv2.resize(frame, None, fx=preview_scale, fy=preview_scale, interpolation=cv2.INTER_AREA)
        cv2.imshow('Camera Position Estimation', preview_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Save poses to CSV
    df = pd.DataFrame(poses)
    df.to_csv('output/camera_poses.csv', index=False)
    
    cap.release()
    cv2.destroyAllWindows()
if __name__ == "__main__":
    main()