# Extract every 25 frames from the video and save them as images
import cv2
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
video_path = os.path.join(script_dir, 'DJI_0199.MOV')
frame_count = 0
save_dir = os.path.join(script_dir, 'output', 'frames')
os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f'Cannot open video file: {video_path}')

while True:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_count % 25 == 0 and frame_count > 1200:  # Save every 25th frame after the first 1200 frames
        cv2.imwrite(os.path.join(save_dir, f'frame_{frame_count}.jpg'), frame)
    frame_count += 1

cap.release() 