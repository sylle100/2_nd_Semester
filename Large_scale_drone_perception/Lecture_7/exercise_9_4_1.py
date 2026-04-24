import cv2
import numpy as np
import yt_dlp
from pathlib import Path


VIDEO_URL = "https://www.youtube.com/watch?v=4i_GFrlaStQ"
VIDEO_PATH = Path(
    "Large_scale_drone_perception/Lecture_7/07_image_sequences/output/"
    "remember_to_brake_the_car.mp4"
)
OUTPUT_PATH = Path(
    "Large_scale_drone_perception/Lecture_7/07_image_sequences/output/"
    "exercise_9_4_1_first_frame_marked.png"
)

# (x, y) pixel coordinates chosen from the lecture video.
BACKGROUND_POINTS = np.array([
    [456, 378],
    [581, 306],
])
FOREGROUND_POINTS = np.array([
    [177, 73],
    [256, 146],
])


def download_video(url, output_path):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        'merge_output_format': 'mp4',
        'outtmpl': output_path,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])


def draw_labeled_point(frame, point, label, color):
    x, y = map(int, point)
    cv2.circle(frame, (x, y), 8, color, 2)
    cv2.putText(
        frame,
        f"{label} ({x}, {y})",
        (x + 10, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA,
    )


def main():
    download_video(VIDEO_URL, str(VIDEO_PATH))

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Could not read the first frame from the video.")

    for idx, point in enumerate(BACKGROUND_POINTS, start=1):
        draw_labeled_point(frame, point, f"BG{idx}", (0, 255, 255))

    for idx, point in enumerate(FOREGROUND_POINTS, start=1):
        draw_labeled_point(frame, point, f"FG{idx}", (255, 255, 0))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT_PATH), frame)

    print("Background coordinates:")
    for point in BACKGROUND_POINTS:
        print(tuple(point))

    print("Foreground coordinates:")
    for point in FOREGROUND_POINTS:
        print(tuple(point))

    print(f"Annotated first frame saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
