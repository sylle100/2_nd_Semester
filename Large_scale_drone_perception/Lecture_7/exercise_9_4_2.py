from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


VIDEO_PATH = Path(
    "Large_scale_drone_perception/Lecture_7/07_image_sequences/output/"
    "remember_to_brake_the_car.mp4"
)
PLOT_OUTPUT_DIR = Path(
    "Large_scale_drone_perception/Lecture_7/07_image_sequences/output/"
)

POINTS = {
    "BG1": np.array([456, 378]),
    "BG2": np.array([581, 306]),
    "FG1": np.array([177, 73]),
    "FG2": np.array([256, 146]),
}


def extract_rgb_values(video_path, points):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    rgb_values = {label: [] for label in points}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        for label, point in points.items():
            x, y = map(int, point)
            rgb_values[label].append(frame_rgb[y, x, :])

    cap.release()

    for label in rgb_values:
        rgb_values[label] = np.array(rgb_values[label])

    return rgb_values


def plot_rgb_values(rgb_values, points, output_dir):
    channels = ["R", "G", "B"]
    colors = ["red", "green", "blue"]
    output_dir.mkdir(parents=True, exist_ok=True)

    for label in points:
        values = rgb_values[label]
        fig, ax = plt.subplots(figsize=(10, 4))

        for channel_idx, (channel, color) in enumerate(zip(channels, colors)):
            ax.plot(values[:, channel_idx], color=color, label=channel)

        x, y = map(int, points[label])
        ax.set_title(f"{label} at ({x}, {y})")
        ax.set_xlabel("Frame")
        ax.set_ylabel("Value")
        ax.set_ylim(0, 255)
        ax.legend()
        fig.tight_layout()

        output_path = output_dir / f"exercise_9_4_2_{label.lower()}_rgb_values.png"
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"RGB plot saved to: {output_path}")


def main():
    rgb_values = extract_rgb_values(VIDEO_PATH, POINTS)

    print("First-frame RGB values:")
    for label, point in POINTS.items():
        x, y = map(int, point)
        print(f"{label} ({x}, {y}): {tuple(rgb_values[label][0])}")

    plot_rgb_values(rgb_values, POINTS, PLOT_OUTPUT_DIR)


if __name__ == "__main__":
    main()
