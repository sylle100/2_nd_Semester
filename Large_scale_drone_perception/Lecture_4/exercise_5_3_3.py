from MarkerLocator.MarkerTracker import MarkerTracker
import cv2
import math

def main():
    video_path = '04_fiducial_markers/input/video_with_n_fold_markers.mov'
    cap = cv2.VideoCapture(video_path)
    preview_scale = 0.5

    cv2.namedWindow('Marker tracking', cv2.WINDOW_NORMAL)

    tracker = MarkerTracker(order=4, kernel_size=25, scale_factor=0.1)
    arrow_length = 40

    frame_index = 0
    while True:
        success, frame = cap.read()
        if not success:
            break

        image_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        marker_pose = tracker.locate_marker(image_gray)

        if marker_pose is not None:
            center = (int(marker_pose.x), int(marker_pose.y))
            arrow_tip = (
                int(marker_pose.x + arrow_length * math.cos(marker_pose.theta)),
                int(marker_pose.y + arrow_length * math.sin(marker_pose.theta)),
            )

            cv2.circle(frame, center, 10, (0, 255, 0), 2)
            cv2.drawMarker(frame, center, (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=16, thickness=2)
            cv2.arrowedLine(frame, center, arrow_tip, (0, 255, 255), 2, tipLength=0.25)
            cv2.putText(
                frame,
                f"q={marker_pose.quality:.2f}",
                (center[0] + 12, center[1] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            print(
                f"frame={frame_index}: "
                f"x={marker_pose.x:.3f}, "
                f"y={marker_pose.y:.3f}, "
                f"theta={marker_pose.theta:.3f}, "
                f"quality={marker_pose.quality:.3f}"
            )

        preview_frame = cv2.resize(frame, None, fx=preview_scale, fy=preview_scale, interpolation=cv2.INTER_AREA)
        cv2.imshow('Marker tracking', preview_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_index += 1

    cap.release()
    cv2.destroyAllWindows()
    

if __name__ == "__main__":
    main()