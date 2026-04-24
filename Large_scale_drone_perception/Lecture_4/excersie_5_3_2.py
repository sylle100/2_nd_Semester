from MarkerLocator.MarkerTracker import MarkerTracker
import cv2
import numpy as np

def main():
   # print("Hello from 2-nd-semester!")
    image = cv2.imread("04_fiducial_markers/input/hubsanwithmarker.jpg", cv2.IMREAD_COLOR)
    # cv2.imshow("image", image)
    # cv2.waitKey(0)
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mt = MarkerTracker(4, 25, 1)
    maker_pose = mt.locate_marker(image_gray)
    print(maker_pose.x, maker_pose.y, maker_pose.theta, maker_pose.quality)

if __name__ == "__main__":
    main()
