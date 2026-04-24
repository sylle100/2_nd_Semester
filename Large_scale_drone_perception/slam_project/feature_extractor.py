import cv2
import numpy as np
import matplotlib.pyplot as plt


image1_path = 'Large_scale_drone_perception/slam_project/output/frames/frame00025.jpg'
image2_path = 'Large_scale_drone_perception/slam_project/output/frames/frame00050.jpg'

def extract_features(image_path):
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    return keypoints, descriptors

def draw_epilines(img, lines, pts):
    img_copy = img.copy()
    h, w = img.shape[:2]
    for line, pt in zip(lines, pts):
        color = (0, 255, 0)  # green
        a, b, c = line
        if b == 0:  # vertical line
            x = -c / a
            cv2.line(img_copy, (int(x), 0), (int(x), h), color, 1)
        else:
            y0 = -c / b
            y1 = -(c + a * w) / b
            cv2.line(img_copy, (0, int(y0)), (w, int(y1)), color, 1)
        # draw the point
        cv2.circle(img_copy, tuple(map(int, pt)), 5, (0, 0, 255), -1)
    return img_copy

def calculate_epipolar_distances(src_pts, dst_pts, F):
    # Compute epilines for src_pts in dst image
    lines_dst = cv2.computeCorrespondEpilines(src_pts, 1, F)
    lines_dst = lines_dst.reshape(-1, 3)
    # Compute epilines for dst_pts in src image
    lines_src = cv2.computeCorrespondEpilines(dst_pts, 2, F)
    lines_src = lines_src.reshape(-1, 3)
    
    distances = []
    # Distances for dst_pts to their epilines in dst image
    for pt, line in zip(dst_pts, lines_dst):
        a, b, c = line
        dist = abs(a * pt[0] + b * pt[1] + c) / np.sqrt(a**2 + b**2)
        distances.append(dist)
    # Distances for src_pts to their epilines in src image
    for pt, line in zip(src_pts, lines_src):
        a, b, c = line
        dist = abs(a * pt[0] + b * pt[1] + c) / np.sqrt(a**2 + b**2)
        distances.append(dist)
    return distances

keypoints1, descriptors1 = extract_features(image1_path)
keypoints2, descriptors2 = extract_features(image2_path)

# Match features and estimate essential matrix
bf = cv2.BFMatcher()
matches = bf.knnMatch(descriptors1, descriptors2, k=2)
good_matches = []
for m, n in matches:
    if m.distance < 0.75 * n.distance:
        good_matches.append(m)

img1 = cv2.imread(image1_path)
img2 = cv2.imread(image2_path)

if len(good_matches) > 8:
    src_pts = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 2)
    dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 2)
    E, mask = cv2.findEssentialMat(src_pts, dst_pts, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if E is not None:
        print("Essential Matrix:\n", E)
        # Recover relative pose
        result = cv2.recoverPose(E, src_pts, dst_pts)
        print("recoverPose result length:", len(result))
        num_inliers, R, t = result[:3]  # Take first 3, ignore extra
        print("Number of inliers for pose recovery:", num_inliers)
        print("Rotation Matrix:\n", R)
        print("Translation Vector:\n", t)
        # Filter points using mask
        src_pts = src_pts[mask.ravel() == 1]
        dst_pts = dst_pts[mask.ravel() == 1]
        # Compute fundamental matrix (normalized coordinates)
        F = E
        # Calculate epipolar distances
        distances = calculate_epipolar_distances(src_pts, dst_pts, F)
        # Summary statistics
        print("Epipolar Distances Statistics:")
        print(f"  Mean: {np.mean(distances):.4f}")
        print(f"  Median: {np.median(distances):.4f}")
        print(f"  Standard Deviation: {np.std(distances):.4f}")
        print(f"  Min: {np.min(distances):.4f}")
        print(f"  Max: {np.max(distances):.4f}")
        print(f"  Number of distances: {len(distances)}")
        # Epilines for points in image 1 (lines in image 2)
        lines2 = cv2.computeCorrespondEpilines(src_pts, 1, F)
        lines2 = lines2.reshape(-1, 3)
        # Epilines for points in image 2 (lines in image 1)
        lines1 = cv2.computeCorrespondEpilines(dst_pts, 2, F)
        lines1 = lines1.reshape(-1, 3)
        # Draw epilines
        img1_with_lines = draw_epilines(img1, lines1, dst_pts)
        img2_with_lines = draw_epilines(img2, lines2, src_pts)
        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        ax1.imshow(cv2.cvtColor(img1_with_lines, cv2.COLOR_BGR2RGB))
        ax1.set_title('Image 1 with Epipolar Lines')
        ax1.axis('off')
        ax2.imshow(cv2.cvtColor(img2_with_lines, cv2.COLOR_BGR2RGB))
        ax2.set_title('Image 2 with Epipolar Lines')
        ax2.axis('off')
        plt.show()
    else:
        print("Failed to estimate Essential Matrix")
else:
    print("Not enough matches found - {}/{}".format(len(good_matches), 8))