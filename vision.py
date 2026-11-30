# Camera and computer vision functions

import os
import cv2
import numpy as np



CAM_INDEX = 0
WIDTH, HEIGHT = 1280, 720
SMARTIE_DIAMETER_MM = 16.0
CALIB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "Camera_calibration", "camera_calib.npz")

# Open camera
def open_cam(index=CAM_INDEX, width=WIDTH, height=HEIGHT):
    
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    return cap


# Threshold the image for red
def threshold_red(img, hue_lo=-14, hue_hi=3, s_min=60, v_min=80, blur=5):
    
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (blur, blur), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, s_min, v_min]), np.array([hue_hi, 255, 255]))
    if hue_lo < 0:
        mask |= cv2.inRange(hsv, np.array([180 + hue_lo, s_min, v_min]), np.array([179, 255, 255]))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

# Detect circles on mask
def detect_circles(mask, min_area=1000, max_area=15000, min_circularity=0.5):

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circles = []
    for c in contours:
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        if not (min_area <= area <= max_area) or perim == 0:
            continue
        if 4 * np.pi * area / perim ** 2 < min_circularity:
            continue
        (u, v), r = cv2.minEnclosingCircle(c)
        circles.append((u, v, r))
    circles.sort(key=lambda c: c[2], reverse=True)
    
    return circles

# Load calibration data
def load_calibration(path=CALIB_FILE):
    data = np.load(path)
    return data["K"], data["dist"], (int(data["width"]), int(data["height"]))


# Convert pixel circles to 3D points in the camera frame
def circles_to_xyz(circles, diameter_mm=SMARTIE_DIAMETER_MM, n_samples=16):

    K, dist, _ = load_calibration()
    angles = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
    points = []
    for u, v, r in circles:
        rim = np.column_stack([u + r * np.cos(angles), v + r * np.sin(angles)])
        pts = np.vstack([[u, v], rim]).reshape(-1, 1, 2).astype(np.float64)
        norm = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)
        xn, yn = norm[0]
        r_n = np.mean(np.linalg.norm(norm[1:] - norm[0], axis=1))
        z = (diameter_mm / 2) / r_n
        points.append(np.array([xn * z, yn * z, z]))
    return points


# Draw detected circles on the image
def draw_detections(img, circles, points_cam=None):
    out = img.copy()
    for i, (u, v, r) in enumerate(circles):
        center = (int(round(u)), int(round(v)))
        cv2.circle(out, center, int(round(r)), (0, 255, 0), 2)
        cv2.circle(out, center, 3, (255, 0, 0), -1)
        if points_cam is not None:
            p = points_cam[i]
            label = f"{i+1}: ({p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f}) mm"
        else:
            label = f"{i+1}: r={r:.1f}px"
        cv2.putText(out, label, (center[0] + int(r) + 5, center[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    return out

# Process the image and find smarties, return positions in camera frame
def process_image(img, run_dir=None):
    
    mask = threshold_red(img)
    circles = detect_circles(mask)
    points_cam = circles_to_xyz(circles)

    print(f"Red Smarties found: {len(circles)}")
    for i, ((u, v, r), pc) in enumerate(zip(circles, points_cam), 1):
        print(f"  #{i}: px=({u:.0f}, {v:.0f}) r={r:.1f} | cam={np.round(pc, 1)} mm")

    if run_dir:
        
        from plot3d import plot_camera_xyz
        
        cv2.imwrite(os.path.join(run_dir, "01_capture.png"), img)
        cv2.imwrite(os.path.join(run_dir, "02_red_mask.png"), mask)
        cv2.imwrite(os.path.join(run_dir, "03_circles.png"), draw_detections(img, circles, points_cam))
        plot_camera_xyz(points_cam, run_dir)

    return points_cam