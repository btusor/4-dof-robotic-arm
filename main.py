# Main code for running the workflow

import os
import time
import cv2
import numpy as np

import kinematics as kin
import vision

from recording import MyRobot

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "Data")
DEBUG_DIR = os.path.join(HERE, "Debug")

HOME_POSE = [0, 0, 0, 0]
RECORDING_POSE = [0, -30, -30, -120] #ROBOT 11 J4 - > THIS WAS MODIFIED
HOVER_MM = 30.0
SMARTIE_TOP_Z_MM = -44.0
PITCHES_DEG = [-90, -85, -80, -75, -70, -65, -60, -55, -50, -45, -40]
WIDTH, HEIGHT = 1280, 720
TARGET_OFFSET_MM = np.array([10, -15, 0.0]) #World offset was needed bc of faulty DH parameters

# Debug directory
def make_run_dir():
    path = os.path.join(DEBUG_DIR, time.strftime("run_%Y%m%d_%H%M%S"))
    os.makedirs(path, exist_ok=True)
    return path

# Move the robot to hover and touch each smartie, report results
def touch_targets(p_base):
    
    p = np.array(p_base, dtype=float)
    for pitch in PITCHES_DEG:
        try:
            q_touch = kin.inverse_limited(p, pitch)
        except ValueError:
            continue
        for hover in (HOVER_MM, HOVER_MM / 2, 10.0):
            try:
                return kin.inverse_limited(p + [0, 0, hover], pitch), q_touch
            except ValueError:
                pass
    raise ValueError(f"Target {np.round(p, 1)} is out of reach inside the joint limits")

# Function to report the touch
def report_touch(robot, target, q_cmd):
    q_meas = robot.read_joint_angles()
    tip = kin.forward_stylus(q_meas)[:3, 3]
    print(f"  cmd q={np.round(q_cmd, 1)}  meas q={np.round(q_meas, 1)}  diff={np.round(q_meas - q_cmd, 1)}")
    print(f"  target={np.round(target, 1)}  meas tip={np.round(tip, 1)}")

def capture_frame(cap, settle_s=1.0, timeout_s=5.0, show=True):
    """Read frames for settle_s seconds and return the last one.
    """
    frame = None
    t_start = time.time()
    
    while time.time() - t_start < settle_s or frame is None:
        if time.time() - t_start > timeout_s:
            raise RuntimeError("Camera returned no frame")
        ok, f = cap.read()
        if not ok:
            continue
        frame = f
        if show:
            cv2.imshow("camera", frame)
            cv2.waitKey(1)

    h, w = frame.shape[:2]
    if (w, h) != (WIDTH, HEIGHT):
        print(f"Warning: frame is {w}x{h}, calibration is {WIDTH}x{HEIGHT}")
    return frame

# Run the robot workflow
def run_robot(run_dir):

    cap = vision.open_cam()
    robot = MyRobot()
    try:
        robot.move_j(*HOME_POSE)
        robot.move_j(*RECORDING_POSE)
    
        time.sleep(2)

        img = capture_frame(cap)

        os.makedirs(DATA_DIR, exist_ok=True)
        capture_path = os.path.join(DATA_DIR, time.strftime("capture_%Y%m%d_%H%M%S.png"))
        cv2.imwrite(capture_path, img)

        q_rec = robot.read_joint_angles()
        print(f"Recording pose cmd={RECORDING_POSE}, meas={np.round(q_rec, 1)}")
        points_cam = vision.process_image(img, run_dir)
        points_base = [kin.camera_ray_to_plane(p, q_rec, SMARTIE_TOP_Z_MM) + TARGET_OFFSET_MM for p in points_cam]
        robot.move_j(*HOME_POSE)

        for i, p in enumerate(sorted(points_base, key=lambda p: np.hypot(p[0], p[1])), 1):
            print(f"Touching Smartie #{i} at {np.round(p, 1)} mm")
            try:
                q_hover, q_touch = touch_targets(p)
                if robot.move_j(*q_hover) and robot.move_j(*q_touch):
                    report_touch(robot, p, q_touch)
                    time.sleep(0.5)
                    robot.move_j(*q_hover)
            except ValueError as e:
                print(f"  skipped: {e}")
            robot.move_j(*HOME_POSE)
    finally:
        cap.release()
        robot.disable_motors()


if __name__ == "__main__":
    run_dir = make_run_dir()
    print("Debug images ->", run_dir)
    run_robot(run_dir)