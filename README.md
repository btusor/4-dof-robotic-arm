# 4-DoF Robotic Arm: Kinematics, Control and Vision-Guided Manipulation

![Python](https://img.shields.io/badge/Python-OpenCV%20%7C%20NumPy-3776AB?logo=python&logoColor=white)
![MATLAB](https://img.shields.io/badge/MATLAB-Kinematics%20%7C%20Dynamics-0076A8)
![Hardware](https://img.shields.io/badge/Hardware-Dynamixel%20AX--12A-555555)

Course project for **Robotics (34753)** at the Technical University of Denmark (DTU), fall 2026.

A 4-axis serial arm built from Dynamixel AX-12A servos, with a stylus and a camera mounted on the end effector. The project goes from the analytical model of the robot (kinematics, trajectories, singularities, dynamics) to a working closed-loop application on the real hardware: the arm **finds red Smarties on the table with its camera and touches each one with the stylus**.

## Repository structure

| Folder | Contents |
|---|---|
| [`Calculations/`](Calculations) | MATLAB derivations of the robot model: DH parameters and forward kinematics, inverse kinematics, Jacobians, trajectory planning, singularity analysis (condition numbers), static joint torques and dynamics. |
| [`Computer_Vision&Control/`](Computer_Vision%26Control) | Python application for the real robot: camera calibration, red-object detection, 3D localisation, inverse kinematics and servo control. **This is the main part of the project.** |
| [`media/`](media) | Demo recordings. |

## Vision-guided touching

The arm moves to a recording pose, takes one picture with the end-effector camera, and then touches every red Smartie it found, closest one first.

1. **Colour thresholding** in HSV space isolates the red Smarties from the other colours and the background.
2. **Circle fitting** puts the smallest enclosing circle around each detected blob, giving its centre and radius in pixels.
3. **3D localisation:** with the calibrated camera model, the camera ray through each circle centre is transformed into the robot base frame using the forward kinematics of the camera at the measured joint angles, and intersected with the plane of the Smartie tops to get the target position.
4. **Inverse kinematics** computes a hover pose and a touch pose for the stylus tip, tilting the stylus when needed to stay inside the joint limits.
5. The arm **hovers, touches and lifts** for each target, then returns home.

| Camera image | Red threshold mask | Detected targets |
|:---:|:---:|:---:|
| <img src="Computer_Vision%26Control/Debug/run_20261124_144151/01_capture.png" width="270"> | <img src="Computer_Vision%26Control/Debug/run_20261124_144151/02_red_mask.png" width="270"> | <img src="Computer_Vision%26Control/Debug/run_20261124_144151/03_circles.png" width="270"> |

Run it with `python main.py` from `Computer_Vision&Control/`, with the robot and camera connected.

## Demo

<p align="center">
  <img src="media/robot_touch.gif" width="420" alt="The 4-DoF arm detecting and touching red Smarties">
</p>

*The arm detects the red Smarties with the end-effector camera and touches them one by one (1.5× speed).*

## Tools

Python (OpenCV, NumPy, Dynamixel SDK) for vision and control, MATLAB for the analytical model.
