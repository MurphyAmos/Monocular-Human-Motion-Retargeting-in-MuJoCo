# Monocular Human Motion Retargeting in MuJoCo

A simulated humanoid mirrors one person's movements from a webcam or video file. The pipeline combines YOLO26 pose estimation, monocular depth, and instance segmentation to reconstruct 3D joint positions from a single RGB camera.

The MuJoCo viewer shows the result. The humanoid moves sideways and leans based on the shoulder line in the image. Its head, arms, and legs follow the estimated 3D joints.

## Run the demo

Use a fresh Python environment on a computer with a graphical display. The humanoid model is defined in [main.py](main.py), so there's no separate XML file to download.

```bash
git clone https://github.com/MurphyAmos/Person-Pose-Distance-Estimation-Pipeline.git
cd Person-Pose-Distance-Estimation-Pipeline
python -m pip install --upgrade ultralytics opencv-python torch numpy mujoco
```

On Windows or Linux, run `python main.py`. On macOS, run `mjpython main.py` to launch the [passive MuJoCo viewer](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer). The first run downloads the model weights.

**Start facing the camera with both shoulders visible.** The first valid shoulder measurement sets the starting position and movement scale. Try stepping sideways, leaning, and bending one elbow. Keep your hips, knees, and ankles in view to see the legs move.

**Close the MuJoCo viewer to stop.** The loop checks the viewer after processing a frame, so it may take a moment to exit. Video input also stops at the end of the file.

## Choose the input

Change these values inside the `main()` function in [main.py](main.py).

```python
CAMERA_PATH = 0     # Default webcam. Use "demo.mp4" for a video file.
FRAME_COUNT = 1     # Process every frame. Set to 2 for every other frame.
FRAME_RATIO = 480   # Resize the longer edge to 480 pixels, preserving aspect ratio.
```

The three models run sequentially on each selected frame. Increasing `FRAME_COUNT` skips more frames and can miss quick movements. Playback speed depends on inference time.

## From pixels to 3D joints

| Model | Role |
| --- | --- |
| [`yolo26n-pose.pt`](https://docs.ultralytics.com/tasks/pose/) | Predicts 17 keypoints per person, each with pixel coordinates and a confidence score. |
| [`yolo26n-depth.pt`](https://docs.ultralytics.com/tasks/depth/) | Estimates depth at each pixel. |
| [`yolo26n-seg.pt`](https://docs.ultralytics.com/tasks/segment/) | Finds person masks so the pipeline can exclude background depth. |

When the models detect **exactly one pose and one person mask**, the pipeline discards depth values outside that mask. Otherwise, it samples the unmasked depth map.

For each in-frame keypoint with confidence of at least `0.5`, the script takes the median of the finite, positive depth values in a **5 × 5 pixel window**. If no valid samples remain, the joint stays missing.

Given pixel coordinates `(x, y)` and median depth `z`, the script estimates the joint's camera coordinates and converts them to MuJoCo axes.

```python
fx = fy = width
cx, cy = width / 2, height / 2

X = (x - cx) * z / fx
Y = (y - cy) * z / fy
point_mujoco = (X, z, -Y)
```

This approximation places the principal point at the image center and uses the image width for both focal lengths. Camera depth maps to MuJoCo's Y axis, and positive Z points up.

## How the humanoid moves

| Movement | Landmarks | Mapping |
| --- | --- | --- |
| Sideways travel | Both shoulders | The root follows the shoulder midpoint horizontally, correcting for torso lean. The initial shoulder span sets the scale at 0.44 m. |
| Torso lean | Both shoulders | The slope of the shoulder line sets the spine's sideways tilt. The pelvis stays upright. |
| Head | Nose and both eyes | These three points set the neck rotation. When both shoulders have valid depth, the head can also shift up to 6 cm from its resting position relative to the torso. |
| Arms | Shoulder, elbow, wrist | The upper arm and forearm directions determine shoulder rotation and elbow bend. |
| Legs | Hip, knee, ankle | The thigh and shin directions determine hip rotation and knee bend. |

If a wrist or ankle disappears, the upper arm or thigh can still follow the two visible joints. The elbow or knee keeps its previous bend angle.

`update_robot()` computes rotations relative to the torso or pelvis and writes joint positions, quaternions, and hinge angles to `data.qpos`. It calls `mujoco.mj_forward()` to update the pose, then the capture loop synchronizes the viewer.

This is a kinematic demo with gravity disabled. It does not simulate balance or actuator control.

## Current limitations

- **One person at a time.** Detection order can change when several people enter the frame. The script has no persistent tracking IDs.
- **Approximate depth.** A single camera and estimated camera intrinsics can introduce errors in joint angles, especially around the eyes and nose. There is no temporal smoothing.
- **Limited travel.** The root moves left and right only. Walking toward the camera or jumping does not move the whole humanoid forward or upward.
- **Viewer output only.** The script builds an annotated frame internally. It does not display a separate camera preview, report a distance per person, return pose records, or save video.

## Project roadmap

- [x] Map pose and depth estimates to a MuJoCo humanoid.
- [ ] Show synchronized camera keypoints and simulated motion side by side.
- [ ] Calibrate the camera and neutral head pose.
- [ ] Smooth joint motion and track the same person across frames.
- [ ] Add a settings panel and explore natural-language queries over the pose data.
