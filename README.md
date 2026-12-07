# Person Pose Distance Estimation Pipeline


> **Status: work in progress.** The core pipeline runs and returns per-person pose estimates with distance. Output is displayed live on screen, but there is no saving or export yet.

Estimates how far away each person is from a live webcam feed and pairs that distance with their body pose, using instance segmentation, pose estimation, and monocular depth estimation, frame by frame.

## What it does

Each frame from a live camera is resized and passed through three models: a segmentation model that finds each person and produces a pixel-accurate mask, a pose model that predicts body keypoints, and a depth estimation model that predicts a per-pixel depth map. For every person, the valid depth pixels inside their mask are collected and their median is taken as that person's distance. The pose estimate and distance for each person are returned by `get_person_info`, and the distance label (e.g. `person: 2.41 m`) is drawn live on screen.

## How it works

1. **Frame capture.** OpenCV (`cv2.VideoCapture`) reads frames from the webcam (`CAMERA_PATH = 0`) and resizes each frame to a fixed target resolution (`FRAME_RATIO = 360`) to reduce inference cost.
2. **Frame skipping.** Only every nth frame (`FRAME_COUNT = 2`) is sent through the models, trading frame rate for speed.
3. **Segmentation.** `yolo26n-seg` runs with `classes=[0]` (people only) and `retina_masks=True`, so masks are returned at full frame resolution.
4. **Pose estimation.** `yolo26n-pose` predicts body keypoints for each detected person.
5. **Depth inference.** `yolo26n-depth` predicts a per-pixel depth map for the same frame.
6. **Per-person distance.** For each mask, depth pixels inside the mask with a valid value (`> 0`) are selected, and their **median** is used as the person's distance. The median keeps background pixels leaking through mask edges and depth outliers from skewing the result.
7. **Output.** Each person's pose estimate and distance are returned from `get_person_info`, and the distance label is drawn above their bounding box in the live display.

Processing is sequential, with no batching. Segmentation, pose, and depth are estimated independently per frame.

> **Note:** this is near-real-time, not hard real-time. Throughput is bound by inference speed, so if the three models run slower than the camera's capture rate, the live preview will lag slightly behind the current frame.

## Models

| Task | Model | Docs |
|------|-------|------|
| Instance segmentation | `yolo26n-seg` | [Ultralytics Segment docs](https://docs.ultralytics.com/tasks/segment/) |
| Pose estimation | `yolo26n-pose` | [Ultralytics Pose docs](https://docs.ultralytics.com/tasks/pose/) |
| Monocular depth estimation | `yolo26n-depth` | [Ultralytics Depth docs](https://docs.ultralytics.com/tasks/depth/) |

Weights are downloaded automatically by Ultralytics on first use. They are also available from the [Ultralytics assets releases](https://github.com/ultralytics/assets/releases). Larger variants (`s`, `m`, `l`, `x`) are available for all three tasks if you want more accuracy at the cost of speed.

## Tech stack

- Python
- [Ultralytics YOLO26](https://docs.ultralytics.com/) ([`yolo26n-seg`](https://docs.ultralytics.com/tasks/segment/), [`yolo26n-pose`](https://docs.ultralytics.com/tasks/pose/), [`yolo26n-depth`](https://docs.ultralytics.com/tasks/depth/)) for segmentation, pose, and depth estimation
- OpenCV for live camera capture, resizing, and display
- PyTorch for tensor operations and the model backend (CPU/GPU)

## Setup

Clone the repository:

```bash
git clone https://github.com/MurphyAmos/Person-Estimation-Pipeline.git
cd Person-Estimation-Pipeline
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

Configuration lives in `main()`:

```python
def main():
    model_seg = YOLO("yolo26n-seg.pt")
    model_pose = YOLO("yolo26n-pose.pt")
    model_depth = YOLO("yolo26n-depth.pt")

    CAMERA_PATH = 0      # webcam index or video path
    FRAME_COUNT = 2      # process every nth frame
    FRAME_RATIO = 360    # fixed target frame size for inference

    get_person_info(CAMERA_PATH, FRAME_COUNT, FRAME_RATIO, model_seg, model_pose, model_depth)
```

Increase `FRAME_COUNT` for faster runs at the cost of smoother output. Lower `FRAME_RATIO` to reduce memory use and inference time. Press `q` to quit the live window.

## Output
`get_person_info` returns pose estimates paired with each person's distance.

## Current limitations

- **No export.** Results are returned and displayed live, but there is no built-in video or file saving.
- **Depth accuracy depends on the model.** Distances are reported in meters, but they are model estimates, not measurements. Accuracy drops with distance, unusual lighting, and out-of-distribution scenes, and has not been validated against ground truth.
- **Reduced input size.** The released depth weights were trained at `imgsz=768`, but frames are downscaled to `FRAME_RATIO = 360` for speed, which may reduce depth accuracy.
- **Three models per frame.** Running segmentation, pose, and depth together roughly triples inference cost, which can lag on CPU-only machines.
- **Frame-to-frame jitter.** Values are estimated independently per frame, so distances and keypoints can flicker without temporal smoothing.
- **Mask/depth misalignment.** Edge pixels of a mask can include background depth, and overlapping people can share pixels. The median reduces but doesn't eliminate this.
- **No person tracking.** A person has no persistent ID across frames.
- **No UI.** Settings are changed in code.

## Possible Roadmap

- [ ] Add an LLM so the live person data can be queried in natural language
- [ ] Drive a robot to mimic the poses of people on screen
- [ ] Save annotated output to a video file
- [ ] Log or stream per-person results to disk
- [ ] Temporal smoothing and person tracking to reduce flicker
- [ ] Calibrate depth to the camera with `model.calibrate()`
- [ ] Simple UI for settings

## Motivation

I was bored and wanted to see what happens when you combine multiple YOLO models. YOLO26 is efficient enough that stacking segmentation, pose, and depth in real time actually works. The next goals are adding an LLM to query the data live, and making a robot copy the movements of people on screen.
