# Camera-Based Vehicle Speed Estimation

A computer vision project developed as part of my Bachelor's thesis, focused on detecting, tracking, and estimating the speed of vehicles using optical camera footage.

The system combines **YOLO11 object detection, ByteTrack tracking, perspective transformation, and real-world coordinate mapping** to calculate vehicle speed in km/h without relying on physical road sensors.

## Overview

The project implements a camera-based vehicle speed estimation pipeline that processes recorded road footage and estimates the speed of individual vehicles.

It uses a calibrated Region of Interest (ROI) to define the road area, transforms image coordinates into real-world measurements, and calculates vehicle speed based on movement over time.

The system supports both daytime and nighttime video scenarios, with separate ROI configurations for different camera orientations and resolutions.

## Key Features

- **Vehicle Detection:** YOLO11-based object detection using custom-trained model weights.
- **Multi-Object Tracking:** ByteTrack integration for maintaining individual vehicle identities across video frames.
- **Speed Estimation:** Calculates vehicle speed in km/h using real-world displacement and timestamps.
- **Camera Calibration:** Homography-based perspective transformation between image coordinates and real-world road coordinates.
- **Region of Interest (ROI):** Preconfigured road regions for different lighting conditions, camera orientations, and video resolutions.
- **Bird's-Eye View (BEV):** Generates a top-down representation of vehicle positions on a calibrated road plane.
- **Speed Stabilization:** Median Absolute Deviation (MAD) outlier rejection and Exponential Moving Average (EMA) smoothing.
- **Debug Visualization:** Displays vehicle bounding boxes, tracking IDs, estimated speeds, ROI boundaries, and BEV positions.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLO11 | Vehicle detection |
| Ultralytics | Model training and inference |
| ByteTrack | Multi-object tracking |
| OpenCV | Video processing and image transformations |
| NumPy | Numerical computations |
| PyTorch | Deep learning framework |
| Matplotlib | Data visualization |
| Jupyter Notebook | Development and experimentation |

## Repository Structure

```text
BSc-thesis-codebase/
│
├── day/                         # Daytime video dataset
├── night/                       # Nighttime video dataset
├── img/                         # Supporting image data
│
├── model_train.ipynb            # YOLO11 model training
├── speed_detection.ipynb        # Main vehicle speed estimation pipeline
├── speed_detection_print.ipynb  # Additional speed detection implementation
│
├── roi_loader.py                # Automatic ROI configuration loader
│
├── best.pt                      # Custom-trained YOLO11 weights
├── yolo11n.pt                   # YOLO11 nano pretrained weights
│
└── requirements.txt             # Python dependencies
```

## System Architecture

The processing pipeline consists of the following stages:

```text
      Input Video
           │
           ▼
    Video Frame Extraction
           │
           ▼
     YOLO11 Detection
           │
           ▼
    ByteTrack Tracking
           │
           ▼
    Region of Interest
       Filtering
           │
           ▼
   Camera Perspective
      Calibration
           │
           ▼
  Homography Transformation
   (Pixels → Real-World Meters)
           │
           ▼
    Vehicle Displacement
       Calculation
           │
           ▼
     Speed Estimation
           │
           ▼
    MAD + EMA Smoothing
           │
           ▼
    Speed Visualization
           │
           ▼
       Bird's-Eye View
```

### 1. Vehicle Detection and Tracking

The system uses a custom-trained YOLO11 model to detect vehicles in video frames.

ByteTrack is used to associate detections across consecutive frames, allowing the system to maintain vehicle IDs and track their movement over time.

### 2. Camera Calibration and Homography

Since a fixed camera captures the road from a perspective view, pixel displacement cannot directly represent real-world distance.

To address this, the system applies a homography transformation that maps the road surface from image coordinates into a calibrated real-world coordinate system.

The current configuration uses:

- Road width: 6.5 meters
- Road length: 30 meters
- Bird's-eye view resolution: 500 × 1500 pixels

### 3. Speed Estimation

For each tracked vehicle, the system identifies a representative contact point near the bottom of its bounding box.

The point is transformed into real-world coordinates, and its displacement between consecutive observations is used to estimate speed.

The calculation is based on:

$$
v = \frac{\sqrt{(\Delta x)^2+(\Delta y)^2}}{\Delta t}
$$

The resulting speed in meters per second is converted into kilometres per hour:

$$
v_{km/h} = v_{m/s} \times 3.6
$$

### 4. Speed Smoothing

To reduce unstable speed measurements caused by detection and tracking noise, the system combines:

- **Median Absolute Deviation (MAD):** Rejects abnormal speed measurements.
- **Exponential Moving Average (EMA):** Smooths accepted measurements over time.

This improves the stability of displayed speed estimates.

### 5. Bird's-Eye View Visualization

The system generates a top-down representation of the calibrated road area.

It displays vehicle positions, tracking information, and estimated speeds on a metric grid, providing an additional perspective for monitoring vehicle movement.

## Getting Started

### Prerequisites

- Python 3.10 or later (Python 3.12 was used during development)
- pip
- Jupyter Notebook or JupyterLab
- A compatible CPU or NVIDIA GPU
- Recorded video footage

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/Sunnatilla-Ismoilov/BSc-thesis-codebase.git

cd BSc-thesis-codebase
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

Activate it:

Windows:

```bash
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Launch Jupyter Notebook**

```bash
jupyter notebook
```

## Running the Project

### Step 1: Prepare Video Input

Place the video files in the appropriate directory:

- `day/` for daytime recordings.
- `night/` for nighttime recordings.

The ROI loader identifies the appropriate calibration configuration using the video filename.

### Step 2: Configure the Video

Open `speed_detection.ipynb` and locate the configuration section.

Set the video path and lighting mode:

```python
VIDEO_PATH = "./night/30tb_720_30.mp4"

ROI_PIX = load_roi(VIDEO_PATH, "night")
```

For daytime footage, use:

```python
ROI_PIX = load_roi(VIDEO_PATH, "day")
```

### Step 3: Configure Model Parameters

The main configuration includes:

```python
YOLO_WEIGHTS = "best.pt"
MIN_CONF = 0.3
FRAME_SKIP = 1
DRAW_DEBUG = True
```

Other parameters, including road dimensions, tracking history, and speed smoothing, can be adjusted depending on the recording conditions.

### Step 4: Execute the Notebook

Run the notebook cells sequentially.

The system will process the video and display a visualization containing:

- Original camera footage with detection bounding boxes.
- Vehicle tracking IDs.
- Estimated vehicle speeds in km/h.
- Road ROI and vanishing point information.
- Bird's-eye view with vehicle positions.

Press `q` in the visualization window to stop processing.

## ROI Configuration

The `roi_loader.py` module provides predefined ROI configurations for different recording conditions.

Supported parameters include:

| Parameter | Supported configurations |
|---|---|
| Lighting | Day / Night |
| Camera orientation | Top-to-bottom (tb) / Bottom-to-top (bt) |
| Resolution | 720p / 1080p |
| Recording speed | 30 / 40 / 50 / 60 |

The video filename follows this convention:

```text
30tb_720_30.mp4
```

Where:

- `30` – Recording or test speed identifier.
- `tb` – Camera orientation.
- `720` – Video resolution.
- `30` – Recording frame rate (FPS).

The ROI loader uses the filename to select the corresponding calibration points.

## Model Training

The `model_train.ipynb` notebook contains the YOLO11 model training workflow.

It uses the Ultralytics framework and supporting libraries, including Supervision and pycocotools.

The repository includes:

- `yolo11n.pt` – Pretrained YOLO11 nano model.
- `best.pt` – Custom-trained model weights used by the speed detection pipeline.

For further experimentation, the training notebook can be used to explore model training and customization.

## Limitations and Considerations

- Accurate speed estimation depends on appropriate camera calibration and ROI configuration.
- Camera movement or changes in camera positioning can invalidate existing calibration parameters.
- Lighting conditions, occlusion, and vehicle overlap may affect detection and tracking performance.
- The system is designed around a fixed-camera perspective and a calibrated road plane.
- Speed estimates depend on video timestamps and the accuracy of the real-world road dimensions.

This project is an academic implementation and is not intended to replace certified traffic enforcement or speed measurement equipment.

## Academic Context

This repository contains the implementation and experimental code developed for my Bachelor's thesis at **Riga Technical University (RTU)**, within the Computer Systems programme.

The project explores the application of computer vision and deep learning techniques to vehicle detection, multi-object tracking, and camera-based speed estimation.

## Author

**Sunnatilla Ismoilov**

- GitHub: [@Sunnatilla-Ismoilov](https://github.com/Sunnatilla-Ismoilov)

---

*Developed as part of a Bachelor's thesis in Computer Systems.*
