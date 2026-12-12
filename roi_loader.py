import re
import cv2
import numpy as np
from pathlib import Path


ROI_NIGHT_PATTERN = {
    ("30", "tb", "1080"): np.array([(1080, 90), (810, 90), (630, 600), (1215, 600)], dtype=np.float32),
    ("30", "tb", "720"):  np.array([(720, 40), (540, 40), (420, 400), (810, 400)], dtype=np.float32),
    ("30", "bt", "1080"): np.array([(1050, 165), (825, 165), (630, 630), (1185, 630)], dtype=np.float32),
    ("30", "bt", "720"): np.array([(700, 110), (550,110), (420, 420), (790, 420)], dtype=np.float32),

    ("40", "tb", "1080"): np.array([(1080, 165), (832, 165), (637, 615), (1207, 615)], dtype=np.float32),
    ("40", "tb", "720"):  np.array([(720, 110), (555, 110), (425, 410), (805, 410)], dtype=np.float32),
    ("40", "bt", "1080"): np.array([(1080, 112.5), (832, 112), (637, 600), (1207, 600)], dtype=np.float32),
    ("40", "bt", "720"):  np.array([(720, 75), (555, 75), (425, 400), (805, 400)], dtype=np.float32),

    ("50", "tb", "1080"): np.array([(1072, 105), (810, 105), (630, 615), (1200, 615)], dtype=np.float32),
    ("50", "tb", "720"):  np.array([(715, 70), (540, 70), (420, 410), (800, 410)], dtype=np.float32),
    ("50", "bt", "1080"): np.array([(1072, 75), (818, 75), (622, 585), (1200, 585)], dtype=np.float32),
    ("50", "bt", "720"):  np.array([(715, 50), (545, 50), (415, 390), (800, 390)], dtype=np.float32),

    ("60", "tb", "1080"): np.array([(1065, 142), (825, 142), (638, 630), (1200, 630)], dtype=np.float32),
    ("60", "tb", "720"):  np.array([(710, 95), (550, 95), (425, 420), (800, 420)], dtype=np.float32),
    ("60", "bt", "1080"): np.array([(1072, 75), (818, 75), (622, 585), (1200, 585)], dtype=np.float32),
    ("60", "bt", "720"):  np.array([(715, 50), (545, 50), (415, 390), (800, 390)], dtype=np.float32),
}


ROI_DAY_PATTERN = {
    ("30", "tb", "1080"): np.array([(1155, 60), (705, 60), (75, 885), (1800, 885)], dtype=np.float32),
    ("30", "tb", "720"):  np.array([(770, 40), (470, 40), (50, 590), (1200, 590)], dtype=np.float32),
    ("30", "bt", "1080"): np.array([(1195, 45), (660, 45), (75, 835), (1800, 835)], dtype=np.float32),
    ("30", "bt", "720"): np.array([(797, 30), (440, 30), (50, 557), (1200, 557)], dtype=np.float32),

    ("40", "tb", "1080"): np.array([(1160, 37), (700, 37), (75, 865), (1800, 865)], dtype=np.float32),
    ("40", "tb", "720"):  np.array([(773, 25), (467, 25), (50, 577), (1200, 577)], dtype=np.float32),
    ("40", "bt", "1080"): np.array([(1195, 45), (660, 45), (75, 835), (1800, 835)], dtype=np.float32),
    ("40", "bt", "720"): np.array([(797, 30), (440, 30), (50, 557), (1200, 557)], dtype=np.float32),
    
    ("50", "tb", "1080"): np.array([(1125, 37), (740, 37), (70, 905), (1805, 905)], dtype=np.float32),
    ("50", "tb", "720"):  np.array([(750, 25), (493, 25), (47, 603), (1203, 603)], dtype=np.float32),
    ("50", "bt", "1080"): np.array([(1125, 37), (740, 37), (70, 905), (1805, 905)], dtype=np.float32),
    ("50", "bt", "720"):  np.array([(750, 25), (493, 25), (47, 603), (1203, 603)], dtype=np.float32),

    ("60", "tb", "1080"): np.array([(1125, 37), (740, 37), (70, 905), (1805, 905)], dtype=np.float32),
    ("60", "tb", "720"):  np.array([(750, 25), (493, 25), (47, 603), (1203, 603)], dtype=np.float32),
    ("60", "bt", "1080"): np.array([(1135, 40), (730, 40), (70, 900), (1805, 900)], dtype=np.float32),
    ("60", "bt", "720"):  np.array([(757, 27), (487, 27), (47, 600), (1203, 600)], dtype=np.float32),
}


_STEM_RE = re.compile(
    r'(?P<speed>\d{2})(?P<flavor>tb|bt)[_\-]?(?P<res>720|1080)',
    re.IGNORECASE
)


def load_roi(video_path: str, mode: str) -> np.ndarray:
    """
    Automatically loads ROI based on the video filename (ignores fps suffix).

    mode:
        "day"   -> uses ROI_DAY_PATTERN
        "night" -> uses ROI_NIGHT_PATTERN2
    """
    mode = mode.lower().strip()

    if mode == "day":
        roi_map = ROI_DAY_PATTERN
    elif mode == "night":
        roi_map = ROI_NIGHT_PATTERN
    else:
        raise ValueError(f"Invalid mode: {mode}. Use 'day' or 'night'.")

    stem = Path(video_path).stem.lower()
    m = _STEM_RE.search(stem)
    if not m:
        raise KeyError(f"No pattern match in filename: {stem}")

    key = (m.group("speed"), m.group("flavor"), m.group("res"))
    roi = roi_map.get(key)
    if roi is None:
        raise KeyError(f"No ROI defined for key {key} in mode '{mode}'")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    base_w, base_h = (1280, 720) if key[2] == "720" else (1920, 1080)
    sx, sy = w / base_w, h / base_h

    scaled = roi.copy().astype(np.float32)
    scaled[:, 0] *= sx
    scaled[:, 1] *= sy

    return scaled

