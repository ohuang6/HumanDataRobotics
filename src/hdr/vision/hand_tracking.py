"""Find a hand's 21 joints in 3D from the pictures of one camera.

MediaPipe gives two things per picture: where each joint is in the picture, and the hand's 3D
shape in metres, but not where that shape is. We place the shape in front of the camera so that
its joints land on the right pixels. A hand that looks small must be far away.
"""

import mediapipe as mp
import numpy as np

from hdr.sim.scene import REPO_ROOT

HAND_MODEL = REPO_ROOT / "data/models_vision/hand_landmarker.task"


def place_in_front_of_camera(shape: np.ndarray, pixels: np.ndarray, camera_matrix: np.ndarray) -> np.ndarray:
    """Joints in the camera's frame (x right, y down, z away from the camera), in metres.

    MediaPipe's shape is already turned the way the camera sees it, so only the position (tx, ty,
    tz) is unknown. A joint at (X, Y, Z) of the shape lands at u = (X + tx) / (Z + tz), and the
    same for v with Y. That is linear in the unknowns: tx - u tz = u Z - X. Least squares over all
    21 joints. The distance tz is the weak part; see scripts/score_hand_tracking.py.
    """
    u = (pixels[:, 0] - camera_matrix[0, 2]) / camera_matrix[0, 0]
    v = (pixels[:, 1] - camera_matrix[1, 2]) / camera_matrix[1, 1]
    X, Y, Z = shape.T
    zero, one = np.zeros_like(u), np.ones_like(u)
    A = np.vstack([np.column_stack([one, zero, -u]), np.column_stack([zero, one, -v])])
    move = np.linalg.lstsq(A, np.concatenate([u * Z - X, v * Z - Y]), rcond=None)[0]
    return shape + move


def _detect(images, frames_per_second: float, hands: int):
    """MediaPipe's result for each picture. `images` are RGB arrays in order."""
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=hands,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as tracker:
        for i, image in enumerate(images):
            picture = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
            yield image, tracker.detect_for_video(picture, round(i * 1000 / frames_per_second))


def _pixels(landmarks, image) -> np.ndarray:
    height, width = image.shape[:2]
    return np.array([[p.x * width, p.y * height] for p in landmarks])


def find_hands(images, frames_per_second: float = 30, most: int = 2) -> np.ndarray:
    """(frames, most, 21, 2) joints in pixels of every hand found, in no particular order. NaN when there are fewer."""
    found = np.full((len(images), most, 21, 2), np.nan)
    for frame, (image, result) in enumerate(_detect(images, frames_per_second, most)):
        for hand, landmarks in enumerate(result.hand_landmarks):
            found[frame, hand] = _pixels(landmarks, image)
    return found


def track_hand(images, camera_matrix: np.ndarray, frames_per_second: float = 30) -> tuple[np.ndarray, np.ndarray]:
    """One hand from one camera: (frames, 21, 3) in the camera's frame and (frames, 21, 2) in pixels.

    Frames where no hand was found are NaN.
    """
    joints, pixels = [], []
    for image, result in _detect(images, frames_per_second, 1):
        in_camera, in_picture = np.full((21, 3), np.nan), np.full((21, 2), np.nan)
        if result.hand_landmarks:
            in_picture = _pixels(result.hand_landmarks[0], image)
            shape = np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[0]])
            placed = place_in_front_of_camera(shape, in_picture, camera_matrix)
            if placed[0, 2] > 0:  # in front of the camera
                in_camera = placed
        joints.append(in_camera)
        pixels.append(in_picture)
    return np.array(joints), np.array(pixels)
