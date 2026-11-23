"""
Active Speaker Vision Pipeline for MELD Conversational Emotion Recognition.

Implements:
  1. Multi-Frame IoU Face Tracking across consecutive video frames.
  2. Brightness-normalized mouth-ROI motion energy scoring for active speaker selection.
  3. Margin-expanded face cropping (20% margin) and uniform 4-crop selection.
  4. Missing-face zero-mask policy to prevent noisy wide-shot full-frame injection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image


@dataclass
class FaceDetection:
    """Single frame face detection with bounding box, 5-point landmarks, and confidence."""
    frame_idx: int
    box: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    landmarks: np.ndarray                   # shape (5, 2)
    prob: float

    @property
    def area(self) -> float:
        w = max(0.0, self.box[2] - self.box[0])
        h = max(0.0, self.box[3] - self.box[1])
        return w * h


@dataclass
class FaceTrack:
    """Temporal sequence of detections corresponding to the same face across frames."""
    track_id: int
    detections: List[FaceDetection] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.detections)

    @property
    def mean_area(self) -> float:
        if not self.detections:
            return 0.0
        return float(np.mean([d.area for d in self.detections]))

    @property
    def mean_prob(self) -> float:
        if not self.detections:
            return 0.0
        return float(np.mean([d.prob for d in self.detections]))


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """
    Compute Intersection-over-Union (IoU) between two bounding boxes [x1, y1, x2, y2].
    """
    xa = max(float(box_a[0]), float(box_b[0]))
    ya = max(float(box_a[1]), float(box_b[1]))
    xb = min(float(box_a[2]), float(box_b[2]))
    yb = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, xb - xa)
    inter_h = max(0.0, yb - ya)
    inter_area = inter_w * inter_h

    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))

    union_area = area_a + area_b - inter_area
    if union_area <= 1e-6:
        return 0.0
    return inter_area / union_area


def _to_grayscale_and_resize(patch: np.ndarray, target_size: Tuple[int, int] = (32, 32)) -> np.ndarray:
    """
    Convert an RGB or Grayscale patch into float32 grayscale resized to target_size.
    Uses PIL to avoid OpenCV dependency in pure Docker testing.
    """
    if patch.ndim == 3 and patch.shape[2] == 3:
        # Luminance weighting (Rec. 601)
        gray = 0.2989 * patch[:, :, 0] + 0.5870 * patch[:, :, 1] + 0.1140 * patch[:, :, 2]
    elif patch.ndim == 2:
        gray = patch.astype(np.float32)
    else:
        raise ValueError(f"Unexpected patch dimensions: {patch.shape}")

    im = Image.fromarray(gray.astype(np.uint8)).resize(target_size, resample=Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


class ActiveSpeakerSelector:
    """
    Active Speaker Selector for multi-party conversational video clips.

    Matches detected faces across frames into temporal tracks, scores tracks
    via brightness-normalized mouth motion energy, and extracts margin-expanded
    face crops for downstream CLIP encoding.
    """

    def __init__(
        self,
        iou_threshold: float = 0.30,
        min_prob: float = 0.85,
        num_target_crops: int = 4,
        margin: float = 0.20,
    ):
        self.iou_threshold = iou_threshold
        self.min_prob = min_prob
        self.num_target_crops = num_target_crops
        self.margin = margin

    def sample_frames(self, video_path: Union[str, Path], num_frames: int = 8) -> Optional[List[np.ndarray]]:
        """
        Uniformly sample num_frames RGB frames from an mp4 video file.
        Returns None if video is corrupt or unreadable.
        """
        try:
            import cv2
        except ImportError:
            raise ImportError("OpenCV (cv2) is required to decode video files from disk.")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return None

        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        frames: List[np.ndarray] = []

        current_idx = 0
        target_idx_set = set(frame_indices)

        for f_idx in range(total_frames):
            ret, bgr_frame = cap.read()
            if not ret:
                break
            if f_idx in target_idx_set:
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                frames.append(rgb_frame)
                if len(frames) == num_frames:
                    break

        cap.release()
        if len(frames) < num_frames:
            if not frames:
                return None
            # Pad by repeating last frame
            while len(frames) < num_frames:
                frames.append(frames[-1].copy())

        return frames

    def track_faces(
        self,
        detections_per_frame: List[List[Tuple[Sequence[float], Sequence[Sequence[float]], float]]],
    ) -> List[FaceTrack]:
        """
        Greedily match face bounding boxes across consecutive frames into FaceTracks.
        """
        tracks: List[FaceTrack] = []
        next_track_id = 0

        for frame_idx, frame_dets in enumerate(detections_per_frame):
            # Filter high confidence detections
            valid_dets: List[FaceDetection] = []
            for item in frame_dets:
                if isinstance(item, FaceDetection):
                    if item.prob >= self.min_prob:
                        valid_dets.append(item)
                    continue
                box, landmarks, prob = item
                if prob >= self.min_prob:
                    valid_dets.append(
                        FaceDetection(
                            frame_idx=frame_idx,
                            box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                            landmarks=np.asarray(landmarks, dtype=np.float32),
                            prob=float(prob),
                        )
                    )

            if frame_idx == 0:
                # Initialize tracks for all frame 0 detections
                for d in valid_dets:
                    track = FaceTrack(track_id=next_track_id, detections=[d])
                    next_track_id += 1
                    tracks.append(track)
                continue

            # Identify active tracks from the immediately preceding frame
            active_tracks = [t for t in tracks if t.detections[-1].frame_idx == frame_idx - 1]

            matched_track_ids = set()
            unmatched_dets: List[FaceDetection] = []

            for d in valid_dets:
                best_iou = -1.0
                best_track: Optional[FaceTrack] = None

                for t in active_tracks:
                    if t.track_id in matched_track_ids:
                        continue
                    last_box = t.detections[-1].box
                    iou = compute_iou(d.box, last_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_track = t

                if best_track is not None and best_iou >= self.iou_threshold:
                    best_track.detections.append(d)
                    matched_track_ids.add(best_track.track_id)
                else:
                    unmatched_dets.append(d)

            # Start new tracks for unmatched detections
            for d in unmatched_dets:
                track = FaceTrack(track_id=next_track_id, detections=[d])
                next_track_id += 1
                tracks.append(track)

        return tracks

    def compute_mouth_roi(
        self,
        landmarks: np.ndarray,
        frame_shape: Tuple[int, int],
    ) -> Tuple[int, int, int, int]:
        """
        Compute mouth region of interest (ROI) from 5-point face landmarks:
          landmarks[3]: mouth_left (x, y)
          landmarks[4]: mouth_right (x, y)
        """
        H, W = frame_shape[:2]
        mouth_left = landmarks[3]
        mouth_right = landmarks[4]

        cx = 0.5 * (float(mouth_left[0]) + float(mouth_right[0]))
        cy = 0.5 * (float(mouth_left[1]) + float(mouth_right[1]))

        dx = float(mouth_right[0]) - float(mouth_left[0])
        dy = float(mouth_right[1]) - float(mouth_left[1])
        mw = max(8.0, math.sqrt(dx * dx + dy * dy))

        x1 = max(0, int(round(cx - 0.7 * mw)))
        y1 = max(0, int(round(cy - 0.45 * mw)))
        x2 = min(W, int(round(cx + 0.7 * mw)))
        y2 = min(H, int(round(cy + 0.45 * mw)))

        return (x1, y1, x2, y2)

    def compute_track_score(
        self,
        track: FaceTrack,
        frames: List[np.ndarray],
        num_frames: int = 8,
    ) -> float:
        """
        Compute active speaker score using brightness-normalized mouth motion energy,
        penalizing short/sporadic tracks and tiny background faces.
        """
        K = track.length
        if K <= 0:
            return 0.0

        H, W = frames[0].shape[:2]
        frame_area = float(H * W)

        # Scale by track length and bounding box area
        track_len_factor = math.sqrt(float(K) / float(max(1, num_frames)))
        mean_area = track.mean_area
        # Saturated area scaling (full weight if box area >= 1% of frame)
        area_factor = min(1.0, math.sqrt(mean_area / max(1.0, 0.01 * frame_area)))

        if K == 1:
            # Single-frame track has 0 motion; score purely by confidence & area
            return float(mean_area * track.mean_prob * 1e-4)

        # Extract normalized mouth patches across track detections
        norm_patches: List[np.ndarray] = []
        for det in track.detections:
            frame = frames[det.frame_idx]
            mx1, my1, mx2, my2 = self.compute_mouth_roi(det.landmarks, (H, W))

            if mx2 - mx1 < 2 or my2 - my1 < 2:
                patch = np.zeros((32, 32), dtype=np.float32)
            else:
                crop = frame[my1:my2, mx1:mx2]
                patch = _to_grayscale_and_resize(crop, target_size=(32, 32))

            # Per-patch z-score brightness normalization
            std = float(patch.std())
            patch_norm = (patch - float(patch.mean())) / (std + 1e-5)
            norm_patches.append(patch_norm)

        # Consecutive frame-to-frame L1 differences
        diffs = [
            float(np.mean(np.abs(norm_patches[i] - norm_patches[i - 1])))
            for i in range(1, len(norm_patches))
        ]
        mouth_motion_energy = float(np.mean(diffs)) if diffs else 0.0

        score = mouth_motion_energy * track_len_factor * area_factor
        return float(score)

    def crop_face_with_margin(
        self,
        frame: np.ndarray,
        box: Sequence[float],
    ) -> np.ndarray:
        """
        Crop face region with a margin (default 20%) to capture jaw and eyebrows.
        """
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = box

        w = float(x2 - x1)
        h = float(y2 - y1)

        cx1 = max(0, int(round(x1 - self.margin * w)))
        cy1 = max(0, int(round(y1 - self.margin * h)))
        cx2 = min(W, int(round(x2 + self.margin * w)))
        cy2 = min(H, int(round(y2 + self.margin * h)))

        if cx2 <= cx1 or cy2 <= cy1:
            # Fallback to unmargined box or minimal crop
            cx1 = max(0, int(round(x1)))
            cy1 = max(0, int(round(y1)))
            cx2 = min(W, int(round(x2)))
            cy2 = min(H, int(round(y2)))

        crop = frame[cy1:cy2, cx1:cx2]
        return crop

    def select(
        self,
        frames: Optional[List[np.ndarray]],
        detections_per_frame: Optional[List[List[Any]]],
    ) -> Optional[Dict[str, Any]]:
        """Convenience alias for select_active_speaker_crops with None-safety."""
        if frames is None or detections_per_frame is None:
            return None
        return self.select_active_speaker_crops(frames, detections_per_frame)

    def select_active_speaker_crops(
        self,
        frames: List[np.ndarray],
        detections_per_frame: List[List[Tuple[Sequence[float], Sequence[Sequence[float]], float]]],
    ) -> Optional[Dict[str, Any]]:
        """
        Select the active speaker and extract exactly `num_target_crops` (default 4) face crops.

        Parameters
        ----------
        frames : List[np.ndarray]
            List of 8 RGB frames of shape (H, W, 3).
        detections_per_frame : List[List[Tuple[box, landmarks, prob]]]
            Detections for each frame.

        Returns
        -------
        dict or None
            If valid faces are detected:
              - "crops": List of 4 RGB uint8 numpy arrays.
              - "track_id": int
              - "track_score": float
              - "track_length": int
              - "mean_box_area": float
              - "num_faces_mean": float
            If zero valid faces detected across all frames:
              - None (Caller must set mask = 0.0; NO wide-shot full frames!)
        """
        if not frames or not detections_per_frame:
            return None

        tracks = self.track_faces(detections_per_frame)
        if not tracks:
            return None


        num_faces_per_frame = [len(dets) for dets in detections_per_frame]
        num_faces_mean = float(np.mean(num_faces_per_frame))

        # Score tracks
        scored_tracks = []
        for track in tracks:
            score = self.compute_track_score(track, frames, num_frames=len(frames))
            scored_tracks.append((score, track))

        scored_tracks.sort(key=lambda x: x[0], reverse=True)
        best_score, best_track = scored_tracks[0]

        # Extract margin-expanded face crops for best track
        crops: List[np.ndarray] = []
        for det in best_track.detections:
            frame = frames[det.frame_idx]
            crop = self.crop_face_with_margin(frame, det.box)
            if crop.size > 0 and crop.shape[0] >= 4 and crop.shape[1] >= 4:
                crops.append(crop)


        if not crops:
            return None

        # Sample or cycle to exactly `num_target_crops` (4)
        M = len(crops)
        if M >= self.num_target_crops:
            indices = np.linspace(0, M - 1, self.num_target_crops, dtype=int)
            final_crops = [crops[i] for i in indices]
        else:
            final_crops = [crops[i % M] for i in range(self.num_target_crops)]

        return {
            "crops": final_crops,
            "track_id": best_track.track_id,
            "track_score": float(best_score),
            "track_length": best_track.length,
            "mean_box_area": float(best_track.mean_area),
            "num_faces_mean": num_faces_mean,
        }
