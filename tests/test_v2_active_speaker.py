"""
Unit tests for ActiveSpeakerSelector (Stage 2 Visual Pipeline).

Verifies:
  1. ActiveSpeakerSelector chooses the speaking face (Face B) over a larger static face
     experiencing dramatic background lighting flicker (Face A).
  2. Exactly 4 margin-expanded (20% margin) RGB face crops are returned.
  3. Clean fallback to None (mask = 0.0) when 0 faces are detected.
  4. Multi-frame IoU tracking correctly links bounding boxes across consecutive frames.
"""

import unittest
import numpy as np

from src.multimodal.active_speaker_vision import (
    ActiveSpeakerSelector,
    FaceDetection,
    FaceTrack,
    compute_iou,
)


class TestActiveSpeakerSelector(unittest.TestCase):
    """Test active speaker identification and face tracking."""

    def setUp(self):
        self.selector = ActiveSpeakerSelector(
            iou_threshold=0.30,
            min_prob=0.85,
            num_target_crops=4,
            margin=0.20,
        )

    def test_compute_iou(self):
        """Verify IoU calculation on known boxes."""
        box1 = [10, 10, 100, 100]
        box2 = [10, 10, 100, 100]
        self.assertAlmostEqual(compute_iou(box1, box2), 1.0)

        box3 = [100, 100, 200, 200]
        self.assertAlmostEqual(compute_iou(box1, box3), 0.0)

        # 50% overlap box
        box4 = [10, 10, 55, 100]  # width 45, height 90 = 4050
        iou = compute_iou(box1, box4)
        self.assertGreater(iou, 0.4)
        self.assertLess(iou, 0.6)

    def test_active_speaker_selection_two_faces_with_flicker(self):
        """
        Synthesize 8 frames containing two faces:
          - Face A: larger bounding box, static mouth, flickering global lighting.
          - Face B: slightly smaller bounding box, active speech mouth oscillation.
        Verify selector picks Face B, returns 4 valid RGB crops, and applies 20% margin.
        """
        num_frames = 8
        H, W = 300, 500
        flicker_factors = [1.0, 1.5, 0.7, 1.4, 0.8, 1.6, 0.6, 1.3]

        frames = []
        detections_per_frame = []

        # Box definitions:
        # Face A: (50, 50, 200, 200) -> width=150, height=150, area=22,500 (larger)
        box_a = [50, 50, 200, 200]
        landmarks_a = [
            [80, 90],    # left eye
            [170, 90],   # right eye
            [125, 120],  # nose
            [95, 160],   # mouth left
            [155, 160],  # mouth right
        ]

        # Face B: (250, 60, 370, 180) -> width=120, height=120, area=14,400 (smaller)
        box_b = [250, 60, 370, 180]
        landmarks_b = [
            [270, 90],   # left eye
            [350, 90],   # right eye
            [310, 115],  # nose
            [285, 150],  # mouth left
            [335, 150],  # mouth right
        ]

        for t in range(num_frames):
            # Frame with global illumination flicker
            frame = np.ones((H, W, 3), dtype=np.float32) * (100.0 * flicker_factors[t])

            # Draw Face A: static mouth pattern that scales with global lighting
            frame[150:170, 100:150] = 50.0 * flicker_factors[t]

            # Draw Face B: oscillating mouth pattern simulating speech
            # In even frames: mouth is dark (open, low pixel value)
            # In odd frames: mouth is light (closed, high pixel value)
            if t % 2 == 0:
                frame[145:160, 290:330] = 20.0
            else:
                frame[145:160, 290:330] = 180.0

            uint8_frame = np.clip(frame, 0, 255).astype(np.uint8)
            frames.append(uint8_frame)

            # Both faces detected with high confidence
            dets = [
                (box_a, landmarks_a, 0.96),
                (box_b, landmarks_b, 0.94),
            ]
            detections_per_frame.append(dets)

        # Run ActiveSpeakerSelector
        result = self.selector.select_active_speaker_crops(frames, detections_per_frame)

        self.assertIsNotNone(result, "Expected non-None result for valid video with faces.")
        self.assertIn("crops", result)
        self.assertIn("track_score", result)
        self.assertIn("mean_box_area", result)

        crops = result["crops"]
        self.assertEqual(len(crops), 4, "Expected exactly 4 face crops.")

        # Face A has area 22,500; Face B has area 14,400
        # Assert that the active speaker chosen is Face B (not the larger Face A)
        self.assertAlmostEqual(result["mean_box_area"], 14400.0, delta=100.0)
        self.assertGreater(result["track_score"], 0.2, "Expected positive active speaker score.")

        # Verify crop shapes include 20% margin:
        # Face B box width = 120, height = 120. With 20% margin on each side:
        # width_margined = 120 + 2 * (0.2 * 120) = 168
        # height_margined = 120 + 2 * (0.2 * 120) = 168
        for crop in crops:
            self.assertEqual(crop.ndim, 3)
            self.assertEqual(crop.shape[2], 3)
            self.assertEqual(crop.dtype, np.uint8)
            # Tolerances for integer rounding
            self.assertAlmostEqual(crop.shape[0], 168, delta=2)
            self.assertAlmostEqual(crop.shape[1], 168, delta=2)

    def test_zero_faces_returns_none(self):
        """Verify that zero detected faces cleanly returns None (mask = 0.0 policy)."""
        num_frames = 8
        frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(num_frames)]
        empty_detections = [[] for _ in range(num_frames)]

        result = self.selector.select_active_speaker_crops(frames, empty_detections)
        self.assertIsNone(result, "Expected None when zero faces are detected.")

    def test_single_frame_detection_fallback(self):
        """Verify fallback when detections appear in only 1 frame."""
        frames = [np.ones((200, 200, 3), dtype=np.uint8) * 128 for _ in range(8)]
        # Detections only in frame 0
        dets = [
            [([20, 20, 80, 80], [[30, 40], [70, 40], [50, 50], [40, 70], [60, 70]], 0.95)],
            [], [], [], [], [], [], []
        ]

        result = self.selector.select_active_speaker_crops(frames, dets)
        self.assertIsNotNone(result)
        # Should repeat the single crop to reach 4 crops
        self.assertEqual(len(result["crops"]), 4)


if __name__ == "__main__":
    unittest.main()
