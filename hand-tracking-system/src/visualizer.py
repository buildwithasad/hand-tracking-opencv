"""Drawing utilities for hand landmarks."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from mediapipe.tasks.python.vision import HandLandmarksConnections

from .hand_detector import HandDetectionResult


class HandVisualizer:
    """Renders hand landmarks, connections, and labels on frames."""

    _CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS
    _LANDMARK_NAMES = [
        "WRIST",
        "THUMB_CMC",
        "THUMB_MCP",
        "THUMB_IP",
        "THUMB_TIP",
        "INDEX_MCP",
        "INDEX_PIP",
        "INDEX_DIP",
        "INDEX_TIP",
        "MIDDLE_MCP",
        "MIDDLE_PIP",
        "MIDDLE_DIP",
        "MIDDLE_TIP",
        "RING_MCP",
        "RING_PIP",
        "RING_DIP",
        "RING_TIP",
        "PINKY_MCP",
        "PINKY_PIP",
        "PINKY_DIP",
        "PINKY_TIP",
    ]

    _HAND_COLORS = [
        ((0, 255, 0), (0, 200, 255)),
        ((255, 128, 0), (255, 0, 180)),
    ]

    def draw_live(
        self,
        frame: np.ndarray,
        detections: Sequence[HandDetectionResult],
    ) -> np.ndarray:
        """Draw lightweight live tracking overlays."""
        output = frame.copy()
        for index, detection in enumerate(detections):
            point_color, line_color = self._HAND_COLORS[index % len(self._HAND_COLORS)]
            self._draw_connections(output, detection.landmarks, line_color)
            self._draw_points(output, detection.landmarks, point_color, radius=4)
            self._draw_hand_label(output, detection)
        return output

    def draw_frozen(
        self,
        frame: np.ndarray,
        detections: Sequence[HandDetectionResult],
    ) -> np.ndarray:
        """Draw detailed landmark labels for a captured still image."""
        output = frame.copy()
        overlay = output.copy()
        cv2.rectangle(overlay, (0, 0), (output.shape[1], 72), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, output, 0.35, 0, output)
        cv2.putText(
            output,
            "CAPTURED - Landmark points shown. Press R to resume live view.",
            (16, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        for index, detection in enumerate(detections):
            point_color, line_color = self._HAND_COLORS[index % len(self._HAND_COLORS)]
            self._draw_connections(output, detection.landmarks, line_color)
            self._draw_points(output, detection.landmarks, point_color, radius=6)
            self._draw_numbered_labels(output, detection.landmarks, point_color)
            self._draw_hand_label(output, detection, y_offset=96 + index * 28)

        if not detections:
            cv2.putText(
                output,
                "No hands detected in captured frame.",
                (16, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        return output

    def draw_hud(self, frame: np.ndarray, mode_text: str) -> np.ndarray:
        """Draw on-screen controls and current mode."""
        output = frame.copy()
        panel = output.copy()
        cv2.rectangle(panel, (0, output.shape[0] - 56), (output.shape[1], output.shape[0]), (20, 20, 20), -1)
        cv2.addWeighted(panel, 0.55, output, 0.45, 0, output)
        cv2.putText(
            output,
            f"{mode_text}  |  C or SPACE: Capture  |  R: Resume live  |  Q or ESC: Quit",
            (16, output.shape[0] - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        return output

    def _draw_connections(
        self,
        frame: np.ndarray,
        landmarks: Sequence[Tuple[int, int]],
        color: Tuple[int, int, int],
    ) -> None:
        for connection in self._CONNECTIONS:
            start = landmarks[connection.start]
            end = landmarks[connection.end]
            cv2.line(frame, start, end, color, 2, cv2.LINE_AA)

    def _draw_points(
        self,
        frame: np.ndarray,
        landmarks: Iterable[Tuple[int, int]],
        color: Tuple[int, int, int],
        radius: int,
    ) -> None:
        for point in landmarks:
            cv2.circle(frame, point, radius, color, -1, cv2.LINE_AA)
            cv2.circle(frame, point, radius + 2, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_numbered_labels(
        self,
        frame: np.ndarray,
        landmarks: Sequence[Tuple[int, int]],
        color: Tuple[int, int, int],
    ) -> None:
        for index, (x, y) in enumerate(landmarks):
            label = f"{index}"
            cv2.putText(
                frame,
                label,
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
            if index < len(self._LANDMARK_NAMES):
                cv2.putText(
                    frame,
                    self._LANDMARK_NAMES[index],
                    (x + 8, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

    def _draw_hand_label(
        self,
        frame: np.ndarray,
        detection: HandDetectionResult,
        y_offset: int = 28,
    ) -> None:
        if not detection.landmarks:
            return
        anchor_x, anchor_y = detection.landmarks[0]
        cv2.putText(
            frame,
            f"{detection.handedness} hand",
            (max(16, anchor_x - 40), max(y_offset, anchor_y - 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
