from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class PhoneDetector:
    def __init__(self, model_path, min_confidence=0.55):
        if not 0 < min_confidence <= 1:
            raise ValueError("Telefon algılama eşiği 0 ile 1 arasında olmalıdır.")
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Telefon algılama modeli bulunamadı: {model_path}")

        options = vision.ObjectDetectorOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            score_threshold=min_confidence,
            max_results=10,
        )
        self._detector = vision.ObjectDetector.create_from_options(options)

    def detect(self, frame):
        if frame is None or frame.size == 0:
            raise ValueError("Telefon algılama için kamera görüntüsü boş.")
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._detector.detect(image)
        return any(
            category.category_name
            and category.category_name.casefold()
            in {"cell phone", "mobile phone"}
            for detection in result.detections
            for category in detection.categories
        )

    def close(self):
        self._detector.close()
