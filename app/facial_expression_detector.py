import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import cv2
import numpy as np
from typing import List

class FacialExpressionDetector:
    def __init__(self, model_name: str = "trpakov/vit-face-expression"):
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageClassification.from_pretrained(model_name)
        self.model.eval()

    def extract_faces(self, video_path: str, frame_skip: int = 15) -> List[np.ndarray]:
        """Extract frames (every nth frame) from video."""
        faces = []
        cap = cv2.VideoCapture(video_path)
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_skip == 0:
                # Convert frame to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces.append(rgb_frame)

            frame_count += 1

        cap.release()
        return faces

    def predict_expression(self, image: np.ndarray) -> str:
        """Predict facial expression from a single image frame."""
        img = Image.fromarray(image)
        inputs = self.processor(images=img, return_tensors="pt")

        with torch.no_grad():
            logits = self.model(**inputs).logits
            predicted_id = int(torch.argmax(logits, dim=-1))
            expression = self.model.config.id2label[predicted_id]

        return expression

    def analyze_video(self, video_path: str) -> str:
        """Analyze multiple frames and return the most common expression."""
        faces = self.extract_faces(video_path)
        if not faces:
            return "No face detected"

        expressions = [self.predict_expression(face) for face in faces]
        most_common = max(set(expressions), key=expressions.count)
        return most_common


