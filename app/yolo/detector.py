# app/yolo/detector.py
from ultralytics import YOLO
import cv2
import numpy as np
from typing import List, Dict, Any, Optional

class YoloDetector:
    def __init__(self, model_path: str = 'models/yolov8n.pt', 
                 confidence: float = 0.5, device: str = 'cpu'):
        """
        Initialize YOLO detector
        
        Args:
            model_path: Path to YOLO model file
            confidence: Detection confidence threshold
            device: 'cpu' or 'gpu/cuda'
        """
        self.model_path = model_path
        self.confidence = confidence
        self.device = device
        self.model = YOLO(model_path)
        self.model.to(device)
        
    def detect(self, frame: np.ndarray, imgsz: int = 640) -> Any:
        """Run detection on frame"""
        return self.model(frame, conf=self.confidence, imgsz=imgsz, device=self.device)[0]
    
    def draw(self, results: Any) -> np.ndarray:
        """Draw detections on frame"""
        return results.plot()
    
    def get_detection_info(self, results: Any) -> List[Dict]:
        """Extract detection information"""
        detections = []
        
        if results.boxes is not None:
            boxes = results.boxes
            for box in boxes:
                detection = {
                    'class_id': int(box.cls[0]),
                    'class_name': results.names[int(box.cls[0])],
                    'confidence': float(box.conf[0]),
                    'bbox': box.xyxy[0].tolist()
                }
                detections.append(detection)
        
        return detections
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            'model_path': self.model_path,
            'confidence': self.confidence,
            'device': self.device,
            'num_classes': len(self.model.names) if hasattr(self.model, 'names') else 0,
            'class_names': list(self.model.names.values()) if hasattr(self.model, 'names') else []
        }