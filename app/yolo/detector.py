from ultralytics import YOLO

class YoloDetector:
    def __init__(self):
        self.model = YOLO('yolov8n.pt')

    def detect(self, frame):
        return self.model(frame, imgsz=320)[0]

    def draw(self, results):
        return results.plot()
