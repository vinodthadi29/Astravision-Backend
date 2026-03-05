from ultralytics import YOLO
import torch

# Patch torch.load to bypass weights_only=True errors in PyTorch > 2.0 with YOLO
_original_load = torch.load
def _safe_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _safe_load

class ObjectDetector:
    def __init__(self):
        print("Loading YOLOv8n Engine...")
        # Automatically downloads the nano model (lightweight and very fast)
        self.model = YOLO('yolov8n.pt')

    def detect(self, img_path):
        """Runs YOLOv8 and returns bounding box coordinates for the UI."""
        results = self.model(img_path)
        boxes = []
        
        for result in results:
            for box in result.boxes:
                # Extract coordinates, confidence, and class label
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = self.model.names[cls]
                
                # Only keep detections with decent confidence
                if conf > 0.3:
                    boxes.append({
                        "x1": int(x1), "y1": int(y1), 
                        "x2": int(x2), "y2": int(y2),
                        "label": label, 
                        "confidence": conf
                    })
        return boxes