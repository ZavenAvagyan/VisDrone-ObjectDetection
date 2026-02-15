"""Model modules for VisDrone tasks."""

from .detection_model_factory import create_detection_model
from .detection_module import DetectionModule

try:
    from .yolo_lightning_module import YOLODetectionModule
    __all__ = ['create_detection_model', 'DetectionModule', 'YOLODetectionModule']
except ImportError:
    __all__ = ['create_detection_model', 'DetectionModule']
