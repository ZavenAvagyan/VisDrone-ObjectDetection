"""Factory for creating detection models."""

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, retinanet_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FasterRCNN
from torchvision.models.detection.retinanet import RetinaNet
from typing import Optional, Union
import warnings

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    warnings.warn("ultralytics not available. YOLOv11 models will not work. Install with: pip install ultralytics")


def create_detection_model(model_name: str = "faster_rcnn",
                          backbone: str = "resnet50_fpn",
                          num_classes: int = 10,
                          pretrained: bool = True,
                          min_size: int = 800,
                          max_size: int = 1333,
                          yolo_variant: Optional[str] = None) -> Union[torch.nn.Module, 'YOLOModelWrapper']:
    """
    Create a detection model.
    
    Args:
        model_name: Model name ("faster_rcnn", "retinanet", or "yolo11")
        backbone: Backbone name (for torchvision models: "resnet50_fpn")
        num_classes: Number of classes (excluding background for torchvision, total for YOLO)
        pretrained: Whether to use pretrained weights
        min_size: Minimum image size (for torchvision models)
        max_size: Maximum image size (for torchvision models)
        yolo_variant: YOLO variant ("nano", "small", "medium", "large", "x") - only for YOLO models
        
    Returns:
        Detection model (torchvision model or YOLOModelWrapper)
    """
    # Note: torchvision models expect num_classes including background
    # VisDrone has 12 classes (0-11), but we typically use 1-11 (0 is ignored)
    # So we need num_classes = 12 (11 classes + 1 background)
    # But if we filter ignored, we have 11 classes, so num_classes = 12 (11 + 1 background)
    # Actually, torchvision models add background automatically, so we pass num_classes = 11
    
    if model_name == "faster_rcnn":
        if backbone == "resnet50_fpn":
            model = fasterrcnn_resnet50_fpn(
                pretrained=pretrained,
                num_classes=num_classes + 1,  # +1 for background
                min_size=min_size,
                max_size=max_size
            )
        else:
            raise ValueError(f"Unsupported backbone for Faster R-CNN: {backbone}")
    
    elif model_name == "retinanet":
        if backbone == "resnet50_fpn":
            model = retinanet_resnet50_fpn(
                pretrained=pretrained,
                num_classes=num_classes + 1,  # +1 for background
                min_size=min_size,
                max_size=max_size
            )
        else:
            raise ValueError(f"Unsupported backbone for RetinaNet: {backbone}")
    
    elif model_name == "yolo11" or model_name.startswith("yolo"):
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError("ultralytics is required for YOLO models. Install with: pip install ultralytics")
        
        # YOLO variant: nano, small, medium, large, x
        if yolo_variant is None:
            yolo_variant = "nano"  # Default to nano
        
        # Create YOLO model
        from .yolo_wrapper import YOLOModelWrapper
        model = YOLOModelWrapper(
            variant=yolo_variant,
            num_classes=num_classes,
            pretrained=pretrained,
            img_size=min_size  # YOLO uses square images
        )
    
    else:
        raise ValueError(f"Unsupported model name: {model_name}. Choose from: faster_rcnn, retinanet, yolo11")
    
    return model
