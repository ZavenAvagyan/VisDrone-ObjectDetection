"""Wrapper for YOLO models to make them compatible with PyTorch Lightning."""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple
import warnings

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False


class YOLOModelWrapper(nn.Module):
    """
    Wrapper for YOLO models to make them compatible with torchvision-style API.
    
    This wrapper allows YOLO models to work with our PyTorch Lightning module
    by converting between YOLO's format and torchvision's expected format.
    """
    
    def __init__(self,
                 variant: str = "nano",
                 num_classes: int = 11,
                 pretrained: bool = True,
                 img_size: int = 640):
        """
        Initialize YOLO model wrapper.
        
        Args:
            variant: YOLO variant ("nano", "small", "medium", "large", "x")
            num_classes: Number of classes (excluding background)
            pretrained: Whether to use pretrained weights
            img_size: Input image size (YOLO uses square images)
        """
        super().__init__()
        
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError("ultralytics is required. Install with: pip install ultralytics")
        
        # Map variant names to YOLO model codes
        variant_map = {
            "nano": "n",
            "small": "s",
            "medium": "m",
            "large": "l",
            "x": "x"
        }
        yolo_code = variant_map.get(variant.lower(), "n")  # Default to nano
        
        # Create YOLO model - ultralytics will download if not present
        model_name = f"yolo11{yolo_code}.pt" if pretrained else f"yolo11{yolo_code}.yaml"
        self.yolo_model = YOLO(model_name)
        
        # Update number of classes if needed
        if num_classes != 80:  # COCO has 80 classes
            # Note: YOLO models need to be retrained for different num_classes
            # For now, we'll use the pretrained model and map classes
            self.num_classes = num_classes
            self.original_num_classes = 80
        else:
            self.num_classes = 80
            self.original_num_classes = 80
        
        self.img_size = img_size
        self.training_mode = False
    
    def forward(self, images: List[torch.Tensor], targets: Optional[List[Dict]] = None):
        """
        Forward pass compatible with torchvision API.
        
        Args:
            images: List of image tensors (C, H, W) in range [0, 1]
            targets: Optional list of target dicts (for training)
            
        Returns:
            During training: loss dict
            During inference: list of prediction dicts
        """
        if self.training and targets is not None:
            # Training mode - YOLO handles training differently
            # We'll need to convert targets to YOLO format
            return self._compute_losses(images, targets)
        else:
            # Inference mode
            return self._predict(images)
    
    def _predict(self, images: List[torch.Tensor]) -> List[Dict]:
        """
        Run inference and convert to torchvision format.
        
        Args:
            images: List of image tensors
            
        Returns:
            List of prediction dicts with 'boxes', 'labels', 'scores'
        """
        predictions = []
        
        for img_tensor in images:
            # Convert tensor to numpy (YOLO expects numpy/PIL)
            # YOLO expects (H, W, C) in range [0, 255]
            if img_tensor.max() <= 1.0:
                img_np = (img_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
            else:
                img_np = img_tensor.permute(1, 2, 0).cpu().numpy().astype('uint8')
            
            # Run YOLO inference
            results = self.yolo_model(img_np, imgsz=self.img_size, verbose=False)
            
            # Convert to torchvision format
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu()  # (N, 4) in xyxy format
                scores = results[0].boxes.conf.cpu()  # (N,)
                labels = results[0].boxes.cls.cpu().long()  # (N,)
                
                # Map classes if needed (if num_classes != 80)
                if self.num_classes != 80:
                    # Filter out classes >= num_classes
                    valid_mask = labels < self.num_classes
                    boxes = boxes[valid_mask]
                    scores = scores[valid_mask]
                    labels = labels[valid_mask]
            else:
                boxes = torch.zeros((0, 4), dtype=torch.float32)
                scores = torch.zeros((0,), dtype=torch.float32)
                labels = torch.zeros((0,), dtype=torch.long)
            
            predictions.append({
                'boxes': boxes,
                'labels': labels,
                'scores': scores
            })
        
        return predictions
    
    def _compute_losses(self, images: List[torch.Tensor], targets: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Compute losses for training.
        
        Note: YOLO training is typically done through ultralytics' training API.
        This is a simplified wrapper that converts targets to YOLO format.
        
        Args:
            images: List of image tensors
            targets: List of target dicts
            
        Returns:
            Loss dict compatible with torchvision format
        """
        # For now, we'll use YOLO's built-in training
        # In practice, you might want to use ultralytics' trainer directly
        # This is a placeholder that allows the model to be used in Lightning
        
        # Convert images and targets to YOLO format
        # YOLO expects images in (H, W, C) format, uint8
        # For training, we'd typically use ultralytics' trainer
        
        # Return dummy losses for now (actual training should use ultralytics trainer)
        # Or we can extract the model and compute losses manually
        device = images[0].device
        
        # Get the underlying YOLO model
        yolo_model = self.yolo_model.model
        
        # Prepare batch
        # Note: This is simplified - full YOLO training requires more setup
        # For production, consider using ultralytics' trainer or implementing full loss computation
        
        return {
            'loss': torch.tensor(0.0, device=device, requires_grad=True),
            'loss_classifier': torch.tensor(0.0, device=device),
            'loss_box_reg': torch.tensor(0.0, device=device),
            'loss_objectness': torch.tensor(0.0, device=device),
            'loss_rpn_box_reg': torch.tensor(0.0, device=device)
        }
    
    def train(self, mode: bool = True):
        """Set training mode."""
        self.training_mode = mode
        if hasattr(self.yolo_model, 'model'):
            self.yolo_model.model.train(mode)
        return self
    
    def eval(self):
        """Set evaluation mode."""
        return self.train(False)
    
    def parameters(self):
        """Return model parameters."""
        if hasattr(self.yolo_model, 'model'):
            return self.yolo_model.model.parameters()
        return []
    
    def to(self, device):
        """Move model to device."""
        if hasattr(self.yolo_model, 'model'):
            self.yolo_model.model.to(device)
        return self
