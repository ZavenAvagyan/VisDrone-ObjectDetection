"""Utilities for logging visualizations to TensorBoard."""

import torch
import torchvision
from torchvision.utils import draw_bounding_boxes
from typing import List, Dict, Optional


# VisDrone class names (10 classes)
VISDRONE_CLASSES = [
    "ignored regions",
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
    "others"
]


def draw_boxes_on_image(image: torch.Tensor, boxes: torch.Tensor, 
                       labels: torch.Tensor, scores: Optional[torch.Tensor] = None,
                       class_names: Optional[List[str]] = None) -> torch.Tensor:
    """
    Draw bounding boxes on an image.
    
    Args:
        image: Tensor of shape (C, H, W) in range [0, 1]
        boxes: Tensor of shape (N, 4) in (x1, y1, x2, y2) format
        labels: Tensor of shape (N,) with class indices
        scores: Optional tensor of shape (N,) with confidence scores
        class_names: Optional list of class names
        
    Returns:
        Image tensor with drawn boxes
    """
    if boxes.numel() == 0:
        return image
    
    # Convert image to uint8 if needed
    if image.max() <= 1.0:
        image = (image * 255).byte()
    else:
        image = image.byte()
    
    # Prepare labels for drawing
    if class_names is None:
        class_names = VISDRONE_CLASSES
    
    label_texts = []
    for i, label_idx in enumerate(labels):
        label_name = class_names[int(label_idx)]
        if scores is not None:
            label_texts.append(f"{label_name} {scores[i]:.2f}")
        else:
            label_texts.append(label_name)
    
    # Draw boxes
    # Note: draw_bounding_boxes expects boxes in (x1, y1, x2, y2) format
    # and labels as a list of strings
    vis_image = draw_bounding_boxes(
        image,
        boxes,
        labels=label_texts,
        width=2
    )
    
    return vis_image.float() / 255.0


def log_detection_images(logger, images: torch.Tensor, pred_boxes: List[torch.Tensor],
                         pred_labels: List[torch.Tensor], pred_scores: List[torch.Tensor],
                         gt_boxes: List[torch.Tensor], gt_labels: List[torch.Tensor],
                         step: int, prefix: str = "val"):
    """
    Log detection visualizations to TensorBoard.
    
    Args:
        logger: PyTorch Lightning logger
        images: Tensor of shape (B, C, H, W) - normalized images
        pred_boxes: List of B tensors, each of shape (N, 4)
        pred_labels: List of B tensors, each of shape (N,)
        pred_scores: List of B tensors, each of shape (N,)
        gt_boxes: List of B tensors, each of shape (M, 4)
        gt_labels: List of B tensors, each of shape (M,)
        step: Current step/epoch number
        prefix: Prefix for log key (e.g., "val", "train")
    """
    batch_size = images.shape[0]
    vis_images = []
    
    # Denormalize images for visualization
    device = images.device
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    
    for i in range(min(batch_size, len(pred_boxes))):
        # Denormalize image
        img = images[i].clone()
        img = img * std + mean
        img = torch.clamp(img, 0, 1)
        
        # Draw both GT and predictions on the same image
        # First draw GT boxes (we'll use a simple approach with separate calls)
        # For better visualization, combine boxes and use different colors
        
        # Combine GT and pred boxes for visualization
        all_boxes = []
        all_labels = []
        all_scores = []
        
        # Add GT boxes (with score 1.0 to indicate GT)
        if len(gt_boxes[i]) > 0:
            all_boxes.append(gt_boxes[i])
            all_labels.append(gt_labels[i])
            all_scores.append(torch.ones(len(gt_boxes[i]), device=gt_boxes[i].device))
        
        # Add predicted boxes
        if len(pred_boxes[i]) > 0:
            all_boxes.append(pred_boxes[i])
            all_labels.append(pred_labels[i])
            all_scores.append(pred_scores[i] if i < len(pred_scores) else None)
        
        if len(all_boxes) > 0:
            # Concatenate all boxes
            combined_boxes = torch.cat(all_boxes, dim=0)
            combined_labels = torch.cat(all_labels, dim=0)
            combined_scores = torch.cat([s for s in all_scores if s is not None], dim=0) if any(s is not None for s in all_scores) else None
            
            vis_img = draw_boxes_on_image(
                img,
                combined_boxes,
                combined_labels,
                combined_scores
            )
        else:
            vis_img = img
        
        vis_images.append(vis_img)
    
    if vis_images:
        grid = torchvision.utils.make_grid(vis_images, nrow=2)
        logger.experiment.add_image(f"{prefix}/detections", grid, step)
