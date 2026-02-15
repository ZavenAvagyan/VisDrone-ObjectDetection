"""Utility functions for bounding box operations."""

import torch


def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """
    Convert boxes from (x, y, w, h) to (x1, y1, x2, y2) format.
    
    Args:
        boxes: Tensor of shape (N, 4) in (x, y, w, h) format
        
    Returns:
        Tensor of shape (N, 4) in (x1, y1, x2, y2) format
    """
    x, y, w, h = boxes.unbind(-1)
    return torch.stack([x, y, x + w, y + h], dim=-1)


def xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    """
    Convert boxes from (x1, y1, x2, y2) to (x, y, w, h) format.
    
    Args:
        boxes: Tensor of shape (N, 4) in (x1, y1, x2, y2) format
        
    Returns:
        Tensor of shape (N, 4) in (x, y, w, h) format
    """
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([x1, y1, x2 - x1, y2 - y1], dim=-1)


def clip_boxes(boxes: torch.Tensor, img_size: tuple) -> torch.Tensor:
    """
    Clip boxes to image boundaries.
    
    Args:
        boxes: Tensor of shape (N, 4) in (x1, y1, x2, y2) format
        img_size: (height, width) of the image
        
    Returns:
        Clipped boxes in (x1, y1, x2, y2) format
    """
    h, w = img_size
    boxes = boxes.clone()
    boxes[:, 0] = torch.clamp(boxes[:, 0], min=0, max=w)
    boxes[:, 1] = torch.clamp(boxes[:, 1], min=0, max=h)
    boxes[:, 2] = torch.clamp(boxes[:, 2], min=0, max=w)
    boxes[:, 3] = torch.clamp(boxes[:, 3], min=0, max=h)
    return boxes


def compute_area(boxes: torch.Tensor) -> torch.Tensor:
    """
    Compute area of boxes.
    
    Args:
        boxes: Tensor of shape (N, 4) in (x1, y1, x2, y2) format
        
    Returns:
        Tensor of shape (N,) with box areas
    """
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def filter_empty_boxes(boxes: torch.Tensor, labels: torch.Tensor, 
                       min_area: float = 1.0) -> tuple:
    """
    Filter out boxes with area less than min_area.
    
    Args:
        boxes: Tensor of shape (N, 4) in (x1, y1, x2, y2) format
        labels: Tensor of shape (N,) with class labels
        min_area: Minimum box area threshold
        
    Returns:
        Filtered (boxes, labels) tuple
    """
    areas = compute_area(boxes)
    valid_mask = areas >= min_area
    return boxes[valid_mask], labels[valid_mask]
