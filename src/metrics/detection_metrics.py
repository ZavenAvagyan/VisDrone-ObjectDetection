"""Detection metrics computation."""

import torch
from torchmetrics.detection import MeanAveragePrecision
from typing import List, Dict, Optional


class DetectionMetrics:
    """Wrapper for detection metrics computation."""
    
    def __init__(self, num_classes: int = 11, class_names: Optional[List[str]] = None):
        """
        Initialize detection metrics.
        
        Args:
            num_classes: Number of classes (excluding background)
            class_names: Optional list of class names
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(1, num_classes + 1)]
        
        # Initialize torchmetrics MAP
        # Note: torchmetrics MAP infers num_classes from data, doesn't need it as parameter
        # class_metrics=True computes per-class metrics
        self.map_metric = MeanAveragePrecision(
            class_metrics=True,  # Compute per-class metrics
            iou_type="bbox"
        )
    
    def update(self, preds: List[Dict], targets: List[Dict]):
        """
        Update metrics with predictions and targets.
        
        Args:
            preds: List of prediction dicts, each with:
                - 'boxes': Tensor (N, 4) in (x1, y1, x2, y2) format
                - 'labels': Tensor (N,) with class indices (1-indexed)
                - 'scores': Tensor (N,) with confidence scores
            targets: List of target dicts, each with:
                - 'boxes': Tensor (M, 4) in (x1, y1, x2, y2) format
                - 'labels': Tensor (M,) with class indices (1-indexed)
        """
        # Convert to torchmetrics format
        # torchmetrics expects:
        # - boxes in (x1, y1, x2, y2) format (already correct)
        # - labels starting from 1 (0 is background)
        # - scores for predictions
        
        formatted_preds = []
        formatted_targets = []
        
        for pred, target in zip(preds, targets):
            # Format prediction
            pred_dict = {
                'boxes': pred['boxes'],
                'scores': pred['scores'],
                'labels': pred['labels']
            }
            formatted_preds.append(pred_dict)
            
            # Format target
            target_dict = {
                'boxes': target['boxes'],
                'labels': target['labels']
            }
            formatted_targets.append(target_dict)
        
        self.map_metric.update(formatted_preds, formatted_targets)
    
    def compute(self) -> Dict[str, float]:
        """
        Compute metrics.
        
        Returns:
            Dict with metrics:
                - 'map': mAP@[0.5:0.95]
                - 'map_50': mAP@0.5
                - 'map_75': mAP@0.75
                - 'precision': Precision
                - 'recall': Recall
                - 'map_per_class': Dict with per-class mAP
        """
        results = self.map_metric.compute()
        
        # Handle different torchmetrics API versions
        def safe_get(key, default=0.0):
            if key in results:
                val = results[key]
                if isinstance(val, torch.Tensor):
                    return float(val.item())
                return float(val)
            return default
        
        metrics = {
            'map': safe_get('map'),
            'map_50': safe_get('map_50'),
            'map_75': safe_get('map_75'),
        }
        
        # Try to get precision and recall
        if 'map_per_class' in results:
            per_class = results['map_per_class']
            if isinstance(per_class, dict):
                if 'precision' in per_class:
                    prec = per_class['precision']
                    if isinstance(prec, torch.Tensor):
                        metrics['precision'] = float(prec.mean().item() if prec.numel() > 0 else 0.0)
                    else:
                        metrics['precision'] = float(prec)
                
                if 'recall' in per_class:
                    rec = per_class['recall']
                    if isinstance(rec, torch.Tensor):
                        metrics['recall'] = float(rec.mean().item() if rec.numel() > 0 else 0.0)
                    else:
                        metrics['recall'] = float(rec)
                
                # Per-class mAP
                if 'map' in per_class:
                    per_class_map = per_class['map']
                    if isinstance(per_class_map, torch.Tensor):
                        metrics['map_per_class'] = {
                            self.class_names[i]: float(per_class_map[i].item())
                            for i in range(min(len(self.class_names), len(per_class_map)))
                            if i < len(per_class_map)
                        }
        
        # Fallback if precision/recall not found
        if 'precision' not in metrics:
            metrics['precision'] = 0.0
        if 'recall' not in metrics:
            metrics['recall'] = 0.0
        
        return metrics
    
    def reset(self):
        """Reset metrics."""
        self.map_metric.reset()
