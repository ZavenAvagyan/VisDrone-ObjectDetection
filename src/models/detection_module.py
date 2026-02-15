"""PyTorch Lightning module for object detection."""

import torch
import pytorch_lightning as pl
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from typing import Dict, List, Optional, Any
import os

from ..models.detection_model_factory import create_detection_model
from ..metrics.detection_metrics import DetectionMetrics
from ..utils.vis_logger import log_detection_images

# Import YOLO module if available
try:
    from .yolo_lightning_module import YOLODetectionModule
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class DetectionModule(pl.LightningModule):
    """Lightning module for object detection task."""
    
    def __init__(self,
                 model_name: str = "faster_rcnn",
                 backbone: str = "resnet50_fpn",
                 num_classes: int = 10,
                 pretrained: bool = True,
                 min_size: int = 800,
                 max_size: int = 1333,
                 optimizer_name: str = "adamw",
                 lr: float = 0.0001,
                 weight_decay: float = 0.0001,
                 momentum: float = 0.9,
                 scheduler_name: str = "cosine",
                 step_size: int = 10,
                 gamma: float = 0.1,
                 T_max: int = 50,
                 num_vis_images: int = 4):
        """
        Initialize detection module.
        
        Args:
            model_name: Model name ("faster_rcnn" or "retinanet")
            backbone: Backbone name
            num_classes: Number of classes (excluding background)
            pretrained: Whether to use pretrained weights
            min_size: Minimum image size
            max_size: Maximum image size
            optimizer_name: Optimizer name ("adamw" or "sgd")
            lr: Learning rate
            weight_decay: Weight decay
            momentum: Momentum (for SGD)
            scheduler_name: Scheduler name ("cosine", "step", or "none")
            step_size: Step size for step scheduler
            gamma: Gamma for step scheduler
            T_max: T_max for cosine scheduler
            num_vis_images: Number of images to visualize in TensorBoard
        """
        super().__init__()
        self.save_hyperparameters()
        
        # Create model
        self.model = create_detection_model(
            model_name=model_name,
            backbone=backbone,
            num_classes=num_classes,
            pretrained=pretrained,
            min_size=min_size,
            max_size=max_size
        )
        
        # Metrics
        self.metrics = DetectionMetrics(num_classes=num_classes)
        
        # Training state
        self.num_vis_images = num_vis_images
        self.current_epoch_vis_images = []
        self.current_epoch_vis_preds = []
        self.current_epoch_vis_targets = []
    
    def forward(self, images: List[torch.Tensor], targets: Optional[List[Dict]] = None):
        """
        Forward pass.
        
        Args:
            images: List of image tensors
            targets: Optional list of target dicts
            
        Returns:
            Model output (losses during training, predictions during inference)
        """
        if self.training and targets is not None:
            return self.model(images, targets)
        else:
            return self.model(images)
    
    def training_step(self, batch: tuple, batch_idx: int) -> Dict[str, torch.Tensor]:
        """
        Training step.
        
        Args:
            batch: (images, targets) tuple
            batch_idx: Batch index
            
        Returns:
            Dict with loss
        """
        images, targets = batch
        
        # Convert targets to list format expected by torchvision models
        target_list = []
        for target in targets:
            target_list.append({
                'boxes': target['boxes'],
                'labels': target['labels']
            })
        
        # Forward pass (returns loss dict during training)
        loss_dict = self.model(images, target_list)
        
        # Compute total loss
        losses = sum(loss for loss in loss_dict.values())
        
        # Log losses
        self.log('train/loss_total', losses, on_step=True, on_epoch=True, prog_bar=True)
        for key, value in loss_dict.items():
            self.log(f'train/{key}', value, on_step=True, on_epoch=True)
        
        return {'loss': losses}
    
    def validation_step(self, batch: tuple, batch_idx: int):
        """
        Validation step.
        
        Args:
            batch: (images, targets) tuple
            batch_idx: Batch index
        """
        images, targets = batch
        
        # Convert targets to list format
        target_list = []
        for target in targets:
            target_list.append({
                'boxes': target['boxes'],
                'labels': target['labels']
            })
        
        # Inference
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(images)
        
        # Format predictions for metrics
        pred_list = []
        for pred in predictions:
            pred_list.append({
                'boxes': pred['boxes'],
                'labels': pred['labels'],
                'scores': pred['scores']
            })
        
        # Update metrics
        self.metrics.update(pred_list, target_list)
        
        # Store images for visualization (first batch only, limited number)
        if batch_idx == 0 and len(self.current_epoch_vis_images) < self.num_vis_images:
            num_to_store = min(self.num_vis_images - len(self.current_epoch_vis_images), len(images))
            for i in range(num_to_store):
                self.current_epoch_vis_images.append(images[i].cpu())
                self.current_epoch_vis_preds.append({
                    'boxes': predictions[i]['boxes'].cpu(),
                    'labels': predictions[i]['labels'].cpu(),
                    'scores': predictions[i]['scores'].cpu()
                })
                self.current_epoch_vis_targets.append({
                    'boxes': targets[i]['boxes'].cpu(),
                    'labels': targets[i]['labels'].cpu()
                })
    
    def on_validation_epoch_end(self):
        """Called at the end of validation epoch."""
        # Compute metrics
        metrics = self.metrics.compute()
        
        # Log metrics
        self.log('val/mAP_50', metrics['map_50'], on_epoch=True, prog_bar=True)
        self.log('val/mAP_50_95', metrics['map'], on_epoch=True, prog_bar=True)
        self.log('val/mAP', metrics['map'], on_epoch=True)
        self.log('val/mAP_75', metrics['map_75'], on_epoch=True)
        self.log('val/precision', metrics['precision'], on_epoch=True)
        self.log('val/recall', metrics['recall'], on_epoch=True)
        
        # Log per-class metrics if available
        if 'map_per_class' in metrics:
            for class_name, class_map in metrics['map_per_class'].items():
                self.log(f'val/mAP_{class_name}', class_map, on_epoch=True)
        
        # Log visualizations
        if len(self.current_epoch_vis_images) > 0 and self.logger is not None:
            log_detection_images(
                self.logger,
                torch.stack(self.current_epoch_vis_images),
                [p['boxes'] for p in self.current_epoch_vis_preds],
                [p['labels'] for p in self.current_epoch_vis_preds],
                [p['scores'] for p in self.current_epoch_vis_preds],
                [t['boxes'] for t in self.current_epoch_vis_targets],
                [t['labels'] for t in self.current_epoch_vis_targets],
                self.current_epoch,
                prefix="val"
            )
        
        # Reset for next epoch
        self.metrics.reset()
        self.current_epoch_vis_images = []
        self.current_epoch_vis_preds = []
        self.current_epoch_vis_targets = []
    
    def test_step(self, batch: tuple, batch_idx: int):
        """
        Test step.
        
        Args:
            batch: (images, targets) tuple
            batch_idx: Batch index
        """
        images, targets = batch
        
        # Inference
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(images)
        
        # Store predictions for saving
        # This will be handled in on_test_epoch_end
        return {
            'predictions': predictions,
            'targets': targets,
            'image_ids': [t['image_id'] for t in targets]
        }
    
    def on_test_epoch_end(self):
        """Called at the end of test epoch."""
        # Test metrics and saving will be handled by the test script
        pass
    
    def configure_optimizers(self):
        """Configure optimizer and scheduler."""
        # Select optimizer
        if self.hparams.optimizer_name == "adamw":
            optimizer = AdamW(
                self.parameters(),
                lr=self.hparams.lr,
                weight_decay=self.hparams.weight_decay
            )
        elif self.hparams.optimizer_name == "sgd":
            optimizer = SGD(
                self.parameters(),
                lr=self.hparams.lr,
                weight_decay=self.hparams.weight_decay,
                momentum=self.hparams.momentum
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.hparams.optimizer_name}")
        
        # Select scheduler
        if self.hparams.scheduler_name == "cosine":
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=self.hparams.T_max
            )
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'epoch'
                }
            }
        elif self.hparams.scheduler_name == "step":
            scheduler = StepLR(
                optimizer,
                step_size=self.hparams.step_size,
                gamma=self.hparams.gamma
            )
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'epoch'
                }
            }
        else:
            return optimizer
