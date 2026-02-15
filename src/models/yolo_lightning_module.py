"""PyTorch Lightning module for YOLO models."""

import torch
import pytorch_lightning as pl
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from typing import Dict, List, Optional
from pathlib import Path
import os

try:
    from ultralytics import YOLO
    from ultralytics.utils.metrics import ConfusionMatrix
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

from ..metrics.detection_metrics import DetectionMetrics
from ..utils.vis_logger import log_detection_images


class YOLODetectionModule(pl.LightningModule):
    """
    Lightning module for YOLO object detection.
    
    This module integrates YOLO models with PyTorch Lightning while using
    ultralytics' training API for actual training (since YOLO has its own
    optimized training loop).
    """
    
    def __init__(self,
                 variant: str = "nano",
                 num_classes: int = 11,
                 pretrained: bool = True,
                 img_size: int = 640,
                 optimizer_name: str = "adamw",
                 lr: float = 0.001,  # YOLO typically uses higher LR
                 weight_decay: float = 0.0005,
                 momentum: float = 0.937,
                 scheduler_name: str = "cosine",
                 step_size: int = 10,
                 gamma: float = 0.1,
                 T_max: int = 50,
                 num_vis_images: int = 4):
        """
        Initialize YOLO detection module.
        
        Args:
            variant: YOLO variant ("nano", "small", "medium", "large", "x")
            num_classes: Number of classes
            pretrained: Whether to use pretrained weights
            img_size: Input image size (YOLO uses square images)
            optimizer_name: Optimizer name (YOLO uses SGD by default)
            lr: Learning rate
            weight_decay: Weight decay
            momentum: Momentum (for SGD)
            scheduler_name: Scheduler name
            step_size: Step size for step scheduler
            gamma: Gamma for step scheduler
            T_max: T_max for cosine scheduler
            num_vis_images: Number of images to visualize
        """
        super().__init__()
        self.save_hyperparameters()
        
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
        
        self.num_classes = num_classes
        self.img_size = img_size
        self.variant = variant
        
        # Metrics
        self.metrics = DetectionMetrics(num_classes=num_classes)
        
        # Training state
        self.num_vis_images = num_vis_images
        self.current_epoch_vis_images = []
        self.current_epoch_vis_preds = []
        self.current_epoch_vis_targets = []
        
        # YOLO training uses its own format, so we'll handle it differently
        self.use_yolo_trainer = True
    
    def training_step(self, batch: tuple, batch_idx: int) -> Dict[str, torch.Tensor]:
        """
        Training step.
        
        Note: YOLO models are typically trained using ultralytics' trainer.
        This is a compatibility layer that logs metrics.
        """
        # YOLO training is handled by ultralytics' trainer
        # We'll use a custom training approach or delegate to YOLO trainer
        # For now, return a placeholder
        return {'loss': torch.tensor(0.0, device=self.device, requires_grad=True)}
    
    def validation_step(self, batch: tuple, batch_idx: int):
        """Validation step - run inference and accumulate metrics."""
        images, targets = batch
        
        # Convert images to format YOLO expects
        predictions = []
        for i, img_tensor in enumerate(images):
            # Move to CPU and denormalize
            img_cpu = img_tensor.cpu()
            
            # Denormalize if normalized (ImageNet stats)
            # Check if normalized (mean ~0, std ~1)
            if img_cpu.min() < -1.0 or img_cpu.max() > 2.0:
                # Already in [0, 1] or [0, 255] range
                if img_cpu.max() <= 1.0:
                    img_np = (img_cpu.permute(1, 2, 0).numpy() * 255).astype('uint8')
                else:
                    img_np = img_cpu.permute(1, 2, 0).numpy().astype('uint8')
            else:
                # Denormalize ImageNet stats
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                img_denorm = img_cpu * std + mean
                img_denorm = torch.clamp(img_denorm, 0, 1)
                img_np = (img_denorm.permute(1, 2, 0).numpy() * 255).astype('uint8')
            
            # Run YOLO inference
            results = self.yolo_model(img_np, imgsz=self.img_size, verbose=False)
            
            # Convert to torchvision format
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu()
                scores = results[0].boxes.conf.cpu()
                labels = results[0].boxes.cls.cpu().long()
                
                # Filter classes if needed
                if self.num_classes < 80:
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
        
        # Format targets for metrics
        target_list = []
        for target in targets:
            target_list.append({
                'boxes': target['boxes'].cpu(),
                'labels': target['labels'].cpu()
            })
        
        # Update metrics
        self.metrics.update(predictions, target_list)
        
        # Store for visualization
        if batch_idx == 0 and len(self.current_epoch_vis_images) < self.num_vis_images:
            num_to_store = min(self.num_vis_images - len(self.current_epoch_vis_images), len(images))
            for i in range(num_to_store):
                self.current_epoch_vis_images.append(images[i].cpu())
                self.current_epoch_vis_preds.append(predictions[i])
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
        """Test step."""
        images, targets = batch
        
        predictions = []
        for img_tensor in images:
            img_cpu = img_tensor.cpu()
            
            # Denormalize if needed
            if img_cpu.min() < -1.0 or img_cpu.max() > 2.0:
                if img_cpu.max() <= 1.0:
                    img_np = (img_cpu.permute(1, 2, 0).numpy() * 255).astype('uint8')
                else:
                    img_np = img_cpu.permute(1, 2, 0).numpy().astype('uint8')
            else:
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                img_denorm = img_cpu * std + mean
                img_denorm = torch.clamp(img_denorm, 0, 1)
                img_np = (img_denorm.permute(1, 2, 0).numpy() * 255).astype('uint8')
            
            results = self.yolo_model(img_np, imgsz=self.img_size, verbose=False)
            
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu()
                scores = results[0].boxes.conf.cpu()
                labels = results[0].boxes.cls.cpu().long()
                
                if self.num_classes < 80:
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
        
        return {
            'predictions': predictions,
            'targets': targets,
            'image_ids': [t['image_id'] for t in targets]
        }
    
    def configure_optimizers(self):
        """Configure optimizer and scheduler."""
        # YOLO models use their own optimizer setup
        # This is a placeholder - actual training uses ultralytics trainer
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
        
        if self.hparams.scheduler_name == "cosine":
            scheduler = CosineAnnealingLR(optimizer, T_max=self.hparams.T_max)
            return {
                'optimizer': optimizer,
                'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}
            }
        elif self.hparams.scheduler_name == "step":
            scheduler = StepLR(optimizer, step_size=self.hparams.step_size, gamma=self.hparams.gamma)
            return {
                'optimizer': optimizer,
                'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}
            }
        else:
            return optimizer
    
    def train_yolo(self, data_yaml: str, epochs: int = 50, **kwargs):
        """
        Train YOLO model using ultralytics trainer.
        
        This method uses YOLO's native training which is optimized for YOLO models.
        
        Args:
            data_yaml: Path to YOLO-format dataset YAML file
            epochs: Number of epochs
            **kwargs: Additional arguments for YOLO training
        """
        results = self.yolo_model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=self.img_size,
            **kwargs
        )
        return results
