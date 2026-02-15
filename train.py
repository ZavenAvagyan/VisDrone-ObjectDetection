"""
VisDrone2019 Detection Training Script

This script trains an object detection model on the VisDrone2019 dataset.

Setup:
1. Download VisDrone2019-DET dataset and extract it
2. Update the 'data.root_dir' path in configs/detection.yaml to point to your dataset
3. Install dependencies: pip install pytorch-lightning torch torchvision torchmetrics

Usage:
    python train.py --config configs/detection.yaml

View TensorBoard:
    tensorboard --logdir logs/

The script will:
- Train a detection model (Faster R-CNN or RetinaNet)
- Log metrics to TensorBoard (mAP, precision, recall)
- Save checkpoints to checkpoints/
- Support GPU training, mixed precision, gradient accumulation
"""

import argparse
import yaml
from pathlib import Path
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.strategies import DDPStrategy

from src.data.visdrone_datamodule import VisDroneDetectionDataModule
from src.models.detection_module import DetectionModule
from src.utils.seed import set_seed

# Import YOLO module if available
try:
    from src.models.yolo_lightning_module import YOLODetectionModule
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='Train VisDrone detection model')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config YAML file')
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Set seed for reproducibility
    set_seed(config.get('seed', 42), config.get('deterministic', True))
    
    # Create data module
    data_config = config['data']
    training_config = config['training']
    aug_config = config['augmentation']
    
    datamodule = VisDroneDetectionDataModule(
        root_dir=data_config['root_dir'],
        batch_size=training_config['batch_size'],
        num_workers=training_config['num_workers'],
        min_size=aug_config['resize_min'],
        max_size=aug_config['resize_max'],
        horizontal_flip_prob=aug_config['horizontal_flip_prob'],
        color_jitter_prob=aug_config['color_jitter_prob'],
        color_jitter_brightness=aug_config['color_jitter_brightness'],
        color_jitter_contrast=aug_config['color_jitter_contrast'],
        color_jitter_saturation=aug_config['color_jitter_saturation'],
        color_jitter_hue=aug_config['color_jitter_hue'],
        train_split=data_config['train_split'],
        val_split=data_config['val_split'],
        test_split=data_config['test_split']
    )
    
    # Create model
    model_config = config['model']
    optimizer_config = config['optimizer']
    scheduler_config = config['scheduler']
    logging_config = config['logging']
    
    # Check if using YOLO model
    model_name = model_config['name'].lower()
    is_yolo = model_name.startswith('yolo') or model_name == 'yolo11'
    
    if is_yolo:
        if not YOLO_AVAILABLE:
            raise ImportError("YOLO models require ultralytics. Install with: pip install ultralytics")
        
        yolo_variant = model_config.get('yolo_variant', 'nano')
        img_size = model_config.get('img_size', model_config.get('min_size', 640))
        
        model = YOLODetectionModule(
            variant=yolo_variant,
            num_classes=model_config['num_classes'],
            pretrained=model_config['pretrained'],
            img_size=img_size,
            optimizer_name=optimizer_config['name'],
            lr=optimizer_config['lr'],
            weight_decay=optimizer_config['weight_decay'],
            momentum=optimizer_config.get('momentum', 0.937),
            scheduler_name=scheduler_config['name'],
            step_size=scheduler_config.get('step_size', 10),
            gamma=scheduler_config.get('gamma', 0.1),
            T_max=scheduler_config.get('T_max', training_config['max_epochs']),
            num_vis_images=logging_config['num_vis_images']
        )
    else:
        model = DetectionModule(
            model_name=model_config['name'],
            backbone=model_config['backbone'],
            num_classes=model_config['num_classes'],
            pretrained=model_config['pretrained'],
            min_size=model_config['min_size'],
            max_size=model_config['max_size'],
            optimizer_name=optimizer_config['name'],
            lr=optimizer_config['lr'],
            weight_decay=optimizer_config['weight_decay'],
            momentum=optimizer_config.get('momentum', 0.9),
            scheduler_name=scheduler_config['name'],
            step_size=scheduler_config.get('step_size', 10),
            gamma=scheduler_config.get('gamma', 0.1),
            T_max=scheduler_config.get('T_max', training_config['max_epochs']),
            num_vis_images=logging_config['num_vis_images']
        )
    
    # Setup data (for sanity check)
    datamodule.setup('fit')
    
    # Sanity check: run a forward pass
    if config.get('sanity_check', {}).get('run_before_training', False):
        print("Running sanity check...")
        train_loader = datamodule.train_dataloader()
        num_batches = config.get('sanity_check', {}).get('num_batches', 2)
        
        for i, batch in enumerate(train_loader):
            if i >= num_batches:
                break
            images, targets = batch
            print(f"Sanity check batch {i+1}: images shape {images.shape}")
            # Test forward pass
            with torch.no_grad():
                if is_yolo:
                    # YOLO models handle inference differently
                    _ = model.validation_step((images[:1], [targets[0]]), 0)
                else:
                    _ = model.model(images[:1], [targets[0]])
            print(f"Sanity check batch {i+1} passed!")
        print("Sanity check completed!")
    
    # Setup logger
    logger = TensorBoardLogger(
        save_dir=logging_config['log_dir'],
        name='visdrone_detection'
    )
    
    # Setup callbacks
    checkpoint_config = config['checkpoint']
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_config['save_dir'],
        monitor=checkpoint_config['monitor'],
        mode=checkpoint_config['mode'],
        save_top_k=checkpoint_config['save_top_k'],
        save_last=checkpoint_config['save_last'],
        filename='epoch_{epoch:02d}-mAP_{val/mAP_50_95:.4f}'
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    
    # Setup trainer
    precision = training_config.get('mixed_precision', 'none')
    if precision == 'none':
        precision = 32
    elif precision == 'fp16':
        precision = 16
    elif precision == 'bf16':
        precision = 'bf16'
    
    trainer = pl.Trainer(
        max_epochs=training_config['max_epochs'],
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=-1 if torch.cuda.is_available() else 1,
        precision=precision,
        accumulate_grad_batches=training_config['gradient_accumulation_steps'],
        logger=logger,
        callbacks=[checkpoint_callback, lr_monitor],
        log_every_n_steps=logging_config['log_every_n_steps'],
        val_check_interval=logging_config['val_check_interval'],
        deterministic=config.get('deterministic', True),
        enable_progress_bar=True
    )
    
    # Train
    print("Starting training...")
    trainer.fit(model, datamodule)
    
    print(f"Training completed! Best model saved at: {checkpoint_callback.best_model_path}")
    print(f"TensorBoard logs saved at: {logger.log_dir}")


if __name__ == '__main__':
    import torch
    main()
