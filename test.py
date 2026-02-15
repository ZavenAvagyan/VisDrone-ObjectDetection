"""
Test script for VisDrone detection model.

This script runs inference on the test set and saves predictions in VisDrone format.

Usage:
    python test.py --config configs/detection.yaml --checkpoint checkpoints/best_model.ckpt
"""

import argparse
import yaml
from pathlib import Path
import torch
import pytorch_lightning as pl

from src.data.visdrone_datamodule import VisDroneDetectionDataModule
from src.models.detection_module import DetectionModule
from src.utils.seed import set_seed
from src.utils.box_ops import xyxy_to_xywh


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_predictions_visdrone_format(predictions: list, image_ids: list, output_dir: Path):
    """
    Save predictions in VisDrone annotation format.
    
    Format: <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for pred, image_id in zip(predictions, image_ids):
        output_file = output_dir / f"{image_id:07d}.txt"
        
        boxes = pred['boxes'].cpu()
        labels = pred['labels'].cpu()
        scores = pred['scores'].cpu()
        
        # Convert from (x1, y1, x2, y2) to (x, y, w, h)
        boxes_xywh = xyxy_to_xywh(boxes)
        
        with open(output_file, 'w') as f:
            for i in range(len(boxes)):
                x, y, w, h = boxes_xywh[i].tolist()
                score = scores[i].item()
                category = labels[i].item()
                
                # VisDrone format: bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion
                # truncation and occlusion are set to 0 (not available from predictions)
                f.write(f"{x:.2f},{y:.2f},{w:.2f},{h:.2f},{score:.2f},{category},0,0\n")


def main():
    parser = argparse.ArgumentParser(description='Test VisDrone detection model')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config YAML file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Set seed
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
        horizontal_flip_prob=0.0,  # No augmentation for test
        color_jitter_prob=0.0,
        train_split=data_config['train_split'],
        val_split=data_config['val_split'],
        test_split=data_config['test_split']
    )
    
    # Load model from checkpoint
    model = DetectionModule.load_from_checkpoint(args.checkpoint)
    model.eval()
    
    # Setup test data
    datamodule.setup('test')
    test_loader = datamodule.test_dataloader()
    
    # Run inference
    all_predictions = []
    all_image_ids = []
    
    print("Running inference on test set...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            images, targets = batch
            
            # Get predictions
            predictions = model.model(images)
            
            # Store predictions and image IDs
            for i, pred in enumerate(predictions):
                all_predictions.append({
                    'boxes': pred['boxes'].cpu(),
                    'labels': pred['labels'].cpu(),
                    'scores': pred['scores'].cpu()
                })
                all_image_ids.append(targets[i]['image_id'])
            
            if (batch_idx + 1) % 10 == 0:
                print(f"Processed {batch_idx + 1} batches...")
    
    # Save predictions
    output_dir = Path(config['test']['output_dir'])
    print(f"Saving predictions to {output_dir}...")
    save_predictions_visdrone_format(all_predictions, all_image_ids, output_dir)
    print(f"Saved {len(all_predictions)} predictions!")


if __name__ == '__main__':
    main()
