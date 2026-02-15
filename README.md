# VisDrone2019 PyTorch Lightning Training Framework

A production-quality PyTorch Lightning framework for training object detection models on the VisDrone2019 benchmark.

## Features

- **Object Detection (Task 1)**: Fully implemented end-to-end
  - **Multiple Model Support**:
    - Faster R-CNN (ResNet50-FPN) - High accuracy
    - RetinaNet (ResNet50-FPN) - Balanced speed/accuracy
    - **YOLOv11** (nano/small/medium/large/x) - Fast inference, low memory
  - COCO-style evaluation metrics (mAP@0.5, mAP@[0.5:0.95])
  - TensorBoard logging with visualizations
  - Mixed precision training (FP16/BF16)
  - Gradient accumulation
  - Checkpointing

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Setup

1. Download the VisDrone2019-DET dataset
2. Extract it to the `data/` directory at the project root:
   ```
   VisDrone/
   ├── data/
   │   └── VisDrone2019-DET/
   │       ├── train/
   │       │   ├── images/
   │       │   └── annotations/
   │       ├── val/
   │       │   ├── images/
   │       │   └── annotations/
   │       └── test/
   │           └── images/
   ├── configs/
   ├── src/
   └── train.py
   ```
3. The default config already points to `data/VisDrone2019-DET`, so no changes needed!
   (If you use a different location, update `data.root_dir` in `configs/detection.yaml`)

**Note**: The `data/` directory is gitignored, so your dataset won't be committed to version control.

## Usage

### Training

**Faster R-CNN or RetinaNet:**
```bash
python train.py --config configs/detection.yaml
```

**YOLOv11 (faster, lower memory):**
```bash
python train.py --config configs/detection_yolo.yaml
```

Or edit `configs/detection.yaml` and set `model.name: "yolo11"` with `yolo_variant: "nano"`.

### Viewing TensorBoard

```bash
tensorboard --logdir logs/
```

Then open http://localhost:6006 in your browser.

## Configuration

Edit `configs/detection.yaml` to customize:
- Dataset paths
- Model architecture (Faster R-CNN, RetinaNet, or YOLOv11)
- Training hyperparameters
- Data augmentation settings
- Optimizer and scheduler settings
- Logging and checkpointing

**Model Selection:**
- `model.name: "faster_rcnn"` - Best accuracy, slower, more memory
- `model.name: "retinanet"` - Balanced speed/accuracy
- `model.name: "yolo11"` - Fastest, lowest memory, good accuracy
  - Set `yolo_variant: "nano"` for smallest/fastest
  - Use `"small"`, `"medium"`, `"large"`, or `"x"` for better accuracy

## Project Structure

```
.
├── configs/
│   └── detection.yaml          # Configuration file
├── src/
│   ├── data/
│   │   ├── visdrone_detection_dataset.py    # Detection dataset
│   │   ├── visdrone_datamodule.py           # Detection datamodule
│   │   └── transforms.py                    # Data transforms
│   ├── models/
│   │   ├── detection_model_factory.py     # Model factory
│   │   └── detection_module.py             # Lightning module
│   ├── metrics/
│   │   └── detection_metrics.py             # Detection metrics
│   └── utils/
│       ├── box_ops.py                       # Bounding box utilities
│       ├── vis_logger.py                    # TensorBoard visualization
│       └── seed.py                           # Reproducibility utilities
├── train.py                                 # Main training script
├── requirements.txt                         # Dependencies
└── README.md                                # This file
```

## Outputs

- **Checkpoints**: Saved to `checkpoints/` directory
  - Best model by `val/mAP_50_95`
  - Last checkpoint
  - Top-k checkpoints

- **TensorBoard Logs**: Saved to `logs/visdrone_detection/`
  - Training/validation losses
  - mAP metrics (mAP@0.5, mAP@[0.5:0.95])
  - Precision and recall
  - Per-class AP
  - Visualization images with predicted boxes

- **Test Predictions**: Saved to `outputs/visdrone_task1/` (after test run)

## Notes

- The code uses PyTorch Lightning for training infrastructure
- Models are from torchvision (Faster R-CNN, RetinaNet)
- Metrics use torchmetrics for mAP computation
- All hyperparameters are configurable via YAML
- Supports GPU training with automatic mixed precision
- Deterministic training is supported (configurable)

## License

This project is provided as-is for research and educational purposes.
