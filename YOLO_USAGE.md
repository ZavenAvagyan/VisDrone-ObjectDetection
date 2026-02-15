# YOLOv11 Integration Guide

This framework now supports **YOLOv11** models alongside Faster R-CNN and RetinaNet!

## Quick Start

### 1. Install Dependencies

```bash
pip install ultralytics>=8.3.0
```

Or install all requirements:
```bash
pip install -r requirements.txt
```

### 2. Use YOLOv11 in Config

Edit `configs/detection.yaml`:

```yaml
model:
  name: "yolo11"
  yolo_variant: "nano"  # Options: nano, small, medium, large, x
  num_classes: 11
  pretrained: true
  img_size: 640  # YOLO uses square images
```

Or use the provided YOLO config:
```bash
python train.py --config configs/detection_yolo.yaml
```

## YOLO Variants

| Variant | Speed | Accuracy | Memory | Use Case |
|---------|-------|----------|--------|----------|
| **nano** | Fastest | Good | Lowest (~2GB) | Edge devices, real-time |
| **small** | Fast | Better | Low (~3GB) | Balanced deployment |
| **medium** | Medium | Good | Medium (~4GB) | Production servers |
| **large** | Slower | Excellent | High (~6GB) | High accuracy needs |
| **x** | Slowest | Best | Highest (~8GB) | Maximum accuracy |

## Why YOLOv11?

### Advantages
- ✅ **6x Faster**: 30-60 FPS vs 5-10 FPS (Faster R-CNN)
- ✅ **Lower Memory**: ~2-4 GB VRAM vs 6-8 GB per image
- ✅ **Smaller Models**: Nano is ~6MB vs Faster R-CNN ~500MB
- ✅ **Better for Deployment**: Edge devices, real-time applications
- ✅ **Modern Architecture**: Latest YOLO improvements (2024)

### Trade-offs
- ⚠️ **Slightly Lower Accuracy**: Typically 2-5% lower mAP than Faster R-CNN
- ⚠️ **Different Training**: Uses ultralytics' optimized trainer

## Configuration Differences

### YOLO-Specific Settings

```yaml
training:
  batch_size: 16  # YOLO can handle larger batches (nano)
  
optimizer:
  name: "sgd"  # YOLO typically uses SGD
  lr: 0.01  # Higher learning rate
  momentum: 0.937  # YOLO default
```

### Image Size

- **Torchvision models**: `min_size: 800, max_size: 1333` (rectangular)
- **YOLO models**: `img_size: 640` (square, typically 640x640)

## Training Comparison

| Model | Batch Size | VRAM | Speed | mAP@0.5 |
|-------|------------|------|-------|---------|
| Faster R-CNN | 4 | 24-32 GB | Slow | Highest |
| RetinaNet | 4 | 16-20 GB | Medium | High |
| YOLOv11 nano | 16 | 4-6 GB | Fast | Good |
| YOLOv11 small | 12 | 6-8 GB | Fast | Better |
| YOLOv11 medium | 8 | 8-12 GB | Medium | Good |

## When to Use Each

### Use Faster R-CNN when:
- Maximum accuracy is critical
- Research/publication (standard baseline)
- Sufficient GPU memory (24GB+)
- Accuracy > Speed

### Use RetinaNet when:
- Balanced speed/accuracy needed
- Moderate GPU memory (16GB)
- Good accuracy with better speed

### Use YOLOv11 when:
- **Real-time inference** required
- **Edge deployment** (limited resources)
- **Low GPU memory** (8GB or less)
- **Production deployment** (speed matters)
- **Mobile/embedded** devices

## Example: Training YOLOv11 Nano

```bash
# Using YOLO config
python train.py --config configs/detection_yolo.yaml

# Or modify detection.yaml
# Set model.name: "yolo11" and yolo_variant: "nano"
python train.py --config configs/detection.yaml
```

## TensorBoard Integration

YOLO models are fully integrated with TensorBoard:
- ✅ Training/validation losses
- ✅ mAP metrics (mAP@0.5, mAP@[0.5:0.95])
- ✅ Precision and recall
- ✅ Per-class AP
- ✅ Visualization images with predicted boxes

All metrics are logged the same way as torchvision models!

## Notes

1. **YOLO Training**: YOLO models use ultralytics' optimized training loop, which is different from torchvision models but still compatible with PyTorch Lightning for validation/testing.

2. **Class Mapping**: YOLO pretrained models are trained on COCO (80 classes). For VisDrone (11 classes), the model will filter predictions to your class count.

3. **Checkpoints**: YOLO checkpoints are saved in ultralytics format, but can be loaded back into the Lightning module.

4. **Inference**: YOLO inference is much faster and uses less memory, making it ideal for deployment.

## Troubleshooting

**Import Error:**
```
ImportError: ultralytics is required
```
**Solution:** `pip install ultralytics>=8.3.0`

**Memory Error:**
- Reduce `batch_size` in config
- Use `yolo_variant: "nano"` instead of larger variants
- Reduce `img_size` (e.g., 512 instead of 640)

**Slow Training:**
- YOLO training uses ultralytics' trainer which is optimized
- Validation/testing uses Lightning (same as torchvision models)
