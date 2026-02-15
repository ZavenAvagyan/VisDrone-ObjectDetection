# Design Decisions & Resource Requirements

This document explains the architectural and configuration choices made in this project.

## 0. Why Not YOLOv11 Nano?

**YOLOv11 Nano is actually a great choice!** Here's why we didn't use it initially and when you should consider it:

### Why We Chose Faster R-CNN Instead

1. **torchvision Integration**: The original requirement was to use torchvision models (Faster R-CNN, RetinaNet) which are:
   - Built into PyTorch ecosystem
   - No external dependencies
   - Standardized API
   - Well-documented in PyTorch Lightning tutorials

2. **Research Baseline**: Faster R-CNN is the established benchmark for VisDrone in academic papers, making results directly comparable

3. **Educational Framework**: Demonstrates building production ML pipelines from scratch

### Why YOLOv11 Nano Could Be Better

**Advantages:**
- ✅ **Much Faster**: 30-60 FPS vs 5-10 FPS (6x faster!)
- ✅ **Lower Memory**: ~2-4 GB VRAM vs 6-8 GB per image
- ✅ **Smaller Model**: Nano variant is ~6MB vs Faster R-CNN ~500MB
- ✅ **Better for Deployment**: Edge devices, real-time applications
- ✅ **Modern Architecture**: Latest YOLO improvements (2024)
- ✅ **VisDrone Support**: Ultralytics has built-in VisDrone dataset support

**Trade-offs:**
- ⚠️ **Slightly Lower Accuracy**: Typically 2-5% lower mAP than Faster R-CNN
- ⚠️ **External Dependency**: Requires `ultralytics` package
- ⚠️ **Different API**: Not torchvision-compatible

### When to Use Each

| Use Case | Recommended Model |
|----------|------------------|
| **Maximum Accuracy** | Faster R-CNN |
| **Research/Publications** | Faster R-CNN (standard baseline) |
| **Real-time Inference** | YOLOv11 Nano |
| **Edge Deployment** | YOLOv11 Nano |
| **Limited GPU Memory** | YOLOv11 Nano |
| **Production Deployment** | YOLOv11 Nano (usually) |
| **Learning/Education** | Faster R-CNN (shows full pipeline) |

### Adding YOLOv11 Support

The framework is modular - we can easily add YOLOv11! Would you like me to:
1. Add YOLOv11 nano/small/medium variants to the model factory?
2. Create a YOLOv11-compatible Lightning module?
3. Update the config to support YOLO models?

This would give you the best of both worlds - choose based on your needs!

## 1. Why Faster R-CNN?

### Faster R-CNN Overview
Faster R-CNN is a **two-stage detector** that works in two steps:
1. **Region Proposal Network (RPN)**: Generates candidate object regions
2. **Detection Head**: Classifies and refines bounding boxes for each proposal

### Why Faster R-CNN for VisDrone?

**Advantages:**
- ✅ **High Accuracy**: Two-stage design allows for better localization and classification
- ✅ **Good for Small Objects**: VisDrone has many small objects (pedestrians, vehicles at distance); RPN helps detect them
- ✅ **Mature & Stable**: Well-tested architecture, widely used in production
- ✅ **Good mAP**: Typically achieves higher mAP than single-stage detectors on complex datasets
- ✅ **Available in torchvision**: Easy to use, pretrained weights available

**Trade-offs:**
- ⚠️ **Slower than RetinaNet**: Two-stage process is slower (~5-10 FPS vs 15-20 FPS)
- ⚠️ **More Memory**: Requires more VRAM due to storing proposals

### Alternative: RetinaNet

RetinaNet is a **single-stage detector** (one-shot):
- ✅ **Faster inference**: ~2-3x faster than Faster R-CNN
- ✅ **Less memory**: More efficient
- ⚠️ **Lower mAP**: Typically 2-5% lower mAP than Faster R-CNN
- ⚠️ **Harder to tune**: More sensitive to hyperparameters

**When to use RetinaNet:**
- Real-time applications
- Limited GPU memory
- Speed is more important than accuracy

**When to use Faster R-CNN (our choice):**
- Maximum accuracy is priority
- Complex scenes with many small objects (like VisDrone)
- Sufficient GPU memory available

---

## 2. Backbone Model: ResNet50-FPN

### What is a Backbone?

The **backbone** is the feature extraction network that converts raw images into rich feature representations. Think of it as the "eyes" of the detector.

```
Input Image (3, H, W)
    ↓
Backbone (ResNet50)
    ↓
Feature Maps (multi-scale)
    ↓
FPN (Feature Pyramid Network)
    ↓
Multi-scale Features
    ↓
Detection Head (RPN + Classifier)
```

### ResNet50-FPN Breakdown

**ResNet50:**
- 50-layer deep residual network
- Pretrained on ImageNet (1.2M images, 1000 classes)
- Provides strong feature representations
- Balances accuracy and speed

**FPN (Feature Pyramid Network):**
- Creates **multi-scale feature maps** at different resolutions
- Why important? Objects in VisDrone vary greatly in size:
  - Large: buses, trucks (close to camera)
  - Small: pedestrians, bicycles (far from camera)
- FPN allows the model to detect objects at all scales

**Why ResNet50 (not ResNet101 or ResNet18)?**
- **ResNet18**: Too shallow, lower accuracy
- **ResNet50**: ✅ Sweet spot - good accuracy, reasonable speed
- **ResNet101**: Better accuracy but 2x slower, 2x more memory

### Alternative Backbones

You could use:
- **MobileNetV3**: Faster, less accurate (for edge devices)
- **EfficientNet**: Better accuracy, similar speed
- **Swin Transformer**: State-of-the-art, but slower

---

## 3. Training Configuration Rationale

### Image Size: 800-1333

```yaml
min_size: 800
max_size: 1333
```

**Why this range?**
- **Standard COCO practice**: This is the standard for object detection
- **Memory vs Accuracy trade-off**:
  - Smaller (600-800): Less memory, lower accuracy
  - 800-1333: ✅ Good balance
  - Larger (1400+): Better accuracy but 4x more memory
- **Aspect ratio preserved**: Images are resized maintaining aspect ratio
- **VisDrone images**: Typically 1920x1080 or similar, so this is a reasonable downscale

**Memory impact**: Doubling image size ≈ 4x memory usage

### Batch Size: 4

```yaml
batch_size: 4
```

**Why 4?**
- **GPU Memory**: Faster R-CNN with ResNet50-FPN at 800px uses ~6-8GB VRAM per image
- **With batch_size=4**: ~24-32GB VRAM needed
- **If you have less VRAM**:
  - Reduce to `batch_size: 2` (needs ~12-16GB)
  - Or use `gradient_accumulation_steps: 2` with batch_size=2 (simulates batch_size=4)

**Gradient Accumulation:**
```yaml
gradient_accumulation_steps: 1  # Set to 2 or 4 if batch_size is small
```
- Accumulates gradients over multiple batches before updating weights
- Allows simulating larger batch sizes with less memory

### Mixed Precision: FP16

```yaml
mixed_precision: "fp16"
```

**What it does:**
- Uses 16-bit floats instead of 32-bit
- **2x less memory**, **1.5-2x faster training**
- Minimal accuracy loss (<1%)

**When to use:**
- ✅ Modern GPUs (V100, RTX 20/30/40 series, A100)
- ⚠️ Older GPUs (GTX 10 series): May not support, use "none"

### Optimizer: AdamW

```yaml
optimizer:
  name: "adamw"
  lr: 0.0001
  weight_decay: 0.0001
```

**AdamW vs SGD:**
- **AdamW**: Adaptive learning rate, works well out-of-the-box
- **SGD**: Requires more tuning, but can achieve better results with proper schedule
- **For detection**: AdamW is more forgiving, SGD requires careful LR scheduling

**Learning Rate: 0.0001**
- Standard starting point for fine-tuning pretrained models
- Too high (0.001): May diverge
- Too low (0.00001): Slow convergence

### Scheduler: Cosine Annealing

```yaml
scheduler:
  name: "cosine"
  T_max: 50
```

**Cosine Annealing:**
- Smoothly decreases LR from max to 0 over T_max epochs
- Better than step scheduler for long training
- Helps model converge to better minima

**Alternative: Step Scheduler**
```yaml
scheduler:
  name: "step"
  step_size: 10
  gamma: 0.1  # Multiply LR by 0.1 every 10 epochs
```

### Data Augmentation

```yaml
horizontal_flip_prob: 0.5
color_jitter_prob: 0.3
```

**Why these augmentations?**
- **Horizontal flip**: Common in detection, doubles training data effectively
- **Color jitter**: Helps with different lighting conditions (VisDrone has varied scenes)
- **No rotation/scale**: Detection models are sensitive; these can hurt performance

### Max Epochs: 50

- Typical for detection: 50-100 epochs
- With pretrained weights: Usually converges in 30-50 epochs
- Monitor validation mAP to decide when to stop

---

## 4. Memory (RAM/VRAM) Usage

### GPU Memory (VRAM) Requirements

**Per Image Memory:**
- Faster R-CNN ResNet50-FPN @ 800px: ~6-8 GB per image
- RetinaNet ResNet50-FPN @ 800px: ~4-5 GB per image

**Total VRAM Usage:**

| Configuration | Batch Size | Gradient Accum | Mixed Precision | Estimated VRAM |
|-------------|------------|----------------|-----------------|----------------|
| **Current (Faster R-CNN)** | 4 | 1 | FP16 | **24-32 GB** |
| Faster R-CNN | 2 | 1 | FP16 | 12-16 GB |
| Faster R-CNN | 1 | 4 | FP16 | 6-8 GB |
| RetinaNet | 4 | 1 | FP16 | 16-20 GB |
| RetinaNet | 8 | 1 | FP16 | 32-40 GB |

**If you have less VRAM:**
1. Reduce `batch_size` to 2 or 1
2. Increase `gradient_accumulation_steps` to maintain effective batch size
3. Reduce image size: `min_size: 600, max_size: 1000` (saves ~30% memory)
4. Use RetinaNet instead of Faster R-CNN
5. Disable mixed precision (if GPU doesn't support): `mixed_precision: "none"` (+2x memory)

### CPU RAM Requirements

**During Training:**
- Data loading: ~2-4 GB (depends on `num_workers`)
- Model weights: ~500 MB (ResNet50-FPN)
- PyTorch overhead: ~1-2 GB
- **Total: ~4-7 GB RAM**

**During Inference:**
- Much less: ~2-3 GB RAM

### Disk Space

- **Checkpoints**: ~500 MB each (saves top 3 + last = 4 checkpoints = ~2 GB)
- **TensorBoard logs**: ~100-500 MB per run
- **Test predictions**: ~10-50 MB

**Total per training run: ~2-3 GB**

---

## 5. Performance Estimates

### Training Speed

**On RTX 3090 (24GB VRAM):**
- Faster R-CNN, batch_size=4: ~0.5-1.0 seconds per batch
- 50 epochs on VisDrone train set (~10k images): ~6-12 hours

**On RTX 4090 (24GB VRAM):**
- ~2x faster: ~3-6 hours for 50 epochs

**On V100 (16GB VRAM):**
- Similar to RTX 3090, but may need batch_size=2

### Inference Speed

- Faster R-CNN: ~5-10 FPS (frames per second)
- RetinaNet: ~15-20 FPS

---

## 6. Recommendations by GPU

### RTX 4090 / A100 (24GB+)
```yaml
batch_size: 4
mixed_precision: "fp16"
```
✅ Can use default settings

### RTX 3090 / RTX 4090 (24GB)
```yaml
batch_size: 4
mixed_precision: "fp16"
```
✅ Same as above

### RTX 3080 / RTX 4070 (10-12GB)
```yaml
batch_size: 2
gradient_accumulation_steps: 2
mixed_precision: "fp16"
```
⚠️ Or use RetinaNet with batch_size=4

### RTX 3060 / GTX 1080 Ti (8-11GB)
```yaml
batch_size: 1
gradient_accumulation_steps: 4
mixed_precision: "fp16"
min_size: 600
max_size: 1000
```
⚠️ Or switch to RetinaNet

### Less than 8GB VRAM
- Use RetinaNet instead of Faster R-CNN
- Reduce image size further
- Consider cloud training (Google Colab Pro, AWS, etc.)

---

## Summary

**Why Faster R-CNN?** Maximum accuracy for complex scenes with small objects.

**Why ResNet50-FPN?** Good balance of accuracy and speed, multi-scale features for varying object sizes.

**Why this config?** Balanced for modern GPUs (16-24GB), can be adjusted for smaller GPUs.

**Memory needed:** 24-32GB VRAM for default config, but can be reduced with adjustments.
