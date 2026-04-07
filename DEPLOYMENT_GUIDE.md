# Deployment Guide

## Table of Contents
1. [Pre-requisites](#pre-requisites)
2. [Installation](#installation)
3. [Configuration](#configuration)
4. [Running the System](#running-the-system)
5. [Docker Deployment](#docker-deployment)
6. [Performance Optimization](#performance-optimization)
7. [Monitoring](#monitoring)

---

## Pre-requisites

### System Requirements
- **OS**: Windows 10+, Linux (Ubuntu 18.04+), or macOS
- **Python**: 3.8 or higher
- **RAM**: Minimum 8GB (16GB+ recommended)
- **GPU**: NVIDIA GPU with CUDA 11.0+ (optional but recommended for faster inference)
- **Disk Space**: Minimum 5GB for models and data

### Required Libraries
- GDAL (for geospatial data)
- Docker & Docker Compose (for containerized deployment)

---

## Installation

### Step 1: Clone Repository
```bash
cd c:\Users\vibha\OneDrive\Desktop\illegal_construction
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Initialize System
```bash
python cli.py init --log-level INFO
```

This creates:
- `./logs/` - Log files
- `./output/` - Detection results
- `./dashboard/` - GIS visualizations
- `./data/` - Input satellite images
- `./models/` - Trained models

---

## Configuration

### Edit Configuration File
```bash
# Show current configuration
python cli.py show-config

# This generates config.json with all settings
```

### Key Configuration Parameters

Edit `config.py` to customize:

```python
# Image preprocessing
IMAGE_SIZE = (256, 256)          # Image dimensions
NUM_CHANNELS = 4                 # RGB + NIR
NORMALIZE_IMAGES = True          # Normalize to 0-1
ENHANCE_CONTRAST = True          # Apply CLAHE

# Model thresholds
DETECTION_THRESHOLD = 0.7        # Building detection confidence
SEGMENTATION_THRESHOLD = 0.5     # Pixel segmentation threshold
CONFIDENCE_THRESHOLD = 0.85      # Alert threshold

# Temporal analysis
MIN_CHANGE_THRESHOLD = 0.3       # Minimum detectable change
EXPANSION_AREA_THRESHOLD = 100   # Pixels threshold
EXPANSION_RATE_THRESHOLD = 5.0   # Pixels/day threshold

# Geographic bounds (customize for your region)
DEFAULT_BOUNDS = {
    'min_lon': 77.0,
    'min_lat': 28.5,
    'max_lon': 77.3,
    'max_lat': 28.7
}
```

---

## Running the System

### Command Line Interface

#### 1. Train Models
```bash
python cli.py train --samples 100 --epochs 10 --batch-size 32
```

#### 2. Run Detection
```bash
python cli.py detect --num-samples 5 --output results.json
```

#### 3. Run Temporal Analysis
```bash
python cli.py temporal --num-timestamps 5 --output temporal_results.json
```

#### 4. View Efficiency Metrics
```bash
python cli.py metrics --total-sites 1000
```

#### 5. Show Logs
```bash
python cli.py logs
```

#### 6. Run Tests
```bash
python cli.py test
```

### Python API Usage

```python
from detection_system import IllegalConstructionDetectionSystem
import numpy as np

# Initialize system
system = IllegalConstructionDetectionSystem()
system.load_models()

# Load satellite image
image = np.random.rand(256, 256, 4)

# Run detection
result = system.run_detection_pipeline(
    satellite_image=image,
    location=(28.6139, 77.2090),
    timestamp='2024-01-15',
    building_id=1
)

# Generate report
system.generate_final_report()
```

---

## Docker Deployment

### Prerequisites
- Docker: [Install Docker](https://docs.docker.com/get-docker/)
- Docker Compose: [Install Docker Compose](https://docs.docker.com/compose/install/)

### Build and Run

```bash
# Build Docker image
docker build -t illegal-construction-detection:latest .

# Run container
docker run -v $(pwd)/data:/app/data \
           -v $(pwd)/output:/app/output \
           -v $(pwd)/logs:/app/logs \
           illegal-construction-detection:latest

# Using Docker Compose (easier)
docker-compose up -d
```

### Access Dashboard
```
http://localhost:5001
```

### View Logs in Container
```bash
docker logs illegal_construction_detection
```

### Stop Container
```bash
docker-compose down
```

---

## Performance Optimization

### 1. GPU Acceleration
```python
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Use GPU 0

# Check TensorFlow GPU
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

### 2. Batch Processing
```python
from detection_system import IllegalConstructionDetectionSystem
import numpy as np

system = IllegalConstructionDetectionSystem()
system.load_models()

# Process batch of images
batch = [np.random.rand(256, 256, 4) for _ in range(10)]

for i, image in enumerate(batch):
    result = system.run_detection_pipeline(
        image, (28.6, 77.2), f'2024-01-{i+1:02d}', i+1
    )
```

### 3. Model Quantization (Reduce Size)
```python
import tensorflow as tf

# Convert to TFLite for mobile deployment
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('model.tflite', 'wb') as f:
    f.write(tflite_model)
```

### 4. Parallel Processing
```python
from multiprocessing import Pool
from detection_system import IllegalConstructionDetectionSystem

def process_image(image):
    system = IllegalConstructionDetectionSystem()
    system.load_models()
    return system.run_detection_pipeline(image, (28.6, 77.2), '2024-01-01', 1)

images = [np.random.rand(256, 256, 4) for _ in range(50)]

with Pool(4) as pool:
    results = pool.map(process_image, images)
```

---

## Monitoring

### 1. System Logs
```bash
# View logs
cat logs/system.log

# Monitor in real-time
tail -f logs/system.log
```

### 2. Performance Metrics
```bash
python
>>> from utils.logger import get_performance_monitor
>>> monitor = get_performance_monitor()
>>> metrics = monitor.get_summary()
>>> print(metrics)
```

### 3. Event Audit Trail
```bash
# Events are saved in logs/audit_trail.json
cat logs/audit_trail.json
```

### 4. Model Performance
```python
from tests import TestPreprocessing
import unittest

# Run specific tests
suite = unittest.TestLoader().loadTestsFromTestCase(TestPreprocessing)
unittest.TextTestRunner(verbosity=2).run(suite)
```

---

## Troubleshooting

### Issue: CUDA/GPU Not Detected
**Solution:**
```bash
pip install --upgrade tensorflow tensorflow-gpu
# Or use CPU-only
pip install tensorflow-cpu
```

### Issue: Out of Memory
**Solution:**
```python
# Reduce batch size
Config.BATCH_SIZE = 16  # Default 32

# Reduce image size
Config.IMAGE_SIZE = (128, 128)  # Default (256, 256)
```

### Issue: Model Not Loading
**Solution:**
```bash
# Check model directory
python cli.py show-config

# Retrain models
python cli.py train --samples 50 --epochs 5
```

### Issue: Docker Build Fails
**Solution:**
```bash
# Clean build
docker-compose down
docker system prune -a
docker-compose up --build
```

---

## Production Checklist

- [ ] Install production dependencies: `pip install -r requirements.txt`
- [ ] Configure geographic bounds for your region
- [ ] Train models on real satellite imagery
- [ ] Set up logging directory with sufficient disk space
- [ ] Configure backup strategy for detected buildings
- [ ] Set up automated scheduling (cron jobs)
- [ ] Test system with sample data
- [ ] Configure email alerts for high-confidence detections
- [ ] Document API endpoints
- [ ] Set up monitoring and alerting

---

## Support & Resources

- **Documentation**: See [API_REFERENCE.py](API_REFERENCE.py)
- **Examples**: See [example_usage.py](example_usage.py)
- **Configuration**: See [config.py](config.py)
- **Issues**: Check [logs/](logs/) directory

---

**Version**: 1.0.0  
**Last Updated**: April 2024
