# Troubleshooting Guide

## Common Issues and Solutions

### 1. Installation Issues

#### Problem: "ModuleNotFoundError: No module named 'tensorflow'"
**Symptoms:**
- ImportError when running detection system
- `ModuleNotFoundError: No module named 'tensorflow'`

**Solutions:**
```bash
# Reinstall TensorFlow
pip uninstall tensorflow -y
pip install tensorflow==2.14.0

# If using GPU
pip install tensorflow[and-cuda]==2.14.0

# Verify installation
python -c "import tensorflow as tf; print(tf.__version__)"
```

---

#### Problem: "GDAL not found"
**Symptoms:**
- Error loading GeoTIFF images
- `OSError: GDAL not found`

**Solutions:**

**Windows:**
```bash
# Install via conda (easier)
conda install gdal

# Or pip with wheel
pip install gdal --only-binary :all:
```

**Linux (Ubuntu):**
```bash
sudo apt-get update
sudo apt-get install gdal-bin libgdal-dev
pip install gdal==$(gdal-config --version)
```

**macOS:**
```bash
brew install gdal
pip install gdal
```

---

### 2. Model Training Issues

#### Problem: "CUDA out of memory"
**Symptoms:**
- `ResourceExhaustedError` during training
- Error: "Allocator CUDA_0 ran out of memory"

**Solutions:**
```python
# In detection_system.py or config.py
import tensorflow as tf

# Reduce batch size
BATCH_SIZE = 8  # Decrease from 32

# Enable memory growth
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# Use mixed precision
tf.keras.mixed_precision.set_global_policy('mixed_float16')
```

```bash
# Or use CPU instead
export CUDA_VISIBLE_DEVICES=""
python train_models.py
```

---

#### Problem: "No GPU detected"
**Symptoms:**
- Training is very slow
- Logs show "No GPU devices found"

**Solutions:**
```bash
# Check TensorFlow GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Check system GPU
# Windows
nvidia-smi

# Linux
lspci | grep -i nvidia

# Reinstall CUDA support
pip install --upgrade tensorflow tensorflow-gpu
```

---

### 3. Data Loading Issues

#### Problem: "No such file or directory" for satellite images
**Symptoms:**
- FileNotFoundError when loading images
- Path not found errors

**Solutions:**
```python
from pathlib import Path

# Verify image path
image_path = Path('./data/satellite_images/image_001.tif')
print(f"File exists: {image_path.exists()}")
print(f"Absolute path: {image_path.absolute()}")

# Correct usage
from data.data_loader import SatelliteImageLoader

loader = SatelliteImageLoader('./data')
image = loader.load_image('./data/image_001.tif')
```

---

#### Problem: "Unsupported image format"
**Symptoms:**
- ValueError: Unsupported image format
- Only PNG/JPG/TIFF supported

**Solutions:**
```python
# Supported formats
SUPPORTED_FORMATS = ['.tif', '.tiff', '.jpg', '.jpeg', '.png']

# Convert image format first
from PIL import Image
import numpy as np

# If you have other formats (e.g., GeoJPEG)
img = Image.open('image.geojpeg')
img.save('image.tif')
```

---

### 4. Detection & Processing Issues

#### Problem: "Model predictions are always the same"
**Symptoms:**
- All detections have confidence ~0.5
- Model seems untrained

**Solutions:**
```python
# Check model weights
from detection_system import IllegalConstructionDetectionSystem

system = IllegalConstructionDetectionSystem()
system.load_models()

# Print model summary
system.detection_model.summary()

# Check if model is trained
print(system.detection_model.get_weights()[0])  # Should be non-zero

# Retrain if necessary
from train_models import ModelTrainer
trainer = ModelTrainer('detection')
X, y = trainer.create_synthetic_dataset(500)
trainer.train_model(X, y, epochs=30)
```

---

#### Problem: "All images flagged as no buildings"
**Symptoms:**
- No buildings detected even in urban areas
- `has_buildings` always False

**Solutions:**
```python
# Adjust detection threshold
Config.DETECTION_THRESHOLD = 0.5  # Lower from 0.7

# Check preprocessing
from utils.preprocessing import MultiSpectralPreprocessor

preprocessor = MultiSpectralPreprocessor()
processed = preprocessor.preprocess(satellite_image)

# Verify image quality
import matplotlib.pyplot as plt
plt.imshow(processed[:, :, :3])
plt.show()

# Check for NaN values
import numpy as np
print(f"Has NaN: {np.any(np.isnan(processed))}")
print(f"Value range: [{processed.min()}, {processed.max()}]")
```

---

### 5. Temporal Analysis Issues

#### Problem: "No changes detected in time series"
**Symptoms:**
- change_pixels always 0
- No unauthorized expansions found

**Solutions:**
```python
# Increase change threshold
from config import Config
Config.MIN_CHANGE_THRESHOLD = 0.1  # Lower from 0.3

# Increase expansion threshold
Config.EXPANSION_AREA_THRESHOLD = 50  # Lower from 100

# Verify temporal images are different
import numpy as np

img1 = images[0]
img2 = images[1]
diff = np.abs(img2 - img1).mean()
print(f"Average difference: {diff}")  # Should be > 0.01
```

---

### 6. Dashboard & Visualization Issues

#### Problem: "Folium map not displaying"
**Symptoms:**
- HTML file created but map not visible
- No markers or heatmap

**Solutions:**
```bash
# Install required packages
pip install folium matplotlib seaborn plotly

# Test map creation
python -c "import folium; m = folium.Map(); m.save('test.html'); print('Success')"

# Check if Folium is properly installed
python -c "import folium; print(folium.__version__)"
```

---

#### Problem: "GeoJSON coordinates are incorrect"
**Symptoms:**
- Markers appear in wrong locations
- Heatmap positioned incorrectly

**Solutions:**
```python
# Verify geographic bounds
bounds = (77.0, 28.5, 77.3, 28.7)  # (minx, miny, maxx, maxy)

# Test coordinate conversion
from data.data_loader import GeospatialDataManager

geo_mgr = GeospatialDataManager()
pixel = (100, 150)
geo_coords = geo_mgr.image_to_geographic(pixel, bounds, (256, 256))
print(f"Pixel {pixel} -> Geographic {geo_coords}")

# Verify bounds make sense
print(f"Longitude range: {bounds[0]} to {bounds[2]}")
print(f"Latitude range: {bounds[1]} to {bounds[3]}")
```

---

### 7. Performance Issues

#### Problem: "System is very slow"
**Symptoms:**
- Detection takes >10 seconds per image
- CLI commands hang

**Solutions:**
```python
# Monitor performance
from utils.logger import get_performance_monitor

monitor = get_performance_monitor()
monitor.start_timer()

# ... run detection ...

metrics = monitor.get_summary()
print(metrics)

# Profile code
import cProfile
cProfile.run('system.run_detection_pipeline(...)')

# Reduce image size
Config.IMAGE_SIZE = (128, 128)  # From (256, 256)

# Reduce batch size
Config.BATCH_SIZE = 8  # From 32
```

---

#### Problem: "High memory usage"
**Symptoms:**
- Process uses >90% RAM
- System freezes during processing

**Solutions:**
```python
# Clear image cache
from data.data_loader import SatelliteImageLoader

loader = SatelliteImageLoader('./data')
loader.cache.clear()  # Clear in-memory cache

# Process images one at a time
for image_path in image_paths:
    result = system.run_detection_pipeline(...)
    del result  # Explicitly free memory

# Monitor memory
import psutil
process = psutil.Process()
print(process.memory_info().rss / 1024 / 1024)  # MB
```

---

### 8. Docker Issues

#### Problem: "Docker build fails"
**Symptoms:**
- Docker build error
- `ERROR: failed to solve with frontend dockerfile.v0`

**Solutions:**
```bash
# Clean and retry
docker-compose down
docker system prune -a
docker-compose up --build

# Build without cache
docker build --no-cache -t illegal-construction:latest .

# Check Dockerfile syntax
docker build --progress=plain -t illegal-construction:latest .
```

---

#### Problem: "Can't access mounted volumes in container"
**Symptoms:**
- "Permission denied" errors
- Files not visible in container

**Solutions:**
```bash
# Linux: Fix permissions
sudo chown -R $USER:$USER ./data ./output ./logs

# Docker: Run with proper permissions
docker run -v $(pwd)/data:/app/data \
    --user $(id -u):$(id -g) \
    illegal-construction-detection:latest

# Docker Compose: Already configured in docker-compose.yml
```

---

### 9. Logging Issues

#### Problem: "Log files not created"
**Symptoms:**
- No logs/ directory
- No log output

**Solutions:**
```bash
# Initialize system first
python cli.py init

# Verify logs directory created
ls -la logs/

# Check write permissions
touch logs/test.log
rm logs/test.log

# Set up logging manually
from utils.logger import SystemLogger

logger = SystemLogger(log_dir='./logs', log_level='DEBUG')
logger.log_info("Test message")
```

---

### 10. Testing Issues

#### Problem: "Unit tests failing"
**Symptoms:**
- `AssertionError` in tests
- Some tests pass, some fail

**Solutions:**
```bash
# Run specific test
python -m unittest tests.TestPreprocessing.test_normalize_bands -v

# Run with verbose output
python tests.py -v 2>&1 | head -100

# Run individual module tests
python -c "import tests; tests.TestPreprocessing().test_normalize_bands()"

# Check numpy version (affects random tests)
python -c "import numpy; print(numpy.__version__)"
```

---

## Getting Help

### 1. Check Logs
```bash
tail -f logs/system.log
tail -f logs/errors.log
cat logs/audit_trail.json
```

### 2. Enable Debug Logging
```python
from utils.logger import SystemLogger

logger = SystemLogger(log_level='DEBUG')
logger.log_debug("Detailed debug information")
```

### 3. Verify Installation
```bash
python -c "
import tensorflow as tf
import torch
import numpy as np
import rasterio
import geopandas
print('All imports successful!')
"
```

### 4. System Information
```bash
# Python version
python --version

# Installed packages
pip list

# System info
# Windows
systeminfo

# Linux
uname -a

# Check GPU
nvidia-smi
```

---

## Contact & Support

- **Documentation**: See README.md
- **API Reference**: See API_REFERENCE.py
- **Configuration**: See config.py
- **Examples**: See example_usage.py

---

**Version**: 1.0.0  
**Last Updated**: April 2024
