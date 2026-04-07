"""
API Reference and Advanced Usage Guide
"""

# ============================================================================
# API REFERENCE - Illegal Construction Detection System
# ============================================================================

"""
1. DETECTION_SYSTEM MODULE
==========================

Main entry point for the detection pipeline.

Classes:
--------

IllegalConstructionDetectionSystem(model_dir, output_dir)
    Main orchestrator for the detection system.
    
    Methods:
    --------
    load_models()
        Initialize CNN, U-Net, and Siamese network models
        
    detect_buildings(satellite_image, confidence_threshold=0.7) -> Dict
        Detect presence of buildings in satellite image
        Returns: {timestamp, has_buildings, confidence, preprocessed_shape}
        
    segment_buildings(satellite_image) -> np.ndarray
        Perform semantic segmentation to extract building footprints
        Returns: Segmentation mask (H, W)
        
    detect_changes(image_t1, image_t2) -> Dict
        Compare two temporal images for changes
        Returns: {change_magnitude, change_pixels, change_percentage}
        
    analyze_temporal_series(image_series, timestamps, bounds) -> Dict
        Analyze time series for construction patterns
        Args:
            image_series: (T, H, W, C) temporal images
            timestamps: List of 'YYYY-MM-DD' strings
            bounds: (minx, miny, maxx, maxy) geographic coordinates
        Returns: {expansion_data, unauthorized_expansions, anomalies}
        
    process_detection(image, location, timestamp, building_id) -> Dict
        Create a single detection record
        Returns: Building record with confidence and area
        
    run_detection_pipeline(satellite_image, location, timestamp, building_id) -> Dict
        Execute complete pipeline on single image
        Returns: {success, detection, segmentation_shape, record}
        
    generate_final_report(output_file='final_report.json') -> Dict
        Generate comprehensive detection report with GIS outputs

    reduce_manual_inspections(total_potential_sites) -> Dict
        Calculate inspection efficiency metrics
        Returns: {total_potential_sites, automated_detections, 
                 manual_inspections_eliminated, efficiency_improvement}


2. PREPROCESSING MODULE (utils/preprocessing.py)
================================================

Classes:
--------

MultiSpectralPreprocessor(normalize=True, enhance_contrast=True)
    Handles satellite image preprocessing.
    
    Methods:
    --------
    normalize_bands(image) -> np.ndarray
        Normalize each band to 0-1 range
        
    compute_indices(image, red_idx=2, nir_idx=3) -> np.ndarray
        Compute spectral indices (NDVI, NDBI, NDWI)
        Returns: (H, W, 3) indices array
        
    enhance_contrast_adaptive(image) -> np.ndarray
        Apply CLAHE enhancement
        
    preprocess(image) -> np.ndarray
        Apply complete preprocessing pipeline
        
    segment_preprocessing(image, target_size=(256, 256)) -> np.ndarray
        Prepare image for segmentation models


ChangeDetectionPreprocessor()
    Specialized preprocessor for temporal analysis.
    
    Methods:
    --------
    compute_change_map(image_t1, image_t2) -> np.ndarray
        Compute pixel-level changes
        
    normalize_temporal_series(images) -> np.ndarray
        Normalize time series consistently
        Args: images (T, H, W, C)
        Returns: Normalized image series


3. MODEL ARCHITECTURES (models/architectures.py)
=================================================

Classes:
--------

BuildingDetectionCNN
    Static methods for CNN model creation
    
    build_model(input_shape=(256, 256, 4)) -> keras.Model
        Creates CNN for binary building detection
        Output: Softmax probabilities [no_building, building]

UNetSegmentation
    U-Net architecture for precise segmentation
    
    build_model(input_shape=(256, 256, 4), num_classes=2) -> keras.Model
        Creates U-Net for pixel-level segmentation
        Output: Softmax probabilities for each pixel

ChangeDetectionNet
    Siamese network for temporal change detection
    
    build_siamese_model(input_shape=(256, 256, 4)) -> keras.Model
        Creates Siamese network
        Inputs: Two satellite images
        Output: Change probability (0-1)

ModelFactory
    Factory pattern for model management
    
    Methods:
    --------
    create_detection_model(model_name='detection') -> keras.Model
    create_segmentation_model(model_name='segmentation') -> keras.Model
    create_change_detection_model(model_name='change_detection') -> keras.Model
    get_model(model_name) -> keras.Model | None


4. DATA LOADING (data/data_loader.py)
======================================

Classes:
--------

SatelliteImageLoader(data_dir)
    Load and manage satellite imagery
    
    Methods:
    --------
    load_image(filepath) -> np.ndarray
        Load image from various formats (TIFF, PNG, JPG)
        
    load_tiff_image(filepath) -> np.ndarray
        Load GeoTIFF with geographic metadata
        
    get_image_metadata(filepath) -> Dict
        Extract image metadata (bounds, resolution, CRS)
        
    load_temporal_series(date_list, image_dir) -> Tuple[np.ndarray, List[str]]
        Load time series of images
        Args: dates ['2023-01-01', '2023-02-01', ...], directory
        Returns: (T, H, W, C) images and loaded dates

GeospatialDataManager()
    Handle geospatial coordinates and transformations
    
    Methods:
    --------
    load_geojson(filepath) -> Dict
        Load GeoJSON file
        
    extract_coordinates(geojson_data) -> List[Tuple]
        Extract coordinates from GeoJSON features
        
    image_to_geographic(pixel_coords, bounds, image_shape) -> Tuple
        Convert pixel coordinates to geographic (lon, lat)
        
    geographic_to_image(geo_coords, bounds, image_shape) -> Tuple
        Convert geographic coordinates to pixel (x, y)
        
    create_building_record(building_id, location, timestamp, 
                          confidence, area, category='new') -> Dict
        Create detection record

DataAugmentation
    Static methods for data augmentation
    
    Methods:
    --------
    random_flip(image, probability=0.5) -> np.ndarray
    random_rotation(image, angle_range=15) -> np.ndarray
    random_noise(image, noise_level=0.01) -> np.ndarray
    augment_batch(images, augment_prob=0.5) -> np.ndarray


5. TEMPORAL ANALYSIS (utils/time_series_analysis.py)
======================================================

Classes:
--------

TemporalChangeAnalyzer(min_change_threshold=0.3)
    Analyze temporal changes
    
    Methods:
    --------
    compute_temporal_difference(image_t1, image_t2) -> np.ndarray
        Compute change magnitude between images
        
    detect_change_regions(change_map, threshold=None) -> np.ndarray
        Threshold and clean change map
        
    track_expansion(segmentation_masks, timestamps) -> Dict
        Track building area growth
        Returns: {timestamps, areas, expansions, expansion_rates}
        
    detect_unauthorized_expansion(expansion_data, threshold_area=100, 
                                 threshold_rate=5.0) -> List[Dict]
        Identify unauthorized expansions
        Returns: List of alerts with severity levels
        
    interpolate_missing_data(timestamps, values) -> Tuple[List, List]
        Fill gaps in time series using interpolation


AnomalyDetector
    Static methods for anomaly detection
    
    Methods:
    --------
    detect_outliers(data, method='iqr') -> List[int]
        IQR, Z-score, or MAD outlier detection
        Returns: Indices of outliers
        
    detect_anomalous_patterns(segmentation_masks, threshold=0.5) -> List[Dict]
        Detect irregular construction patterns
        Returns: List of anomalies with types and confidence


6. GIS DASHBOARD (dashboard/gis_dashboard.py)
==============================================

Classes:
--------

GISDashboard(output_dir='./dashboard_output')
    Create GIS visualizations
    
    Methods:
    --------
    add_detection(detection: Dict)
        Add detection to dashboard
        
    create_folium_map(center_lat, center_lon, zoom_level=12, 
                     output_file='map.html')
        Create interactive Folium map with detections
        Features: Markers, heatmap, cluster analysis
        
    create_geojson_output(filename='detections.geojson')
        Export detections as GeoJSON
        
    create_heatmap_data(segmentation_masks, bounds, 
                       output_file='heatmap_data.json')
        Create heatmap point cloud data
        
    generate_report(output_file='detection_report.json')
        Generate comprehensive JSON report

SpatialVisualization
    Static methods for spatial visualization
    
    Methods:
    --------
    plot_detection_map(image, mask, detections, output_file)
        Create 3-panel visualization (original, mask, overlay)
        
    plot_temporal_analysis(temporal_data, output_file)
        Plot building area changes over time


7. TRAINING (train_models.py)
==============================

Classes:
--------

ModelTrainer(model_type='segmentation')
    Train AI models
    
    Methods:
    --------
    create_synthetic_dataset(num_samples=100, image_size=(256,256,4), 
                            num_classes=2) -> Tuple[np.ndarray, np.ndarray]
        Generate synthetic training data
        
    train_model(X_train, y_train, epochs=10, batch_size=32, 
               validation_split=0.2)
        Train model
        
    evaluate_model(X_test, y_test)
        Evaluate on test set
        
    save_model(filepath)
        Save trained model
        
    load_model(filepath)
        Load pre-trained model


8. CONFIGURATION (config.py)
==============================

Class:
------

Config
    Static configuration class
    
    Attributes:
    -----------
    IMAGE_SIZE = (256, 256)
    NUM_CHANNELS = 4
    DETECT_THRESHOLD = 0.7
    SEGMENTATION_THRESHOLD = 0.5
    CONFIDENCE_THRESHOLD = 0.85
    EPOCHS = 30
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    EXPANSION_AREA_THRESHOLD = 100
    EXPANSION_RATE_THRESHOLD = 5.0
    
    Methods:
    --------
    get_config_dict() -> Dict
        Get all configurations as dictionary
        
    save_config(filepath='config.json')
        Save to JSON
        
    load_config(filepath='config.json') -> Dict
        Load from JSON


============================================================================
ADVANCED USAGE EXAMPLES
============================================================================

Example 1: Custom Model Training
---------------------------------

from train_models import ModelTrainer
import numpy as np

trainer = ModelTrainer(model_type='segmentation')
X_train, y_train = trainer.create_synthetic_dataset(num_samples=500)
trainer.train_model(X_train, y_train, epochs=50, batch_size=64)
trainer.save_model('./custom_segmentation_model.h5')


Example 2: Real Satellite Image Processing
--------------------------------------------

from data.data_loader import SatelliteImageLoader
from detection_system import IllegalConstructionDetectionSystem

loader = SatelliteImageLoader('./satellite_data')

# Load TIFF with geographic metadata
image = loader.load_tiff_image('satellite_2024_01.tif')
metadata = loader.get_image_metadata('satellite_2024_01.tif')

# Process with detection system
system = IllegalConstructionDetectionSystem()
system.load_models()
result = system.run_detection_pipeline(image, (28.6, 77.2), '2024-01-01', 1)


Example 3: Multi-Spectral Index Computation
---------------------------------------------

from utils.preprocessing import MultiSpectralPreprocessor
import numpy as np

preprocessor = MultiSpectralPreprocessor()

# Load 4-channel image (R, G, B, NIR)
image = np.random.rand(256, 256, 4)

# Compute spectral indices
indices = preprocessor.compute_indices(
    image, 
    red_idx=2,    # Red is at index 2
    nir_idx=3     # NIR is at index 3
)

# indices[:, :, 0] = NDVI (vegetation index)
# indices[:, :, 1] = NDBI (building index)
# indices[:, :, 2] = NDWI (water index)


Example 4: Coordinate Transformations
---------------------------------------

from data.data_loader import GeospatialDataManager

geo_manager = GeospatialDataManager()

# Convert pixel to geographic
pixel = (100, 150)
bounds = (77.0, 28.5, 77.3, 28.7)
image_shape = (256, 256)

geo_coords = geo_manager.image_to_geographic(pixel, bounds, image_shape)
print(f"Longitude: {geo_coords[0]:.4f}, Latitude: {geo_coords[1]:.4f}")

# Convert back
pixel_back = geo_manager.geographic_to_image(geo_coords, bounds, image_shape)


Example 5: Complete Time-Series Workflow
-----------------------------------------

from detection_system import IllegalConstructionDetectionSystem
from datetime import datetime, timedelta
import numpy as np

system = IllegalConstructionDetectionSystem()
system.load_models()

# Create temporal series over 6 months
dates = [(datetime(2023, 1, 1) + timedelta(days=30*i)).strftime('%Y-%m-%d') 
         for i in range(6)]
images = [np.random.rand(256, 256, 4) for _ in dates]
image_series = np.stack(images)

# Analyze
bounds = (77.0, 28.5, 77.3, 28.7)
results = system.analyze_temporal_series(image_series, dates, bounds)

# Extract insights
print(f"Expansions detected: {len(results['unauthorized_expansions'])}")
print(f"Anomalies found: {len(results['anomalies'])}")

# Generate outputs
system.generate_final_report()


============================================================================
OUTPUT FORMATS
============================================================================

1. Detection Record (JSON)
---------------------------
{
    "id": 1,
    "location": [28.6139, 77.2090],
    "timestamp": "2024-01-15T10:30:00",
    "confidence": 0.92,
    "area": 1250.5,
    "category": "new",
    "status": "flagged"
}

2. Expansion Alert (JSON)
--------------------------
{
    "timestamp": "2024-02-15T10:30:00",
    "expansion_area": 250.0,
    "expansion_rate": 8.3,
    "severity": "high",
    "status": "flagged"
}

3. GeoJSON Feature
-------------------
{
    "type": "Feature",
    "geometry": {
        "type": "Point",
        "coordinates": [77.2090, 28.6139]
    },
    "properties": {
        "id": 1,
        "category": "new",
        "confidence": 0.92,
        "timestamp": "2024-01-15",
        "area": 1250.5
    }
}

============================================================================
"""

# This file serves as API reference documentation
# Refer to individual modules and classes for detailed implementation
