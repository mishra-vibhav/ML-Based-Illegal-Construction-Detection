"""
Configuration file for the illegal construction detection system
"""

import json
from pathlib import Path


class Config:
    """System configuration"""
    
    # System paths
    PROJECT_ROOT = Path(__file__).parent
    DATA_DIR = PROJECT_ROOT / 'data'
    MODELS_DIR = PROJECT_ROOT / 'models'
    OUTPUT_DIR = PROJECT_ROOT / 'output'
    DASHBOARD_DIR = OUTPUT_DIR / 'dashboard'
    
    # Image preprocessing
    IMAGE_SIZE = (256, 256)
    NUM_CHANNELS = 4  # R, G, B, NIR
    NORMALIZE_IMAGES = True
    ENHANCE_CONTRAST = True
    
    # Model parameters
    DETECTION_THRESHOLD = 0.7
    SEGMENTATION_THRESHOLD = 0.5
    CONFIDENCE_THRESHOLD = 0.85
    
    # Training parameters
    EPOCHS = 30
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    VALIDATION_SPLIT = 0.2
    
    # Temporal analysis
    MIN_CHANGE_THRESHOLD = 0.3
    EXPANSION_AREA_THRESHOLD = 100  # pixels
    EXPANSION_RATE_THRESHOLD = 5.0
    
    # Geographic bounds (example: Delhi, India)
    DEFAULT_BOUNDS = {
        'min_lon': 77.0,
        'min_lat': 28.5,
        'max_lon': 77.3,
        'max_lat': 28.7
    }
    
    # Visualization
    CREATE_FOLIUM_MAP = True
    CREATE_GEOJSON = True
    CREATE_VISUALIZATIONS = True
    
    # Performance
    USE_GPU = True
    NUM_WORKERS = 4
    CACHE_IMAGES = True
    
    @classmethod
    def get_config_dict(cls):
        """Get configuration as dictionary"""
        return {
            'paths': {
                'project_root': str(cls.PROJECT_ROOT),
                'data_dir': str(cls.DATA_DIR),
                'models_dir': str(cls.MODELS_DIR),
                'output_dir': str(cls.OUTPUT_DIR),
                'dashboard_dir': str(cls.DASHBOARD_DIR)
            },
            'preprocessing': {
                'image_size': cls.IMAGE_SIZE,
                'num_channels': cls.NUM_CHANNELS,
                'normalize': cls.NORMALIZE_IMAGES,
                'enhance_contrast': cls.ENHANCE_CONTRAST
            },
            'models': {
                'detection_threshold': cls.DETECTION_THRESHOLD,
                'segmentation_threshold': cls.SEGMENTATION_THRESHOLD,
                'confidence_threshold': cls.CONFIDENCE_THRESHOLD
            },
            'training': {
                'epochs': cls.EPOCHS,
                'batch_size': cls.BATCH_SIZE,
                'learning_rate': cls.LEARNING_RATE,
                'validation_split': cls.VALIDATION_SPLIT
            },
            'temporal': {
                'min_change_threshold': cls.MIN_CHANGE_THRESHOLD,
                'expansion_area_threshold': cls.EXPANSION_AREA_THRESHOLD,
                'expansion_rate_threshold': cls.EXPANSION_RATE_THRESHOLD
            },
            'visualization': {
                'create_folium_map': cls.CREATE_FOLIUM_MAP,
                'create_geojson': cls.CREATE_GEOJSON,
                'create_visualizations': cls.CREATE_VISUALIZATIONS
            }
        }
    
    @classmethod
    def save_config(cls, filepath: str = 'config.json'):
        """Save configuration to JSON file"""
        config_dict = cls.get_config_dict()
        
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        print(f"Configuration saved to {filepath}")
    
    @classmethod
    def load_config(cls, filepath: str = 'config.json'):
        """Load configuration from JSON file"""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        print(f"Configuration loaded from {filepath}")
        return config_dict


# Create directories on import
Config.DATA_DIR.mkdir(parents=True, exist_ok=True)
Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
Config.DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
