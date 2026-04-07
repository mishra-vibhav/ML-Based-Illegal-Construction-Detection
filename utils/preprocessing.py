"""
Multi-spectral preprocessing and normalization utilities for satellite imagery
"""

import numpy as np
import cv2
from sklearn import preprocessing as skpre
from typing import Tuple, Optional


class MultiSpectralPreprocessor:
    """Handles multi-spectral image preprocessing and enhancement"""
    
    def __init__(self, normalize: bool = True, enhance_contrast: bool = True):
        """
        Initialize preprocessor
        
        Args:
            normalize: Whether to normalize images
            enhance_contrast: Whether to enhance contrast
        """
        self.normalize = normalize
        self.enhance_contrast = enhance_contrast
        self.scaler = skpre.StandardScaler()
    
    def normalize_bands(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize individual image bands to 0-1 range
        
        Args:
            image: Input image (H, W, C)
            
        Returns:
            Normalized image
        """
        image_normalized = np.zeros_like(image, dtype=np.float32)
        for i in range(image.shape[2]):
            band = image[:, :, i]
            band_min = band.min()
            band_max = band.max()
            if band_max > band_min:
                image_normalized[:, :, i] = (band - band_min) / (band_max - band_min)
            else:
                image_normalized[:, :, i] = 0
        return image_normalized
    
    def compute_indices(self, image: np.ndarray, 
                       red_idx: int = 2, nir_idx: int = 3) -> np.ndarray:
        """
        Compute vegetation and water indices
        
        Args:
            image: Input image (H, W, C)
            red_idx: Index of red band
            nir_idx: Index of NIR band
            
        Returns:
            Computed indices
        """
        indices = np.zeros((image.shape[0], image.shape[1], 3), dtype=np.float32)
        
        # NDVI (Normalized Difference Vegetation Index)
        red = image[:, :, red_idx].astype(np.float32)
        nir = image[:, :, nir_idx].astype(np.float32)
        
        ndvi = (nir - red) / (nir + red + 1e-8)
        indices[:, :, 0] = ndvi
        
        # NDBI (Normalized Difference Built-up Index) - for building detection
        # Typically: (SWIR - NIR) / (SWIR + NIR)
        if image.shape[2] > 4:
            swir = image[:, :, 4].astype(np.float32)
            ndbi = (swir - nir) / (swir + nir + 1e-8)
            indices[:, :, 1] = ndbi
        
        # NDWI (Normalized Difference Water Index)
        if image.shape[2] > 5:
            green = image[:, :, 1].astype(np.float32)
            ndwi = (green - nir) / (green + nir + 1e-8)
            indices[:, :, 2] = ndwi
        
        return indices
    
    def enhance_contrast_adaptive(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
        
        Args:
            image: Input image
            
        Returns:
            Contrast-enhanced image
        """
        if len(image.shape) == 3:
            enhanced = np.zeros_like(image, dtype=np.float32)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            
            for i in range(image.shape[2]):
                band = (image[:, :, i] * 255).astype(np.uint8)
                enhanced[:, :, i] = clahe.apply(band) / 255.0
            return enhanced
        else:
            band = (image * 255).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(band) / 255.0
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Apply complete preprocessing pipeline
        
        Args:
            image: Input satellite image
            
        Returns:
            Preprocessed image
        """
        # Normalize bands
        if self.normalize:
            image = self.normalize_bands(image)
        
        # Enhance contrast
        if self.enhance_contrast:
            image = self.enhance_contrast_adaptive(image)
        
        return image
    
    def segment_preprocessing(self, image: np.ndarray, 
                             target_size: Tuple[int, int] = (256, 256)) -> np.ndarray:
        """
        Prepare image for segmentation models
        
        Args:
            image: Input image
            target_size: Target dimensions
            
        Returns:
            Resized and preprocessed image
        """
        image = self.preprocess(image)
        image = cv2.resize(image, target_size, interpolation=cv2.INTER_CUBIC)
        return image


class ChangeDetectionPreprocessor:
    """Handles preprocessing for temporal change detection"""
    
    def __init__(self):
        self.preprocessor = MultiSpectralPreprocessor()
    
    def compute_change_map(self, image_t1: np.ndarray, 
                          image_t2: np.ndarray) -> np.ndarray:
        """
        Compute change map between two temporal images
        
        Args:
            image_t1: Image at time t1
            image_t2: Image at time t2
            
        Returns:
            Change map
        """
        # Preprocess both images
        img1_proc = self.preprocessor.preprocess(image_t1)
        img2_proc = self.preprocessor.preprocess(image_t2)
        
        # Compute difference
        change_map = np.abs(img2_proc - img1_proc)
        
        # Threshold to detect significant changes
        threshold = np.mean(change_map) + 2 * np.std(change_map)
        change_map = (change_map > threshold).astype(np.float32)
        
        return change_map
    
    def normalize_temporal_series(self, images: np.ndarray) -> np.ndarray:
        """
        Normalize a time series of images consistently
        
        Args:
            images: Array of images (T, H, W, C)
            
        Returns:
            Normalized image series
        """
        normalized = np.zeros_like(images, dtype=np.float32)
        
        for t in range(images.shape[0]):
            normalized[t] = self.preprocessor.preprocess(images[t])
        
        return normalized
