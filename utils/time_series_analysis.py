"""
Time-series analysis and change detection for unauthorized expansions
"""

import numpy as np
from typing import Tuple, List, Dict, Optional
from datetime import datetime, timedelta
import json


class TemporalChangeAnalyzer:
    """Analyze temporal changes in satellite imagery"""
    
    def __init__(self, min_change_threshold: float = 0.3):
        """
        Initialize analyzer
        
        Args:
            min_change_threshold: Minimum change magnitude to flag
        """
        self.min_change_threshold = min_change_threshold
        self.change_history = {}
    
    def compute_temporal_difference(self, image_t1: np.ndarray,
                                   image_t2: np.ndarray) -> np.ndarray:
        """
        Compute pixel-level change between two temporal images
        
        Args:
            image_t1: Image at time t1
            image_t2: Image at time t2
            
        Returns:
            Change map
        """
        # Ensure same shape
        assert image_t1.shape == image_t2.shape, "Images must have same shape"
        
        # Compute change
        change = np.abs(image_t2 - image_t1)
        
        # Normalize
        change = change / (np.max(change) + 1e-8)
        
        return change
    
    def detect_change_regions(self, change_map: np.ndarray,
                             threshold: Optional[float] = None) -> np.ndarray:
        """
        Detect significant change regions
        
        Args:
            change_map: Change map from temporal difference
            threshold: Change threshold (uses default if None)
            
        Returns:
            Binary change mask
        """
        if threshold is None:
            threshold = self.min_change_threshold
        
        # Apply threshold
        change_mask = (change_map > threshold).astype(np.float32)
        
        # Morphological operations to clean up
        import cv2
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_CLOSE, kernel)
        change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_OPEN, kernel)
        
        return change_mask
    
    def track_expansion(self, segmentation_masks: List[np.ndarray],
                       timestamps: List[str]) -> Dict:
        """
        Track building expansion over time
        
        Args:
            segmentation_masks: List of segmentation masks over time
            timestamps: List of timestamps for each mask
            
        Returns:
            Expansion analysis dictionary
        """
        assert len(segmentation_masks) == len(timestamps), "Masks and timestamps must match"
        
        expansion_data = {
            'timestamps': timestamps,
            'areas': [],
            'expansions': [],
            'expansion_rates': []
        }
        
        previous_mask = None
        previous_area = 0
        
        for i, (mask, timestamp) in enumerate(zip(segmentation_masks, timestamps)):
            # Calculate area (count of building pixels)
            current_area = np.sum(mask > 0.5)
            expansion_data['areas'].append(float(current_area))
            
            if previous_mask is not None:
                # Calculate expansion
                expansion = current_area - previous_area
                expansion_data['expansions'].append(float(expansion))
                
                # Calculate expansion rate
                if expansion > 0:
                    time_diff = self._parse_time_diff(timestamps[i-1], timestamp)
                    rate = expansion / (time_diff + 1e-8)
                    expansion_data['expansion_rates'].append(float(rate))
                else:
                    expansion_data['expansion_rates'].append(0.0)
            
            previous_mask = mask
            previous_area = current_area
        
        return expansion_data
    
    def _parse_time_diff(self, date_str1: str, date_str2: str) -> float:
        """Parse time difference between date strings in days"""
        try:
            date1 = datetime.strptime(date_str1, '%Y-%m-%d')
            date2 = datetime.strptime(date_str2, '%Y-%m-%d')
            diff = (date2 - date1).days
            return float(max(diff, 1))
        except:
            return 1.0
    
    def detect_unauthorized_expansion(self, expansion_data: Dict,
                                     threshold_area: float = 100,
                                     threshold_rate: float = 5.0) -> List[Dict]:
        """
        Detect unauthorized expansions
        
        Args:
            expansion_data: Expansion analysis data
            threshold_area: Minimum area change to flag
            threshold_rate: Maximum allowed expansion rate
            
        Returns:
            List of unauthorized expansion alerts
        """
        alerts = []
        
        for i, expansion in enumerate(expansion_data['expansions']):
            if expansion > threshold_area:
                expansion_rate = expansion_data['expansion_rates'][i] if i < len(expansion_data['expansion_rates']) else 0
                
                alert = {
                    'timestamp': expansion_data['timestamps'][i],
                    'expansion_area': float(expansion),
                    'expansion_rate': float(expansion_rate),
                    'severity': 'high' if expansion_rate > threshold_rate else 'medium',
                    'status': 'flagged'
                }
                alerts.append(alert)
        
        return alerts
    
    def interpolate_missing_data(self, timestamps: List[str],
                                values: List[float]) -> Tuple[List[str], List[float]]:
        """
        Interpolate missing data in time series
        
        Args:
            timestamps: Original timestamps
            values: Original values
            
        Returns:
            Interpolated timestamps and values
        """
        dates = [datetime.strptime(ts, '%Y-%m-%d') for ts in timestamps]
        
        # Create complete date range
        min_date = min(dates)
        max_date = max(dates)
        date_range = [min_date + timedelta(days=i) for i in range((max_date - min_date).days + 1)]
        
        # Interpolate values
        interpolated_values = np.interp(
            [d.timestamp() for d in date_range],
            [d.timestamp() for d in dates],
            values
        )
        
        interpolated_timestamps = [d.strftime('%Y-%m-%d') for d in date_range]
        
        return interpolated_timestamps, interpolated_values.tolist()


class AnomalyDetector:
    """Detect anomalies in construction patterns"""
    
    @staticmethod
    def detect_outliers(data: List[float], method: str = 'iqr') -> List[int]:
        """
        Detect outliers in time series
        
        Args:
            data: Time series data
            method: 'iqr', 'zscore', or 'mad'
            
        Returns:
            Indices of outliers
        """
        if method == 'iqr':
            q1 = np.percentile(data, 25)
            q3 = np.percentile(data, 75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers = [i for i, x in enumerate(data) if x < lower or x > upper]
        
        elif method == 'zscore':
            mean = np.mean(data)
            std = np.std(data)
            outliers = [i for i, x in enumerate(data) if abs((x - mean) / (std + 1e-8)) > 3]
        
        elif method == 'mad':
            median = np.median(data)
            mad = np.median(np.abs(data - median))
            outliers = [i for i, x in enumerate(data) if abs(x - median) / (mad + 1e-8) > 2.5]
        
        else:
            outliers = []
        
        return outliers
    
    @staticmethod
    def detect_anomalous_patterns(segmentation_masks: List[np.ndarray],
                                 threshold: float = 0.5) -> List[Dict]:
        """
        Detect anomalous construction patterns
        
        Args:
            segmentation_masks: List of segmentation masks
            threshold: Confidence threshold
            
        Returns:
            List of anomaly reports
        """
        anomalies = []
        
        for i, mask in enumerate(segmentation_masks):
            # Check for fragmented patterns
            num_components = AnomalyDetector._count_connected_components(mask > 0.5)
            
            if num_components > 10:  # Too many separate buildings
                anomalies.append({
                    'timestamp_index': i,
                    'type': 'fragmented_construction',
                    'components': int(num_components),
                    'confidence': min(num_components / 20.0, 1.0)
                })
            
            # Check for abnormal shapes
            if AnomalyDetector._check_irregular_shape(mask > 0.5):
                anomalies.append({
                    'timestamp_index': i,
                    'type': 'irregular_shape',
                    'confidence': 0.7
                })
        
        return anomalies
    
    @staticmethod
    def _count_connected_components(binary_mask: np.ndarray) -> int:
        """Count connected components in binary mask"""
        import cv2
        num_labels, _ = cv2.connectedComponents(binary_mask.astype(np.uint8))
        return num_labels - 1  # Exclude background
    
    @staticmethod
    def _check_irregular_shape(binary_mask: np.ndarray, solidity_threshold: float = 0.6) -> bool:
        """Check if shape is irregular based on solidity"""
        import cv2
        contours, _ = cv2.findContours(binary_mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return False
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 100:  # Only check significant contours
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                if hull_area > 0:
                    solidity = area / hull_area
                    if solidity < solidity_threshold:
                        return True
        
        return False
