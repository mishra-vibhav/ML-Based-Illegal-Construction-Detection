"""
Unit tests for the illegal construction detection system
"""

import unittest
import numpy as np
from pathlib import Path
import tempfile
import json

# Import modules to test
from models.architectures import BuildingDetectionCNN, UNetSegmentation, ChangeDetectionNet
from utils.preprocessing import MultiSpectralPreprocessor, ChangeDetectionPreprocessor
from data.data_loader import GeospatialDataManager, SatelliteImageLoader, DataAugmentation
from utils.time_series_analysis import TemporalChangeAnalyzer, AnomalyDetector
from dashboard.gis_dashboard import GISDashboard
from utils.logger import SystemLogger, PerformanceMonitor, EventTracker


class TestPreprocessing(unittest.TestCase):
    """Test preprocessing module"""
    
    def setUp(self):
        self.preprocessor = MultiSpectralPreprocessor()
        self.image = np.random.rand(256, 256, 4).astype(np.float32)
    
    def test_normalize_bands(self):
        """Test band normalization"""
        normalized = self.preprocessor.normalize_bands(self.image)
        self.assertEqual(normalized.shape, self.image.shape)
        self.assertTrue(np.all(normalized >= 0) and np.all(normalized <= 1))
    
    def test_compute_indices(self):
        """Test spectral index computation"""
        indices = self.preprocessor.compute_indices(self.image)
        self.assertEqual(indices.shape, (256, 256, 3))
        self.assertTrue(np.all(np.isfinite(indices)))
    
    def test_preprocess_pipeline(self):
        """Test complete preprocessing"""
        result = self.preprocessor.preprocess(self.image)
        self.assertEqual(result.shape, self.image.shape)
        self.assertTrue(np.all(np.isfinite(result)))


class TestGeospatialManager(unittest.TestCase):
    """Test geospatial data manager"""
    
    def setUp(self):
        self.geo_manager = GeospatialDataManager()
        self.bounds = (77.0, 28.5, 77.3, 28.7)
        self.image_shape = (256, 256)
    
    def test_image_to_geographic(self):
        """Test pixel to geographic conversion"""
        pixel = (100, 150)
        geo = self.geo_manager.image_to_geographic(pixel, self.bounds, self.image_shape)
        self.assertEqual(len(geo), 2)
        self.assertTrue(77.0 <= geo[0] <= 77.3)
        self.assertTrue(28.5 <= geo[1] <= 28.7)
    
    def test_geographic_to_image(self):
        """Test geographic to pixel conversion"""
        geo = (77.15, 28.6)
        pixel = self.geo_manager.geographic_to_image(geo, self.bounds, self.image_shape)
        self.assertEqual(len(pixel), 2)
        self.assertTrue(0 <= pixel[0] <= 256)
        self.assertTrue(0 <= pixel[1] <= 256)
    
    def test_building_record_creation(self):
        """Test building record creation"""
        record = self.geo_manager.create_building_record(
            building_id=1,
            location=(28.6, 77.2),
            timestamp='2024-01-01',
            confidence=0.95,
            area=1000,
            category='new'
        )
        self.assertIn('id', record)
        self.assertIn('confidence', record)
        self.assertEqual(record['confidence'], 0.95)


class TestTemporalAnalysis(unittest.TestCase):
    """Test temporal analysis"""
    
    def setUp(self):
        self.analyzer = TemporalChangeAnalyzer()
        self.image1 = np.random.rand(256, 256, 4).astype(np.float32)
        self.image2 = self.image1.copy() + np.random.rand(256, 256, 4) * 0.1
    
    def test_temporal_difference(self):
        """Test temporal difference computation"""
        diff = self.analyzer.compute_temporal_difference(self.image1, self.image2)
        self.assertEqual(diff.shape, self.image1.shape)
        self.assertTrue(np.all(diff >= 0) and np.all(diff <= 1))
    
    def test_change_detection(self):
        """Test change region detection"""
        change_map = self.analyzer.compute_temporal_difference(self.image1, self.image2)
        mask = self.analyzer.detect_change_regions(change_map)
        self.assertEqual(mask.shape, change_map.shape)
        self.assertTrue(np.all(np.isin(mask, [0, 1])))
    
    def test_expansion_tracking(self):
        """Test expansion tracking"""
        masks = [
            (np.random.rand(256, 256) > 0.7).astype(np.float32),
            (np.random.rand(256, 256) > 0.6).astype(np.float32)
        ]
        timestamps = ['2024-01-01', '2024-02-01']
        
        result = self.analyzer.track_expansion(masks, timestamps)
        self.assertIn('areas', result)
        self.assertIn('expansions', result)
        self.assertEqual(len(result['areas']), 2)


class TestAnomalyDetection(unittest.TestCase):
    """Test anomaly detection"""
    
    def test_outlier_detection_iqr(self):
        """Test IQR outlier detection"""
        data = [1, 2, 3, 4, 5, 100]  # 100 is outlier
        outliers = AnomalyDetector.detect_outliers(data, method='iqr')
        self.assertIn(5, outliers)  # Index of 100
    
    def test_outlier_detection_zscore(self):
        """Test Z-score outlier detection"""
        data = [10, 11, 12, 13, 14, 1000]  # 1000 is outlier
        outliers = AnomalyDetector.detect_outliers(data, method='zscore')
        self.assertTrue(len(outliers) > 0)


class TestDataAugmentation(unittest.TestCase):
    """Test data augmentation"""
    
    def setUp(self):
        self.image = np.random.rand(256, 256, 3).astype(np.float32)
    
    def test_random_flip(self):
        """Test random flip"""
        for _ in range(10):
            flipped = DataAugmentation.random_flip(self.image, probability=1.0)
            self.assertEqual(flipped.shape, self.image.shape)
    
    def test_random_rotation(self):
        """Test random rotation"""
        rotated = DataAugmentation.random_rotation(self.image, angle_range=30)
        self.assertEqual(rotated.shape, self.image.shape)
    
    def test_random_noise(self):
        """Test noise addition"""
        noisy = DataAugmentation.random_noise(self.image, noise_level=0.01)
        self.assertEqual(noisy.shape, self.image.shape)


class TestLogging(unittest.TestCase):
    """Test logging system"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.logger = SystemLogger(log_dir=self.temp_dir)
    
    def test_logger_initialization(self):
        """Test logger initialization"""
        self.assertIsNotNone(self.logger.logger)
        self.assertTrue(Path(self.temp_dir).exists())
    
    def test_performance_monitor(self):
        """Test performance monitoring"""
        monitor = PerformanceMonitor(self.logger)
        monitor.start_timer()
        import time
        time.sleep(0.1)
        elapsed = monitor.record_metric('test_metric')
        self.assertGreater(elapsed, 50)  # At least 50ms
    
    def test_event_tracking(self):
        """Test event tracking"""
        tracker = EventTracker(log_dir=self.temp_dir)
        tracker.track_detection(1, 0.95, (28.6, 77.2), 'new')
        
        events = tracker.get_events_by_type('detection')
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['details']['building_id'], 1)


class TestDashboard(unittest.TestCase):
    """Test GIS dashboard"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.dashboard = GISDashboard(output_dir=self.temp_dir)
    
    def test_add_detection(self):
        """Test adding detection"""
        detection = {
            'id': 1,
            'location': (28.6, 77.2),
            'timestamp': '2024-01-01',
            'confidence': 0.95,
            'area': 1000
        }
        self.dashboard.add_detection(detection)
        self.assertEqual(len(self.dashboard.detections), 1)
    
    def test_generate_report(self):
        """Test report generation"""
        detection = {
            'id': 1,
            'location': (28.6, 77.2),
            'confidence': 0.95,
            'category': 'new'
        }
        self.dashboard.add_detection(detection)
        self.dashboard.generate_report(
            output_file=f'{self.temp_dir}/report.json'
        )
        
        report_path = Path(self.temp_dir) / 'report.json'
        self.assertTrue(report_path.exists())


def run_tests():
    """Run all tests"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestPreprocessing))
    suite.addTests(loader.loadTestsFromTestCase(TestGeospatialManager))
    suite.addTests(loader.loadTestsFromTestCase(TestTemporalAnalysis))
    suite.addTests(loader.loadTestsFromTestCase(TestAnomalyDetection))
    suite.addTests(loader.loadTestsFromTestCase(TestDataAugmentation))
    suite.addTests(loader.loadTestsFromTestCase(TestLogging))
    suite.addTests(loader.loadTestsFromTestCase(TestDashboard))
    
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)


if __name__ == '__main__':
    run_tests()
