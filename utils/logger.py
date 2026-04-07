"""
Comprehensive logging and monitoring system
"""

import logging
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
import sys


class SystemLogger:
    """Centralized logging system"""
    
    def __init__(self, log_dir: str = './logs', log_level: str = 'INFO'):
        """
        Initialize logger
        
        Args:
            log_dir: Directory for log files
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_level = getattr(logging, log_level.upper(), logging.INFO)
        
        # Create loggers
        self.logger = logging.getLogger('IllegalConstruction')
        self.performance_logger = logging.getLogger('Performance')
        self.error_logger = logging.getLogger('Errors')
        
        self._setup_handlers()
    
    def _setup_handlers(self):
        """Setup logging handlers"""
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.log_level)
        console_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_handler.setFormatter(console_formatter)
        
        # File handler - general logs
        file_handler = logging.FileHandler(
            self.log_dir / 'system.log'
        )
        file_handler.setLevel(self.log_level)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        
        # Performance logger
        perf_handler = logging.FileHandler(
            self.log_dir / 'performance.log'
        )
        perf_handler.setLevel(logging.INFO)
        perf_formatter = logging.Formatter(
            '%(asctime)s - %(message)s'
        )
        perf_handler.setFormatter(perf_formatter)
        
        # Error logger
        error_handler = logging.FileHandler(
            self.log_dir / 'errors.log'
        )
        error_handler.setLevel(logging.ERROR)
        error_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d\n%(message)s\n'
        )
        error_handler.setFormatter(error_formatter)
        
        # Add handlers
        self.logger.addHandler(console_handler)
        self.logger.addHandler(file_handler)
        self.logger.setLevel(self.log_level)
        
        self.performance_logger.addHandler(console_handler)
        self.performance_logger.addHandler(perf_handler)
        self.performance_logger.setLevel(logging.INFO)
        
        self.error_logger.addHandler(error_handler)
        self.error_logger.addHandler(console_handler)
        self.error_logger.setLevel(logging.ERROR)
    
    def log_info(self, message: str):
        """Log info message"""
        self.logger.info(message)
    
    def log_debug(self, message: str):
        """Log debug message"""
        self.logger.debug(message)
    
    def log_warning(self, message: str):
        """Log warning message"""
        self.logger.warning(message)
    
    def log_error(self, message: str, exception: Optional[Exception] = None):
        """Log error message"""
        if exception:
            self.error_logger.error(message, exc_info=True)
        else:
            self.error_logger.error(message)
    
    def log_performance(self, metric_name: str, value: float, unit: str = 'ms'):
        """Log performance metric"""
        self.performance_logger.info(
            f"Performance | {metric_name}: {value:.2f}{unit}"
        )


class PerformanceMonitor:
    """Monitor system performance"""
    
    def __init__(self, logger: SystemLogger):
        """Initialize monitor"""
        self.logger = logger
        self.metrics = {}
        self.start_time = None
    
    def start_timer(self):
        """Start performance timer"""
        import time
        self.start_time = time.time()
    
    def record_metric(self, metric_name: str, start_time: float = None):
        """Record performance metric"""
        import time
        if start_time is None:
            start_time = self.start_time
        
        elapsed = (time.time() - start_time) * 1000  # Convert to ms
        self.metrics[metric_name] = elapsed
        self.logger.log_performance(metric_name, elapsed)
        return elapsed
    
    def get_summary(self) -> Dict[str, float]:
        """Get performance summary"""
        return self.metrics.copy()
    
    def save_metrics(self, filepath: str = './logs/metrics.json'):
        """Save metrics to JSON"""
        output = {
            'timestamp': datetime.now().isoformat(),
            'metrics': self.metrics
        }
        
        with open(filepath, 'w') as f:
            json.dump(output, f, indent=2)
        
        self.logger.log_info(f"Metrics saved to {filepath}")


class EventTracker:
    """Track system events for audit trail"""
    
    def __init__(self, log_dir: str = './logs'):
        """Initialize event tracker"""
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.events = []
    
    def track_event(self, event_type: str, details: Dict[str, Any]):
        """Track an event"""
        event = {
            'timestamp': datetime.now().isoformat(),
            'type': event_type,
            'details': details
        }
        self.events.append(event)
    
    def track_detection(self, building_id: int, confidence: float, 
                       location: tuple, category: str):
        """Track building detection"""
        self.track_event('detection', {
            'building_id': building_id,
            'confidence': confidence,
            'location': location,
            'category': category
        })
    
    def track_model_inference(self, model_name: str, input_shape: tuple,
                            inference_time: float):
        """Track model inference"""
        self.track_event('model_inference', {
            'model': model_name,
            'input_shape': input_shape,
            'inference_time_ms': inference_time
        })
    
    def track_error(self, error_type: str, error_message: str):
        """Track errors"""
        self.track_event('error', {
            'type': error_type,
            'message': error_message
        })
    
    def save_audit_trail(self, filepath: str = './logs/audit_trail.json'):
        """Save audit trail"""
        with open(filepath, 'w') as f:
            json.dump(self.events, f, indent=2, default=str)
    
    def get_events_by_type(self, event_type: str) -> list:
        """Get events of specific type"""
        return [e for e in self.events if e['type'] == event_type]


# Global logger instance
_logger = None

def get_logger() -> SystemLogger:
    """Get global logger instance"""
    global _logger
    if _logger is None:
        _logger = SystemLogger()
    return _logger

def get_performance_monitor() -> PerformanceMonitor:
    """Get performance monitor"""
    return PerformanceMonitor(get_logger())

def get_event_tracker() -> EventTracker:
    """Get event tracker"""
    return EventTracker()
