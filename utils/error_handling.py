"""
Error handling decorators and utilities
"""

import functools
import time
from typing import Callable, Any, Optional
from utils.logger import get_logger, get_event_tracker, get_performance_monitor


def handle_errors(func: Callable) -> Callable:
    """Decorator for error handling"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger = get_logger()
        tracker = get_event_tracker()
        
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.log_error(f"Error in {func.__name__}: {str(e)}", e)
            tracker.track_error(type(e).__name__, str(e))
            raise
    
    return wrapper


def log_performance(func: Callable) -> Callable:
    """Decorator for performance logging"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger = get_logger()
        monitor = get_performance_monitor()
        tracker = get_event_tracker()
        
        start_time = time.time()
        
        try:
            result = func(*args, **kwargs)
            elapsed = monitor.record_metric(func.__name__, start_time)
            logger.log_info(
                f"{func.__name__} completed in {elapsed:.2f}ms"
            )
            return result
        except Exception as e:
            logger.log_error(f"Error in {func.__name__}: {str(e)}", e)
            tracker.track_error(type(e).__name__, str(e))
            raise
    
    return wrapper


def validate_input(required_params: list = None) -> Callable:
    """Decorator for input validation"""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_logger()
            
            # Validate required parameters
            if required_params:
                for param in required_params:
                    if param not in kwargs and param not in args:
                        raise ValueError(f"Missing required parameter: {param}")
            
            # Validate shapes for numpy arrays
            for key, value in kwargs.items():
                if hasattr(value, 'shape'):
                    if value.size == 0:
                        raise ValueError(f"Empty array provided for {key}")
            
            logger.log_debug(f"Input validation passed for {func.__name__}")
            return func(*args, **kwargs)
        
        return wrapper
    
    return decorator


class ValidationError(Exception):
    """Custom validation error"""
    pass


class ModelError(Exception):
    """Custom model error"""
    pass


class DataError(Exception):
    """Custom data error"""
    pass


def retry(max_attempts: int = 3, delay: float = 1.0) -> Callable:
    """Retry decorator"""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = get_logger()
            
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt < max_attempts - 1:
                        logger.log_warning(
                            f"Attempt {attempt + 1} failed for {func.__name__}, "
                            f"retrying in {delay}s..."
                        )
                        time.sleep(delay)
                    else:
                        logger.log_error(
                            f"All {max_attempts} attempts failed for {func.__name__}",
                            e
                        )
                        raise
        
        return wrapper
    
    return decorator
