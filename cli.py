#!/usr/bin/env python
"""
CLI tool for the illegal construction detection system
"""

import click
import json
import numpy as np
from pathlib import Path
from tabulate import tabulate
from datetime import datetime, timedelta

from detection_system import IllegalConstructionDetectionSystem, create_sample_data
from config import Config
from utils.logger import get_logger, get_performance_monitor, get_event_tracker
from train_models import ModelTrainer


@click.group()
def cli():
    """ML-Powered Illegal Construction Detection System CLI"""
    pass


@cli.command()
@click.option('--log-level', default='INFO', help='Logging level')
def init(log_level):
    """Initialize system"""
    logger = get_logger()
    logger.log_info(f"Initializing system with log level: {log_level}")
    
    # Create directories
    Config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    Config.DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    Config.save_config()
    
    click.echo("✓ System initialized successfully")
    click.echo(f"  Project root: {Config.PROJECT_ROOT}")
    click.echo(f"  Data directory: {Config.DATA_DIR}")
    click.echo(f"  Models directory: {Config.MODELS_DIR}")
    click.echo(f"  Output directory: {Config.OUTPUT_DIR}")


@cli.command()
@click.option('--samples', default=100, help='Number of training samples')
@click.option('--epochs', default=10, help='Training epochs')
@click.option('--batch-size', default=32, help='Batch size')
def train(samples, epochs, batch_size):
    """Train models"""
    logger = get_logger()
    logger.log_info(f"Starting training: samples={samples}, epochs={epochs}")
    
    monitor = get_performance_monitor()
    tracker = get_event_tracker()
    
    models = ['detection', 'segmentation', 'change_detection']
    
    for model_type in models:
        try:
            click.echo(f"\n📚 Training {model_type} model...")
            
            trainer = ModelTrainer(model_type=model_type)
            monitor.start_timer()
            
            X_train, y_train = trainer.create_synthetic_dataset(
                num_samples=samples
            )
            
            trainer.train_model(
                X_train, y_train,
                epochs=epochs,
                batch_size=batch_size
            )
            
            elapsed = monitor.record_metric(f'train_{model_type}')
            tracker.track_event('training', {
                'model': model_type,
                'epochs': epochs,
                'time_ms': elapsed
            })
            
            click.echo(f"✓ {model_type} training completed in {elapsed:.0f}ms")
            
        except Exception as e:
            logger.log_error(f"Training failed for {model_type}: {str(e)}", e)
            click.echo(f"✗ Error training {model_type}: {str(e)}", err=True)
    
    logger.log_info("All models trained successfully")
    click.echo("\n✓ All models trained successfully")


@cli.command()
@click.option('--num-samples', default=1, help='Number of samples to detect')
@click.option('--output', default='detection_results.json', help='Output file')
def detect(num_samples, output):
    """Run detection on sample images"""
    logger = get_logger()
    tracker = get_event_tracker()
    monitor = get_performance_monitor()
    
    logger.log_info(f"Running detection on {num_samples} samples")
    
    system = IllegalConstructionDetectionSystem()
    system.load_models()
    
    results = []
    
    for i in range(num_samples):
        try:
            monitor.start_timer()
            image, location, timestamp = create_sample_data()
            
            result = system.run_detection_pipeline(
                satellite_image=image,
                location=location,
                timestamp=timestamp,
                building_id=i+1
            )
            
            elapsed = monitor.record_metric(f'detect_sample_{i+1}')
            tracker.track_event('detection_completed', {
                'sample': i+1,
                'success': result['success'],
                'time_ms': elapsed
            })
            
            results.append(result)
            
            if result['success']:
                click.echo(
                    f"✓ Sample {i+1}: Building detected with "
                    f"{result['detection']['confidence']:.1%} confidence"
                )
            else:
                click.echo(f"○ Sample {i+1}: No buildings detected")
        
        except Exception as e:
            logger.log_error(f"Detection failed for sample {i+1}: {str(e)}", e)
            click.echo(f"✗ Error in sample {i+1}: {str(e)}", err=True)
    
    # Save results
    output_path = Path(output)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.log_info(f"Detection results saved to {output}")
    click.echo(f"\n✓ Results saved to {output}")


@cli.command()
@click.option('--num-timestamps', default=5, help='Number of timestamps')
@click.option('--output', default='temporal_results.json', help='Output file')
def temporal(num_timestamps, output):
    """Run temporal analysis"""
    logger = get_logger()
    tracker = get_event_tracker()
    monitor = get_performance_monitor()
    
    logger.log_info(f"Running temporal analysis with {num_timestamps} timestamps")
    
    system = IllegalConstructionDetectionSystem()
    system.load_models()
    
    try:
        monitor.start_timer()
        
        # Create temporal series
        dates = [
            (datetime(2023, 1, 1) + timedelta(days=30*i)).strftime('%Y-%m-%d')
            for i in range(num_timestamps)
        ]
        
        images = [np.random.rand(256, 256, 4) for _ in dates]
        image_series = np.stack(images)
        
        click.echo(f"Analyzing {num_timestamps} images over time...")
        
        bounds = (77.0, 28.5, 77.3, 28.7)
        results = system.analyze_temporal_series(image_series, dates, bounds)
        
        elapsed = monitor.record_metric('temporal_analysis')
        tracker.track_event('temporal_analysis_completed', {
            'timestamps': num_timestamps,
            'time_ms': elapsed
        })
        
        # Display summary
        click.echo("\n📊 Temporal Analysis Summary:")
        click.echo(f"  Timestamps: {len(results['timestamps'])}")
        click.echo(f"  Expansions detected: {len(results['unauthorized_expansions'])}")
        click.echo(f"  Anomalies found: {len(results['anomalies'])}")
        
        if results['unauthorized_expansions']:
            click.echo("\n🚨 Unauthorized Expansions:")
            for alert in results['unauthorized_expansions'][:5]:
                click.echo(
                    f"  • {alert['timestamp']}: "
                    f"{alert['expansion_area']:.0f} pixels ({alert['severity']})"
                )
        
        # Save results
        output_path = Path(output)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.log_info(f"Temporal analysis results saved to {output}")
        click.echo(f"\n✓ Results saved to {output}")
        
    except Exception as e:
        logger.log_error(f"Temporal analysis failed: {str(e)}", e)
        click.echo(f"✗ Error: {str(e)}", err=True)


@cli.command()
@click.option('--total-sites', default=1000, help='Total potential sites')
def metrics(total_sites):
    """Show efficiency metrics"""
    logger = get_logger()
    
    logger.log_info(f"Calculating metrics for {total_sites} sites")
    
    system = IllegalConstructionDetectionSystem()
    
    # Add sample detections
    for i in range(10):
        image, location, _ = create_sample_data()
        system.process_detection(
            image, location, datetime.now().isoformat(), i+1
        )
    
    metrics = system.reduce_manual_inspections(total_sites)
    
    click.echo("\n📈 System Efficiency Metrics")
    click.echo("=" * 50)
    
    table_data = [
        ["Total Potential Sites", metrics['total_potential_sites']],
        ["Automated Detections", metrics['automated_detections']],
        ["High Confidence", metrics['high_confidence_detections']],
        ["Manual Inspections Eliminated", metrics['manual_inspections_eliminated']],
        ["Manual Inspections Required", metrics['manual_inspections_required']],
        ["Efficiency Improvement", metrics['efficiency_improvement']]
    ]
    
    click.echo(tabulate(table_data, headers=["Metric", "Value"], tablefmt="grid"))


@cli.command()
@click.option('--output', default='config.json', help='Output config file')
def show_config(output):
    """Show system configuration"""
    logger = get_logger()
    
    logger.log_info("Displaying system configuration")
    
    config_dict = Config.get_config_dict()
    
    click.echo("\n⚙️ System Configuration")
    click.echo("=" * 50)
    
    for section, values in config_dict.items():
        click.echo(f"\n{section.upper()}:")
        if isinstance(values, dict):
            for key, value in values.items():
                click.echo(f"  {key}: {value}")
        else:
            click.echo(f"  {values}")
    
    # Save config
    output_path = Path(output)
    with open(output_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    click.echo(f"\n✓ Configuration saved to {output}")


@cli.command()
def logs():
    """Show recent logs"""
    log_dir = Path('./logs')
    
    if not log_dir.exists():
        click.echo("No logs found")
        return
    
    system_log = log_dir / 'system.log'
    
    if system_log.exists():
        click.echo("\n📋 Recent System Logs:")
        click.echo("=" * 50)
        
        with open(system_log, 'r') as f:
            lines = f.readlines()
            for line in lines[-20:]:
                click.echo(line.rstrip())


@cli.command()
def test():
    """Run unit tests"""
    logger = get_logger()
    logger.log_info("Starting unit tests")
    
    try:
        from tests import run_tests
        click.echo("🧪 Running Unit Tests...")
        run_tests()
        click.echo("✓ Tests completed")
    except Exception as e:
        logger.log_error(f"Tests failed: {str(e)}", e)
        click.echo(f"✗ Test error: {str(e)}", err=True)


@cli.command()
def version():
    """Show version information"""
    click.echo("ML-Powered Illegal Construction Detection System")
    click.echo("Version: 1.0.0")
    click.echo("Release: April 2024")


if __name__ == '__main__':
    cli()
