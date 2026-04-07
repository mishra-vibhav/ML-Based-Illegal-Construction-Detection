"""
Example usage and demonstration of the illegal construction detection system
"""

import numpy as np
from detection_system import (
    IllegalConstructionDetectionSystem,
    create_sample_data
)
from datetime import datetime, timedelta


def example_single_detection():
    """Example: Single image detection"""
    print("=" * 70)
    print("EXAMPLE 1: Single Satellite Image Detection")
    print("=" * 70)
    
    # Initialize system
    system = IllegalConstructionDetectionSystem()
    system.load_models()
    
    # Create sample data
    image, location, timestamp = create_sample_data()
    
    print(f"\nInput Image Shape: {image.shape}")
    print(f"Location: {location}")
    print(f"Timestamp: {timestamp}")
    
    # Run detection pipeline
    result = system.run_detection_pipeline(
        satellite_image=image,
        location=location,
        timestamp=timestamp,
        building_id=1
    )
    
    print(f"\nDetection Result:")
    print(f"  - Success: {result['success']}")
    print(f"  - Has Buildings: {result['detection']['has_buildings']}")
    print(f"  - Confidence: {result['detection']['confidence']:.2%}")
    
    if result['success']:
        print(f"  - Building Area (pixels): {result['record']['area']:.0f}")
        print(f"  - Status: {result['record']['status']}")


def example_temporal_analysis():
    """Example: Temporal series analysis"""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Temporal Change Detection (Time-Series)")
    print("=" * 70)
    
    # Initialize system
    system = IllegalConstructionDetectionSystem()
    system.load_models()
    
    # Create temporal series
    num_timestamps = 5
    datetime_base = datetime(2023, 1, 1)
    timestamps = [
        (datetime_base + timedelta(days=i*30)).isoformat()
        for i in range(num_timestamps)
    ]
    
    print(f"\nTemporal Series Timestamps:")
    for i, ts in enumerate(timestamps):
        print(f"  {i+1}. {ts}")
    
    # Create synthetic temporal series
    temporal_images = []
    for i in range(num_timestamps):
        image, _, _ = create_sample_data()
        # Simulate building growth over time
        if i > 0:
            image[100:120, 100:120, 3] = 0.7 + 0.1 * i  # Simulate expansion
        temporal_images.append(image)
    
    image_series = np.stack(temporal_images, axis=0)
    
    print(f"\nImage Series Shape: {image_series.shape}")
    print(f"First Image Shape: {image_series[0].shape}")
    
    # Analyze temporal series
    bounds = (77.0, 28.5, 77.3, 28.7)  # Geographic bounds
    temporal_results = system.analyze_temporal_series(
        image_series=image_series,
        timestamps=timestamps,
        bounds=bounds
    )
    
    print(f"\nTemporal Analysis Results:")
    print(f"  - Total Timestamps: {len(temporal_results['timestamps'])}")
    print(f"  - Building Areas: {[f'{a:.0f}' for a in temporal_results['expansion_data']['areas']]}")
    
    if temporal_results['unauthorized_expansions']:
        print(f"  - Unauthorized Expansions Detected: {len(temporal_results['unauthorized_expansions'])}")
        for alert in temporal_results['unauthorized_expansions']:
            print(f"    * Timestamp: {alert['timestamp']}")
            print(f"      Expansion Area: {alert['expansion_area']:.0f}")
            print(f"      Severity: {alert['severity']}")
    
    if temporal_results['anomalies']:
        print(f"  - Anomalies Detected: {len(temporal_results['anomalies'])}")
        for anomaly in temporal_results['anomalies']:
            print(f"    * Type: {anomaly['type']}")
    
    system.results['temporal_analysis'] = temporal_results


def example_efficiency_metrics():
    """Example: Inspection efficiency metrics"""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Manual Inspection Reduction (90% Efficiency Improvement)")
    print("=" * 70)
    
    # Initialize system
    system = IllegalConstructionDetectionSystem()
    
    # Simulate detections
    for i in range(1, 6):
        image, location, timestamp = create_sample_data()
        system.process_detection(
            image=image,
            location=(location[0] + i*0.1, location[1] + i*0.1),
            timestamp=timestamp,
            building_id=i
        )
    
    # Calculate metrics
    total_sites = 1000
    metrics = system.reduce_manual_inspections(total_sites)
    
    print(f"\nInspection Efficiency Metrics:")
    print(f"  - Total Potential Sites: {metrics['total_potential_sites']}")
    print(f"  - Automated Detections: {metrics['automated_detections']}")
    print(f"  - High Confidence Detections: {metrics['high_confidence_detections']}")
    print(f"  - Manual Inspections Eliminated: {metrics['manual_inspections_eliminated']}")
    print(f"  - Manual Inspections Required: {metrics['manual_inspections_required']}")
    print(f"  - Efficiency Improvement: {metrics['efficiency_improvement']}")


def example_gis_dashboard():
    """Example: GIS Dashboard creation"""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: GIS Dashboard Visualization")
    print("=" * 70)
    
    # Initialize system
    system = IllegalConstructionDetectionSystem()
    
    # Add sample detections
    for i in range(3):
        detection = {
            'id': i + 1,
            'location': (28.6139 + i*0.05, 77.2090 + i*0.05),
            'timestamp': create_sample_data()[2],
            'confidence': 0.85 + i*0.05,
            'area': 1000 + i*200,
            'category': ['new', 'modified', 'demolished'][i],
            'severity': ['high', 'medium', 'low'][i]
        }
        system.dashboard.add_detection(detection)
    
    # Create outputs
    print("\nGenerating GIS Dashboard Outputs...")
    system.dashboard.create_geojson_output()
    
    try:
        system.dashboard.create_folium_map(
            center_lat=28.6139,
            center_lon=77.2090,
            output_file='construction_detections.html'
        )
    except:
        print("  (Folium map creation skipped - optional)")
    
    # Generate report
    system.dashboard.generate_report()


def main():
    """Run all examples"""
    print("\n" + "=" * 70)
    print("ML-POWERED ILLEGAL CONSTRUCTION DETECTION SYSTEM")
    print("Demonstration Examples")
    print("=" * 70)
    
    try:
        # Run examples
        example_single_detection()
        example_temporal_analysis()
        example_efficiency_metrics()
        example_gis_dashboard()
        
        print("\n" + "=" * 70)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY")
        print("=" * 70)
        print("\nGenerated Files:")
        print("  - dashboard/detections.geojson")
        print("  - dashboard/detection_report.json")
        print("  - dashboard/construction_detections.html (optional)")
        
    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
