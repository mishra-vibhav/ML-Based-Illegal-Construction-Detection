"""
Training script for CNN and U-Net models
"""

import numpy as np
from tensorflow import keras
from models.architectures import ModelFactory
from data.data_loader import DataAugmentation
from datetime import datetime


class ModelTrainer:
    """Train and evaluate models"""
    
    def __init__(self, model_type: str = 'segmentation'):
        """
        Initialize trainer
        
        Args:
            model_type: 'detection', 'segmentation', or 'change_detection'
        """
        self.model_type = model_type
        self.model = None
        self.history = None
    
    def create_synthetic_dataset(self, num_samples: int = 100,
                                image_size: tuple = (256, 256, 4),
                                num_classes: int = 2):
        """
        Create synthetic training dataset
        
        Args:
            num_samples: Number of samples
            image_size: Image dimensions
            num_classes: Number of output classes
            
        Returns:
            (X_train, y_train)
        """
        print(f"Creating synthetic dataset with {num_samples} samples...")
        
        X_train = np.random.rand(num_samples, *image_size).astype(np.float32)
        
        # Create realistic variations
        for i in range(num_samples):
            # Simulate multi-spectral patterns
            X_train[i, :, :, 0] = np.random.rand(image_size[0], image_size[1]) * 0.5 + 0.3  # Red
            X_train[i, :, :, 1] = np.random.rand(image_size[0], image_size[1]) * 0.5 + 0.2  # Green
            X_train[i, :, :, 2] = np.random.rand(image_size[0], image_size[1]) * 0.5 + 0.1  # Blue
            X_train[i, :, :, 3] = np.random.rand(image_size[0], image_size[1]) * 0.6       # NIR
        
        if self.model_type == 'detection':
            # Binary classification
            y_train = keras.utils.to_categorical(
                np.random.randint(0, 2, num_samples),
                num_classes=2
            )
        elif self.model_type == 'segmentation':
            # Semantic segmentation
            y_train = np.random.randint(0, num_classes, (num_samples, image_size[0], image_size[1]))
            y_train = keras.utils.to_categorical(y_train, num_classes=num_classes)
        elif self.model_type == 'change_detection':
            # Change detection (Siamese network)
            X_train1 = X_train.copy()
            X_train2 = X_train.copy() + np.random.rand(*X_train.shape) * 0.1
            X_train = [X_train1, X_train2]
            y_train = np.random.randint(0, 2, num_samples).astype(np.float32)
        
        print(f"Dataset created: X shape {np.array(X_train).shape}, y shape {np.array(y_train).shape}")
        
        return X_train, y_train
    
    def train_model(self, X_train, y_train, epochs: int = 10,
                   batch_size: int = 32, validation_split: float = 0.2):
        """
        Train the model
        
        Args:
            X_train: Training images
            y_train: Training labels
            epochs: Number of training epochs
            batch_size: Batch size
            validation_split: Validation split ratio
            
        Returns:
            Training history
        """
        # Create model based on type
        if self.model_type == 'detection':
            self.model = ModelFactory.create_detection_model()
        elif self.model_type == 'segmentation':
            self.model = ModelFactory.create_segmentation_model()
        elif self.model_type == 'change_detection':
            self.model = ModelFactory.create_change_detection_model()
        
        print(f"\nTraining {self.model_type} model...")
        print(f"  - Epochs: {epochs}")
        print(f"  - Batch Size: {batch_size}")
        print(f"  - Validation Split: {validation_split}")
        
        # Train
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )
        
        return self.history
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate model on test set"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        print(f"\nEvaluating {self.model_type} model...")
        results = self.model.evaluate(X_test, y_test, verbose=0)
        
        metric_names = self.model.metrics_names
        for name, value in zip(metric_names, results):
            print(f"  - {name}: {value:.4f}")
        
        return results
    
    def save_model(self, filepath: str):
        """Save trained model"""
        if self.model is None:
            raise ValueError("No model to save")
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load pre-trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")


def train_all_models():
    """Train all model types"""
    print("=" * 70)
    print("TRAINING ALL MODELS")
    print("=" * 70)
    
    models_to_train = ['detection', 'segmentation', 'change_detection']
    
    for model_type in models_to_train:
        print(f"\n--- Training {model_type.upper()} Model ---")
        
        trainer = ModelTrainer(model_type=model_type)
        
        # Create dataset
        if model_type == 'change_detection':
            X_train, y_train = trainer.create_synthetic_dataset(num_samples=50)
        else:
            X_train, y_train = trainer.create_synthetic_dataset(num_samples=100)
        
        # Train
        trainer.train_model(X_train, y_train, epochs=5, batch_size=16)
        
        # Save
        save_path = f"./models/trained_{model_type}_model.h5"
        try:
            trainer.save_model(save_path)
        except Exception as e:
            print(f"Note: Could not save model to HDF5 ({e})")


def main():
    """Main training routine"""
    print("\n" + "=" * 70)
    print("MODEL TRAINING SCRIPT")
    print("=" * 70)
    print(f"Training Start Time: {datetime.now()}")
    
    try:
        # Train all models
        train_all_models()
        
        print("\n" + "=" * 70)
        print("TRAINING COMPLETED")
        print("=" * 70)
        
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
