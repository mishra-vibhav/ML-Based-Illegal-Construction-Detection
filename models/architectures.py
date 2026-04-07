"""
CNN and U-Net model architectures for building detection and segmentation
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import numpy as np


class BuildingDetectionCNN:
    """CNN model for detecting new buildings and structural changes"""
    
    @staticmethod
    def build_model(input_shape: tuple = (256, 256, 4)) -> keras.Model:
        """
        Build CNN model for classification/detection
        
        Args:
            input_shape: Input image shape (H, W, C)
            
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            # Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', 
                         input_shape=input_shape),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 4
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Global pooling and classification
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(2, activation='softmax')  # Binary: building/no-building
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss='categorical_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        return model
    
    @staticmethod
    def summary(model: keras.Model):
        """Print model summary"""
        model.summary()


class UNetSegmentation:
    """U-Net architecture for precise building footprint segmentation"""
    
    @staticmethod
    def conv_block(inputs, filters: int):
        """
        Convolutional block with two conv layers
        
        Args:
            inputs: Input tensor
            filters: Number of filters
            
        Returns:
            Output tensor
        """
        x = layers.Conv2D(filters, (3, 3), activation='relu', padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        return x
    
    @staticmethod
    def encoder_block(inputs, filters: int):
        """
        Encoder block with conv and maxpool
        
        Args:
            inputs: Input tensor
            filters: Number of filters
            
        Returns:
            Convolved output and pooled output
        """
        conv = UNetSegmentation.conv_block(inputs, filters)
        pool = layers.MaxPooling2D((2, 2))(conv)
        return conv, pool
    
    @staticmethod
    def decoder_block(inputs, skip_features, filters: int):
        """
        Decoder block with upsampling and concatenation
        
        Args:
            inputs: Input tensor
            skip_features: Skip connection from encoder
            filters: Number of filters
            
        Returns:
            Output tensor
        """
        x = layers.UpSampling2D((2, 2))(inputs)
        x = layers.Concatenate()([x, skip_features])
        x = UNetSegmentation.conv_block(x, filters)
        return x
    
    @staticmethod
    def build_model(input_shape: tuple = (256, 256, 4), num_classes: int = 2) -> keras.Model:
        """
        Build U-Net model for segmentation
        
        Args:
            input_shape: Input image shape (H, W, C)
            num_classes: Number of output classes
            
        Returns:
            Compiled U-Net model
        """
        inputs = keras.Input(shape=input_shape)
        
        # Encoder
        enc1, pool1 = UNetSegmentation.encoder_block(inputs, 32)
        enc2, pool2 = UNetSegmentation.encoder_block(pool1, 64)
        enc3, pool3 = UNetSegmentation.encoder_block(pool2, 128)
        enc4, pool4 = UNetSegmentation.encoder_block(pool3, 256)
        
        # Bottleneck
        bottleneck = UNetSegmentation.conv_block(pool4, 512)
        
        # Decoder
        dec4 = UNetSegmentation.decoder_block(bottleneck, enc4, 256)
        dec3 = UNetSegmentation.decoder_block(dec4, enc3, 128)
        dec2 = UNetSegmentation.decoder_block(dec3, enc2, 64)
        dec1 = UNetSegmentation.decoder_block(dec2, enc1, 32)
        
        # Output
        outputs = layers.Conv2D(num_classes, (1, 1), activation='softmax', 
                               padding='same')(dec1)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss='categorical_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall(),
                    keras.metrics.IoU(num_classes=num_classes, target_class_ids=[1])]
        )
        
        return model


class ChangeDetectionNet:
    """Specialized network for detecting changes between temporal images"""
    
    @staticmethod
    def build_siamese_model(input_shape: tuple = (256, 256, 4)) -> keras.Model:
        """
        Build Siamese network for change detection
        
        Args:
            input_shape: Input image shape
            
        Returns:
            Compiled Siamese model
        """
        # Base network
        base_model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, 
                         padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu')
        ])
        
        # Siamese inputs
        input1 = keras.Input(shape=input_shape)
        input2 = keras.Input(shape=input_shape)
        
        # Process both inputs through same network
        output1 = base_model(input1)
        output2 = base_model(input2)
        
        # Compute difference
        diff = layers.Subtract()([output1, output2])
        diff = layers.Dense(64, activation='relu')(diff)
        diff = layers.Dropout(0.5)(diff)
        
        # Classification
        outputs = layers.Dense(1, activation='sigmoid')(diff)
        
        model = keras.Model(inputs=[input1, input2], outputs=outputs)
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        return model


class ModelFactory:
    """Factory for creating and managing models"""
    
    _models = {}
    
    @classmethod
    def create_detection_model(cls, model_name: str = 'detection') -> keras.Model:
        """Create and cache detection model"""
        if model_name not in cls._models:
            cls._models[model_name] = BuildingDetectionCNN.build_model()
        return cls._models[model_name]
    
    @classmethod
    def create_segmentation_model(cls, model_name: str = 'segmentation') -> keras.Model:
        """Create and cache segmentation model"""
        if model_name not in cls._models:
            cls._models[model_name] = UNetSegmentation.build_model()
        return cls._models[model_name]
    
    @classmethod
    def create_change_detection_model(cls, model_name: str = 'change_detection') -> keras.Model:
        """Create and cache change detection model"""
        if model_name not in cls._models:
            cls._models[model_name] = ChangeDetectionNet.build_siamese_model()
        return cls._models[model_name]
    
    @classmethod
    def get_model(cls, model_name: str) -> keras.Model | None:
        """Get cached model"""
        return cls._models.get(model_name)
