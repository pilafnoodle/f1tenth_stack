#!/usr/bin/env python3
"""
Lidar Autoencoder Module

Reusable class for loading and using trained lidar autoencoder models.
Handles model loading, compression, and decompression.

Usage:
    from lidar_autoencoder import LidarAutoencoder
    
    # Load trained model
    autoencoder = LidarAutoencoder(model_path='/path/to/model.pth')
    
    # Compress lidar scan
    compressed = autoencoder.compress(lidar_ranges)  # 1080D -> 16D
    
    # Decompress (optional)
    reconstructed = autoencoder.decompress(compressed)  # 16D -> 1080D
"""

import torch
import torch.nn as nn
import numpy as np
import os


class LidarAutoencoderModel(nn.Module):
    """Neural network architecture for lidar autoencoder"""
    def __init__(self, input_dim=1080, encoding_dim=16):
        super(LidarAutoencoderModel, self).__init__()
        
        # Calculate intermediate dimensions
        dim1 = max(512, encoding_dim * 8)
        dim2 = max(256, encoding_dim * 4)
        dim3 = max(128, encoding_dim * 2)
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, dim1),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dim1, dim2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dim2, dim3),
            nn.ReLU(),
            nn.Linear(dim3, encoding_dim)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, dim3),
            nn.ReLU(),
            nn.Linear(dim3, dim2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dim2, dim1),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(dim1, input_dim)
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def encode(self, x):
        return self.encoder(x)


class LidarAutoencoder:
    """
    High-level interface for lidar compression using trained autoencoder.
    
    Example:
        autoencoder = LidarAutoencoder('/path/to/model.pth')
        compressed = autoencoder.compress(lidar_scan)  # numpy array 1080D -> 16D
    """
    
    def __init__(self, model_path, device=None):
        """
        Initialize autoencoder from saved model.
        
        Args:
            model_path (str): Path to saved .pth model file
            device (str, optional): 'cuda', 'cpu', or None for auto-detect
        """
        self.model_path = model_path
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load trained model from checkpoint"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        # Load checkpoint
        from sklearn.preprocessing import StandardScaler
        torch.serialization.add_safe_globals([StandardScaler])
        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        
        # Extract model parameters
        self.encoding_dim = checkpoint['encoding_dim']
        self.input_dim = checkpoint['input_dim']
        self.scaler = checkpoint['scaler']
        
        # Create model and load weights
        self.model = LidarAutoencoderModel(
            input_dim=self.input_dim,
            encoding_dim=self.encoding_dim
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode
    
    def compress(self, lidar_ranges):
        """
        Compress lidar scan to lower dimensional representation.
        
        Args:
            lidar_ranges (np.ndarray): Raw lidar ranges, shape (input_dim,)
                                       Can contain inf/nan values
        
        Returns:
            np.ndarray: Compressed representation, shape (encoding_dim,)
        """
        # Handle single scan or batch
        if lidar_ranges.ndim == 1:
            lidar_ranges = lidar_ranges.reshape(1, -1)
        
        # Validate input dimension
        if lidar_ranges.shape[1] != self.input_dim:
            raise ValueError(
                f"Input dimension mismatch: expected {self.input_dim}, "
                f"got {lidar_ranges.shape[1]}"
            )
        
        # Clean data (replace inf/nan with 0)
        ranges_clean = np.nan_to_num(lidar_ranges, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Normalize using training scaler
        normalized = self.scaler.transform(ranges_clean)
        
        # Convert to tensor and compress
        tensor_data = torch.FloatTensor(normalized).to(self.device)
        
        with torch.no_grad():
            compressed = self.model.encode(tensor_data)
        
        # Return as numpy array
        result = compressed.cpu().numpy()
        
        # Return single array if single scan was provided
        if result.shape[0] == 1:
            return result.flatten()
        return result
    
    def decompress(self, compressed_data):
        """
        Decompress encoded representation back to lidar scan.
        
        Args:
            compressed_data (np.ndarray): Compressed data, shape (encoding_dim,)
        
        Returns:
            np.ndarray: Reconstructed lidar ranges, shape (input_dim,)
        """
        # Handle single sample or batch
        if compressed_data.ndim == 1:
            compressed_data = compressed_data.reshape(1, -1)
        
        # Validate encoding dimension
        if compressed_data.shape[1] != self.encoding_dim:
            raise ValueError(
                f"Encoding dimension mismatch: expected {self.encoding_dim}, "
                f"got {compressed_data.shape[1]}"
            )
        
        # Convert to tensor and decode
        tensor_encoded = torch.FloatTensor(compressed_data).to(self.device)
        
        with torch.no_grad():
            decoded = self.model.decoder(tensor_encoded)
        
        # Denormalize
        decoded_np = decoded.cpu().numpy()
        reconstructed = self.scaler.inverse_transform(decoded_np)
        
        # Return single array if single sample was provided
        if reconstructed.shape[0] == 1:
            return reconstructed.flatten()
        return reconstructed
    
    def get_info(self):
        """
        Get model information.
        
        Returns:
            dict: Model parameters (input_dim, encoding_dim, device)
        """
        return {
            'input_dim': self.input_dim,
            'encoding_dim': self.encoding_dim,
            'device': str(self.device),
            'model_path': self.model_path,
            'compression_ratio': self.input_dim / self.encoding_dim
        }
    
    def __repr__(self):
        return (f"LidarAutoencoder({self.input_dim}D → {self.encoding_dim}D, "
                f"compression={self.input_dim/self.encoding_dim:.1f}x, "
                f"device={self.device})")


# Example usage
if __name__ == '__main__':
    # Example: Load and test autoencoder
    model_path = '/sim_ws/src/ground_truth/ground_truth/lidar_autoencoder_16D.pth'
    
    if os.path.exists(model_path):
        # Load model
        autoencoder = LidarAutoencoder(model_path)
        print(autoencoder)
        print("\nModel info:")
        for key, value in autoencoder.get_info().items():
            print(f"  {key}: {value}")
        
        # Test with random data
        print("\nTesting compression...")
        test_scan = np.random.rand(1080) * 10  # Random lidar scan
        compressed = autoencoder.compress(test_scan)
        reconstructed = autoencoder.decompress(compressed)
        
        print(f"Original shape: {test_scan.shape}")
        print(f"Compressed shape: {compressed.shape}")
        print(f"Reconstructed shape: {reconstructed.shape}")
        print(f"Reconstruction error (MAE): {np.mean(np.abs(test_scan - reconstructed)):.4f}")
    else:
        print(f"Model not found: {model_path}")
        print("Please train the autoencoder first using train_autoencoder.py")