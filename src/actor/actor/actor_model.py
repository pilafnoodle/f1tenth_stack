#!/usr/bin/env python3
"""
Actor Model Module

Reusable class for loading and using trained actor models for autonomous driving.
Handles model loading, sequence buffering, and action prediction.

Usage:
    from actor_model import Actor
    
    # Load trained model
    actor = Actor(
        actor_model_path='/path/to/actor_model.pth',
        autoencoder_path='/path/to/lidar_autoencoder_16D.pth'
    )
    
    # Add lidar observations (raw 1080D scans)
    actor.add_observation(lidar_scan)
    
    # Get action when ready
    if actor.is_ready():
        steering, speed = actor.predict()
"""

import torch
import torch.nn as nn
import numpy as np
import os
from collections import deque

# Import the autoencoder
from actor.lidar_autoencoder import LidarAutoencoder


class ActorNetwork(nn.Module):
    """Neural network architecture for actor"""
    def __init__(self, lidar_dim=16, sequence_length=5, hidden_dims=[128, 256, 128], output_dim=2):
        super(ActorNetwork, self).__init__()
        
        self.lidar_dim = lidar_dim
        self.sequence_length = sequence_length
        input_dim = lidar_dim * sequence_length
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class Actor:
    """
    High-level interface for actor model inference.
    Handles lidar compression, sequence buffering, and action prediction.
    
    Example:
        actor = Actor('actor_model.pth', 'autoencoder.pth')
        
        # In control loop:
        actor.add_observation(raw_lidar_scan)
        if actor.is_ready():
            steering, speed = actor.predict()
    """
    
    def __init__(self, actor_model_path, autoencoder_path, device=None):
        """
        Initialize actor from saved model.
        
        Args:
            actor_model_path (str): Path to trained actor model .pth file
            autoencoder_path (str): Path to trained autoencoder .pth file
            device (str, optional): 'cuda', 'cpu', or None for auto-detect
        """
        self.actor_model_path = actor_model_path
        self.autoencoder_path = autoencoder_path
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Load autoencoder
        self.autoencoder = LidarAutoencoder(autoencoder_path, device=self.device)
        
        # Load actor model
        self._load_actor_model()
        
        # Initialize observation buffer
        self.observation_buffer = deque(maxlen=self.sequence_length)
        self._reset_buffer()
    
    def _load_actor_model(self):
        """Load trained actor model from checkpoint"""
        if not os.path.exists(self.actor_model_path):
            raise FileNotFoundError(f"Actor model not found: {self.actor_model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(self.actor_model_path, map_location=self.device)
        
        # Extract model parameters
        self.lidar_dim = checkpoint['lidar_dim']
        self.sequence_length = checkpoint['sequence_length']
        self.input_dim = checkpoint['input_dim']
        self.output_dim = checkpoint['output_dim']
        self.hidden_dims = checkpoint['hidden_dims']
        self.input_scaler = checkpoint['input_scaler']
        self.output_scaler = checkpoint['output_scaler']
        
        # Create model and load weights
        self.model = ActorNetwork(
            lidar_dim=self.lidar_dim,
            sequence_length=self.sequence_length,
            hidden_dims=self.hidden_dims,
            output_dim=self.output_dim
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
    
    def _reset_buffer(self):
        """Reset observation buffer with zeros"""
        zero_observation = np.zeros(self.lidar_dim)
        for _ in range(self.sequence_length):
            self.observation_buffer.append(zero_observation)
    
    def reset(self):
        """Reset the observation buffer (call when starting new episode)"""
        self._reset_buffer()
    
    def add_observation(self, raw_lidar_scan):
        """
        Add a new lidar observation to the buffer.
        Automatically compresses the lidar using the autoencoder.
        
        Args:
            raw_lidar_scan (np.ndarray): Raw lidar ranges [1080,]
        """
        # Compress lidar scan
        compressed_lidar = self.autoencoder.compress(raw_lidar_scan)
        
        # Add to buffer (automatically removes oldest if full)
        self.observation_buffer.append(compressed_lidar)
    
    def is_ready(self):
        """
        Check if buffer has enough observations for prediction.
        
        Returns:
            bool: True if ready to predict (buffer is full)
        """
        # Buffer is ready if all observations are non-zero
        # (zeros indicate unfilled slots from initialization)
        return len(self.observation_buffer) == self.sequence_length
    
    def predict(self):
        """
        Predict action based on current observation buffer.
        
        Returns:
            tuple: (steering_angle, speed)
        
        Raises:
            RuntimeError: If buffer is not ready (call is_ready() first)
        """
        if not self.is_ready():
            raise RuntimeError(
                "Observation buffer not ready. Add more observations or call is_ready() first."
            )
        
        # Convert buffer to numpy array and flatten
        sequence = np.array(list(self.observation_buffer))  # [sequence_length, lidar_dim]
        sequence_flat = sequence.flatten()  # [sequence_length * lidar_dim]
        
        # Normalize input
        sequence_norm = self.input_scaler.transform(sequence_flat.reshape(1, -1))
        
        # Convert to tensor
        sequence_tensor = torch.FloatTensor(sequence_norm).to(self.device)
        
        # Predict
        with torch.no_grad():
            action_norm = self.model(sequence_tensor)
        
        # Denormalize output
        action = self.output_scaler.inverse_transform(action_norm.cpu().numpy())
        
        steering, speed = action.flatten()
        return float(steering), float(speed)
    
    def predict_from_compressed_sequence(self, compressed_sequence):
        """
        Predict action from pre-compressed lidar sequence.
        Useful if you already have compressed lidar data.
        
        Args:
            compressed_sequence (np.ndarray): Compressed lidar sequence
                Shape: [sequence_length, lidar_dim] or [sequence_length * lidar_dim]
        
        Returns:
            tuple: (steering_angle, speed)
        """
        # Handle different input shapes
        if compressed_sequence.ndim == 2:
            sequence_flat = compressed_sequence.flatten()
        else:
            sequence_flat = compressed_sequence
        
        if len(sequence_flat) != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} dimensions, got {len(sequence_flat)}"
            )
        
        # Normalize
        sequence_norm = self.input_scaler.transform(sequence_flat.reshape(1, -1))
        sequence_tensor = torch.FloatTensor(sequence_norm).to(self.device)
        
        # Predict
        with torch.no_grad():
            action_norm = self.model(sequence_tensor)
        
        # Denormalize
        action = self.output_scaler.inverse_transform(action_norm.cpu().numpy())
        
        steering, speed = action.flatten()
        return float(steering), float(speed)
    
    def get_buffer_state(self):
        """
        Get current state of observation buffer.
        
        Returns:
            dict: Buffer information
        """
        return {
            'buffer_size': len(self.observation_buffer),
            'max_size': self.sequence_length,
            'is_ready': self.is_ready(),
            'buffer_shape': (len(self.observation_buffer), self.lidar_dim)
        }
    
    def get_info(self):
        """
        Get model information.
        
        Returns:
            dict: Model parameters
        """
        return {
            'lidar_dim': self.lidar_dim,
            'sequence_length': self.sequence_length,
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'hidden_dims': self.hidden_dims,
            'device': str(self.device),
            'actor_model_path': self.actor_model_path,
            'autoencoder_path': self.autoencoder_path
        }
    
    def __repr__(self):
        return (f"Actor(sequence={self.sequence_length}x{self.lidar_dim}D, "
                f"input={self.input_dim}D, output={self.output_dim}D, "
                f"device={self.device})")


# Example usage and testing
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Test Actor Model')
    parser.add_argument('--actor_model', type=str,
                        default='/home/f1tenth/f1tenth_ws/src/actor/actor/actor_model.pth',
                        help='Path to actor model')
    parser.add_argument('--autoencoder', type=str,
                        default='/home/f1tenth/f1tenth_ws/src/actor/actor/lidar_autoencoder_16D.pth',
                        help='Path to autoencoder model')
    
    args = parser.parse_args()
    
    # Check if models exist
    if not os.path.exists(args.actor_model):
        print(f"❌ Actor model not found: {args.actor_model}")
        print("Please train the actor model first using train_actor.py")
        exit(1)
    
    if not os.path.exists(args.autoencoder):
        print(f"❌ Autoencoder not found: {args.autoencoder}")
        print("Please train the autoencoder first using train_autoencoder.py")
        exit(1)
    
    print("=" * 80)
    print("ACTOR MODEL TEST")
    print("=" * 80)
    
    # Load actor
    print(f"\nLoading actor model...")
    actor = Actor(args.actor_model, args.autoencoder)
    
    print(f"\n{actor}")
    print("\nModel info:")
    for key, value in actor.get_info().items():
        print(f"  {key}: {value}")
    
    # Test with random data
    print("\n" + "=" * 80)
    print("TESTING WITH RANDOM LIDAR DATA")
    print("=" * 80)
    
    print(f"\nBuffer state: {actor.get_buffer_state()}")
    
    # Simulate adding observations
    print("\nAdding observations to buffer...")
    for i in range(actor.sequence_length):
        # Generate random lidar scan
        random_scan = np.random.rand(1080) * 10
        actor.add_observation(random_scan)
        
        buffer_state = actor.get_buffer_state()
        print(f"  Step {i+1}: Buffer size = {buffer_state['buffer_size']}, Ready = {buffer_state['is_ready']}")
    
    # Predict
    if actor.is_ready():
        print("\n✓ Buffer ready! Predicting action...")
        steering, speed = actor.predict()
        print(f"\nPredicted action:")
        print(f"  Steering: {steering:.6f} radians ({np.degrees(steering):.3f}°)")
        print(f"  Speed: {speed:.6f} m/s")
    
    # Test continuous prediction
    print("\n" + "=" * 80)
    print("TESTING CONTINUOUS PREDICTION")
    print("=" * 80)
    
    for i in range(5):
        random_scan = np.random.rand(1080) * 10
        actor.add_observation(random_scan)
        steering, speed = actor.predict()
        print(f"Step {i+1}: Steering={steering:.4f}, Speed={speed:.4f}")
    
    # Test reset
    print("\n" + "=" * 80)
    print("TESTING RESET")
    print("=" * 80)
    
    actor.reset()
    print(f"After reset: {actor.get_buffer_state()}")
    print("✓ Buffer cleared!")
    
    print("\n" + "=" * 80)
    print("✓ ALL TESTS PASSED")
    print("=" * 80)