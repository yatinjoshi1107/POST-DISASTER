#!/usr/bin/env python3
"""
Fusion Model Module
Implements the reliability-aware fusion model for satellite and crowd data.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, Tuple, Optional
import numpy as np
from pathlib import Path

class FusionMLP(nn.Module):
    """Multi-layer perceptron for feature fusion."""
    
    def __init__(self, in_dim: int, num_classes: int = 4, dropout_rate: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class ReliabilityAwareFusion(nn.Module):
    """Reliability-aware fusion model with attention mechanisms."""
    
    def __init__(self, sat_feature_dim: int = 512, text_feature_dim: int = 768, 
                 img_feature_dim: int = 512, num_classes: int = 4):
        super().__init__()
        
        # Feature dimensions
        self.sat_feature_dim = sat_feature_dim
        self.text_feature_dim = text_feature_dim
        self.img_feature_dim = img_feature_dim
        
        # Attention mechanisms
        self.text_attention = nn.MultiheadAttention(text_feature_dim, num_heads=8, batch_first=True)
        self.img_attention = nn.MultiheadAttention(img_feature_dim, num_heads=8, batch_first=True)
        
        # Fusion layers
        total_dim = sat_feature_dim + text_feature_dim + img_feature_dim + 1  # +1 for credibility
        self.fusion_net = nn.Sequential(
            nn.Linear(total_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
        # Layer for generating attention weights
        self.attention_proj = nn.Linear(text_feature_dim, 1)
    
    def forward(self, sat_features: torch.Tensor, text_features: torch.Tensor, 
                img_features: torch.Tensor, credibility: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass with attention weights.
        
        Returns:
            logits: Model predictions
            attention_info: Dictionary containing attention weights and processed features
        """
        batch_size = sat_features.shape[0]
        
        # Process text with attention
        text_attended, text_attn_weights = self.text_attention(
            text_features.unsqueeze(1), text_features.unsqueeze(1), text_features.unsqueeze(1)
        )
        text_attended = text_attended.squeeze(1)
        
        # Process image with attention
        img_attended, img_attn_weights = self.img_attention(
            img_features.unsqueeze(1), img_features.unsqueeze(1), img_features.unsqueeze(1)
        )
        img_attended = img_attended.squeeze(1)
        
        # Combine features
        combined = torch.cat([sat_features, text_attended, img_attended, credibility], dim=1)
        
        # Final prediction
        logits = self.fusion_net(combined)
        
        # Store attention information
        attention_info = {
            'text_attention_weights': text_attn_weights.squeeze(1).cpu().detach().numpy(),
            'img_attention_weights': img_attn_weights.squeeze(1).cpu().detach().numpy(),
            'text_features': text_attended.cpu().detach().numpy(),
            'img_features': img_attended.cpu().detach().numpy()
        }
        
        return logits, attention_info

class ModelTrainer:
    """Handles model training and validation."""
    
    def __init__(self, model: nn.Module, device: torch.device, learning_rate: float = 1e-3):
        self.model = model
        self.device = device
        self.model.to(device)
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        self.train_losses = []
        self.val_accuracies = []
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            self.optimizer.zero_grad()
            logits = self.model(batch_x)
            loss = self.criterion(logits, batch_y)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> float:
        """Validate the model."""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                logits = self.model(batch_x)
                preds = logits.argmax(dim=1)
                correct += int((preds == batch_y).sum().item())
                total += int(batch_y.numel())
        
        accuracy = correct / max(1, total)
        self.val_accuracies.append(accuracy)
        return accuracy
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              epochs: int = 10, save_path: Optional[Path] = None) -> Dict:
        """Train the model for multiple epochs."""
        best_val_acc = -1.0
        best_state = None
        
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_acc = self.validate(val_loader)
            
            print(f"Epoch {epoch+1}/{epochs}: Train Loss: {train_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {
                    "model": self.model.state_dict(),
                    "val_acc": best_val_acc,
                    "epoch": epoch + 1
                }
        
        # Save best model
        if save_path and best_state:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, save_path)
            print(f"Best model saved to: {save_path}")
        
        return {
            "best_val_acc": best_val_acc,
            "train_losses": self.train_losses,
            "val_accuracies": self.val_accuracies
        }

class ModelLoader:
    """Handles model loading and inference."""
    
    def __init__(self, device: torch.device):
        self.device = device
    
    def load_model(self, model_path: Path, model_type: str = "fusion") -> nn.Module:
        """Load a trained model."""
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        model_state = checkpoint.get('model', checkpoint)
        
        if model_type == "fusion":
            model = FusionMLP(in_dim=1793, num_classes=4)  # sat(512) + text(768) + img(512) + cred(1)
        elif model_type == "reliability_aware":
            model = ReliabilityAwareFusion()
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Load state dict with error handling
        try:
            model.load_state_dict(model_state)
        except RuntimeError as e:
            print(f"Warning: Could not load exact state dict: {e}")
            # Try with corrected keys
            corrected_state = {}
            for key, value in model_state.items():
                if key.startswith('net.'):
                    new_key = key.replace('net.', '')
                    corrected_state[new_key] = value
                else:
                    corrected_state[key] = value
            model.load_state_dict(corrected_state)
        
        model = model.to(self.device)
        model.eval()
        return model
    
    def predict(self, model: nn.Module, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Make predictions with the model."""
        model.eval()
        with torch.no_grad():
            logits = model(features)
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
        
        return preds, probs

def main():
    """Test fusion model components."""
    print("Testing Fusion Model Components...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Test model creation
    model = FusionMLP(in_dim=1793, num_classes=4)
    print(f"Created FusionMLP with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Test reliability-aware model
    rel_model = ReliabilityAwareFusion()
    print(f"Created ReliabilityAwareFusion with {sum(p.numel() for p in rel_model.parameters())} parameters")
    
    # Test trainer
    trainer = ModelTrainer(model, device)
    print("Created ModelTrainer")
    
    # Test loader
    loader = ModelLoader(device)
    print("Created ModelLoader")

if __name__ == "__main__":
    main()


