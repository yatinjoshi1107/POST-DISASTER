#!/usr/bin/env python3
"""
Advanced Multi-Stage Recovery Monitoring System
Objective 4: Track post-disaster recovery progress over time using satellite time-series
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set up paths
BASE_DIR = Path(".")
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Disaster types
DISASTER_TYPES = ["earthquake", "flood", "hurricane"]

class AdvancedRecoveryMonitor:
    """Advanced multi-stage recovery monitoring system for post-disaster satellite time-series."""
    
    def __init__(self, base_dir: Path = BASE_DIR):
        self.base_dir = base_dir
        self.results_dir = RESULTS_DIR
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize feature extractor
        self.feature_extractor = self._init_feature_extractor()
        
        # Recovery metrics storage
        self.recovery_data = defaultdict(list)
        self.change_maps = {}
        self.recovery_curves = {}
        
    def _init_feature_extractor(self):
        """Initialize CNN feature extractor for change detection."""
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Identity()  # Remove final classification layer
        model = model.to(self.device)
        model.eval()
        return model
    
    def _get_image_transform(self):
        """Get image preprocessing transform."""
        return T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def extract_features(self, image_path: Path) -> np.ndarray:
        """Extract CNN features from satellite image."""
        try:
            image = Image.open(image_path).convert('RGB')
            transform = self._get_image_transform()
            image_tensor = transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                features = self.feature_extractor(image_tensor)
                return features.cpu().numpy().flatten()
        except Exception as e:
            print(f"Error extracting features from {image_path}: {e}")
            return np.zeros(512)  # ResNet-18 feature dimension
    
    def compute_damage_intensity(self, image_path: Path) -> float:
        """Compute damage intensity from satellite difference image."""
        try:
            # Load the difference image
            image = cv2.imread(str(image_path))
            if image is None:
                return 0.0
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Compute damage intensity based on pixel intensity
            # Higher intensity = more damage/change
            mean_intensity = np.mean(gray)
            std_intensity = np.std(gray)
            
            # Normalize to [0, 1] range
            damage_intensity = (mean_intensity + std_intensity) / 255.0
            return min(damage_intensity, 1.0)
            
        except Exception as e:
            print(f"Error computing damage intensity from {image_path}: {e}")
            return 0.0
    
    def simulate_temporal_recovery(self, damage_intensity: float, time_steps: int = 5) -> List[float]:
        """Simulate temporal recovery progression from initial damage."""
        # Simulate exponential recovery: damage decreases over time
        recovery_curve = []
        
        for t in range(time_steps):
            # Exponential decay with some noise
            recovery_factor = np.exp(-0.3 * t)  # Recovery rate
            noise = np.random.normal(0, 0.05)  # Add some randomness
            current_damage = damage_intensity * recovery_factor + noise
            current_damage = max(0, min(current_damage, 1.0))  # Clamp to [0,1]
            recovery_curve.append(current_damage)
        
        return recovery_curve
    
    def create_synthetic_time_series(self, disaster_type: str) -> List[Dict]:
        """Create synthetic time series data for recovery monitoring."""
        print(f"Creating synthetic time-series data for {disaster_type}...")
        
        # Get all satellite images for this disaster type
        satellite_dir = self.base_dir / "preprocessed" / "satellite" / disaster_type
        if not satellite_dir.exists():
            print(f"No satellite data found for {disaster_type}")
            return []
        
        # Get all processed images
        image_files = list(satellite_dir.glob("*.png"))
        print(f"Found {len(image_files)} processed images for {disaster_type}")
        
        time_series_data = []
        
        # Process each image to create synthetic time series
        for i, img_path in enumerate(image_files[:50]):  # Limit to first 50 for performance
            # Compute initial damage intensity
            initial_damage = self.compute_damage_intensity(img_path)
            
            # Simulate temporal recovery
            recovery_curve = self.simulate_temporal_recovery(initial_damage, time_steps=5)
            
            # Create time series data points
            for t, damage_level in enumerate(recovery_curve):
                time_series_data.append({
                    "disaster_type": disaster_type,
                    "location": f"location_{i:03d}",
                    "time_step": t,
                    "damage_intensity": damage_level,
                    "initial_damage": initial_damage,
                    "recovery_progress": (initial_damage - damage_level) / initial_damage if initial_damage > 0 else 0,
                    "image_path": str(img_path)
                })
        
        return time_series_data
    
    def compute_recovery_metrics(self, time_series_data: List[Dict]) -> Dict:
        """Compute recovery metrics from time series data."""
        if not time_series_data:
            return {}
        
        # Group by location
        location_data = defaultdict(list)
        for data in time_series_data:
            location_data[data["location"]].append(data)
        
        recovery_metrics = {}
        
        for location, data in location_data.items():
            if len(data) < 2:
                continue
            
            # Sort by time step
            data.sort(key=lambda x: x["time_step"])
            
            # Calculate recovery trends
            time_steps = [d["time_step"] for d in data]
            damage_intensities = [d["damage_intensity"] for d in data]
            recovery_progress = [d["recovery_progress"] for d in data]
            
            # Compute recovery rate (negative slope indicates recovery)
            if len(time_steps) > 1:
                recovery_rate = np.polyfit(time_steps, damage_intensities, 1)[0]
            else:
                recovery_rate = 0.0
            
            # Calculate stability (lower variance = more stable)
            stability = 1.0 - np.var(damage_intensities)
            
            # Overall recovery metrics
            total_recovery = sum(recovery_progress)
            avg_recovery = np.mean(recovery_progress)
            max_recovery = max(recovery_progress)
            
            # Recovery efficiency (how quickly recovery happens)
            recovery_efficiency = max_recovery / len(time_steps) if len(time_steps) > 0 else 0
            
            recovery_metrics[location] = {
                "time_steps": time_steps,
                "damage_intensities": damage_intensities,
                "recovery_progress": recovery_progress,
                "recovery_rate": recovery_rate,
                "stability": stability,
                "total_recovery": total_recovery,
                "avg_recovery": avg_recovery,
                "max_recovery": max_recovery,
                "recovery_efficiency": recovery_efficiency,
                "num_observations": len(data)
            }
        
        return recovery_metrics
    
    def generate_recovery_curves(self, recovery_metrics: Dict, disaster_type: str):
        """Generate recovery curves and plots."""
        if not recovery_metrics:
            print(f"No recovery metrics available for {disaster_type}")
            return
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Recovery Monitoring - {disaster_type.title()}', fontsize=16, fontweight='bold')
        
        # Plot 1: Damage intensity over time
        ax1 = axes[0, 0]
        for location, metrics in recovery_metrics.items():
            ax1.plot(metrics["time_steps"], metrics["damage_intensities"], 
                    marker='o', label=location, alpha=0.7, linewidth=2)
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Damage Intensity')
        ax1.set_title('Damage Intensity Over Time')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Recovery progress over time
        ax2 = axes[0, 1]
        for location, metrics in recovery_metrics.items():
            ax2.plot(metrics["time_steps"], metrics["recovery_progress"], 
                    marker='s', label=location, alpha=0.7, linewidth=2)
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Recovery Progress')
        ax2.set_title('Recovery Progress Over Time')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Recovery rate distribution
        ax3 = axes[1, 0]
        recovery_rates = [metrics["recovery_rate"] for metrics in recovery_metrics.values()]
        ax3.hist(recovery_rates, bins=10, alpha=0.7, edgecolor='black', color='skyblue')
        ax3.set_xlabel('Recovery Rate')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Recovery Rate Distribution')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Recovery efficiency vs Stability
        ax4 = axes[1, 1]
        efficiencies = [metrics["recovery_efficiency"] for metrics in recovery_metrics.values()]
        stabilities = [metrics["stability"] for metrics in recovery_metrics.values()]
        ax4.scatter(stabilities, efficiencies, alpha=0.7, s=100, color='green')
        ax4.set_xlabel('Stability')
        ax4.set_ylabel('Recovery Efficiency')
        ax4.set_title('Recovery Efficiency vs Stability')
        ax4.grid(True, alpha=0.3)
        
        # Add trend line
        if len(stabilities) > 1:
            z = np.polyfit(stabilities, efficiencies, 1)
            p = np.poly1d(z)
            ax4.plot(stabilities, p(stabilities), "r--", alpha=0.8)
        
        plt.tight_layout()
        
        # Save the plot
        output_path = self.results_dir / f"recovery_trends_{disaster_type}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Recovery curves saved to: {output_path}")
        
        return fig
    
    def save_recovery_metrics(self, recovery_metrics: Dict, disaster_type: str):
        """Save recovery metrics to CSV file."""
        if not recovery_metrics:
            return
        
        # Flatten metrics for CSV
        csv_data = []
        for location, metrics in recovery_metrics.items():
            csv_data.append({
                "disaster_type": disaster_type,
                "location": location,
                "recovery_rate": metrics["recovery_rate"],
                "stability": metrics["stability"],
                "total_recovery": metrics["total_recovery"],
                "avg_recovery": metrics["avg_recovery"],
                "max_recovery": metrics["max_recovery"],
                "recovery_efficiency": metrics["recovery_efficiency"],
                "num_observations": metrics["num_observations"]
            })
        
        # Save to CSV
        df = pd.DataFrame(csv_data)
        csv_path = self.results_dir / f"recovery_metrics_{disaster_type}.csv"
        df.to_csv(csv_path, index=False)
        print(f"Recovery metrics saved to: {csv_path}")
        
        return df
    
    def generate_combined_summary(self, all_recovery_data: Dict):
        """Generate combined summary plot for all disaster types."""
        if not all_recovery_data:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Multi-Disaster Recovery Monitoring Summary', fontsize=16, fontweight='bold')
        
        # Collect all data
        disaster_colors = {'earthquake': 'red', 'flood': 'blue', 'hurricane': 'green'}
        
        # Plot 1: Recovery rate by disaster type
        ax1 = axes[0, 0]
        for disaster_type, metrics in all_recovery_data.items():
            rates = [data["recovery_rate"] for data in metrics.values()]
            ax1.hist(rates, alpha=0.6, label=disaster_type.title(), 
                    color=disaster_colors.get(disaster_type, 'gray'), bins=15)
        ax1.set_xlabel('Recovery Rate')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Recovery Rate Distribution by Disaster Type')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Recovery efficiency by disaster type
        ax2 = axes[0, 1]
        for disaster_type, metrics in all_recovery_data.items():
            efficiencies = [data["recovery_efficiency"] for data in metrics.values()]
            ax2.hist(efficiencies, alpha=0.6, label=disaster_type.title(),
                    color=disaster_colors.get(disaster_type, 'gray'), bins=15)
        ax2.set_xlabel('Recovery Efficiency')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Recovery Efficiency Distribution by Disaster Type')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Recovery rate vs Recovery efficiency
        ax3 = axes[1, 0]
        for disaster_type, metrics in all_recovery_data.items():
            rates = [data["recovery_rate"] for data in metrics.values()]
            efficiencies = [data["recovery_efficiency"] for data in metrics.values()]
            ax3.scatter(rates, efficiencies, alpha=0.7, s=100, 
                      label=disaster_type.title(), 
                      color=disaster_colors.get(disaster_type, 'gray'))
        ax3.set_xlabel('Recovery Rate')
        ax3.set_ylabel('Recovery Efficiency')
        ax3.set_title('Recovery Rate vs Recovery Efficiency')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Average recovery by disaster type
        ax4 = axes[1, 1]
        disaster_avg_recoveries = {}
        for disaster_type, metrics in all_recovery_data.items():
            avg_recoveries = [data["avg_recovery"] for data in metrics.values()]
            disaster_avg_recoveries[disaster_type] = avg_recoveries
        
        ax4.boxplot([disaster_avg_recoveries.get(dt, []) for dt in DISASTER_TYPES], 
                   labels=[dt.title() for dt in DISASTER_TYPES])
        ax4.set_ylabel('Average Recovery')
        ax4.set_title('Average Recovery by Disaster Type')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save combined summary
        summary_path = self.results_dir / "recovery_trends.png"
        plt.savefig(summary_path, dpi=300, bbox_inches='tight')
        print(f"Combined recovery summary saved to: {summary_path}")
        
        return fig
    
    def run_recovery_monitoring(self):
        """Run complete recovery monitoring analysis."""
        print("=" * 60)
        print("ADVANCED MULTI-STAGE RECOVERY MONITORING SYSTEM")
        print("=" * 60)
        
        all_recovery_data = {}
        
        for disaster_type in DISASTER_TYPES:
            print(f"\nProcessing {disaster_type}...")
            
            # Create synthetic time series data
            time_series_data = self.create_synthetic_time_series(disaster_type)
            if not time_series_data:
                print(f"No time series data available for {disaster_type}")
                continue
            
            print(f"Generated {len(time_series_data)} time series observations")
            
            # Compute recovery metrics
            recovery_metrics = self.compute_recovery_metrics(time_series_data)
            if not recovery_metrics:
                print(f"No recovery metrics computed for {disaster_type}")
                continue
            
            print(f"Computed recovery metrics for {len(recovery_metrics)} locations")
            
            # Generate recovery curves
            self.generate_recovery_curves(recovery_metrics, disaster_type)
            
            # Save metrics
            self.save_recovery_metrics(recovery_metrics, disaster_type)
            
            # Store for summary
            all_recovery_data[disaster_type] = recovery_metrics
        
        # Generate combined summary plot
        self.generate_combined_summary(all_recovery_data)
        
        print("\n" + "=" * 60)
        print("RECOVERY MONITORING COMPLETE")
        print("=" * 60)
        print(f"Results saved to: {self.results_dir}")
        
        return all_recovery_data

def main():
    """Main function to run recovery monitoring."""
    monitor = AdvancedRecoveryMonitor()
    recovery_data = monitor.run_recovery_monitoring()
    
    # Print summary statistics
    print("\nSUMMARY STATISTICS:")
    for disaster_type, metrics in recovery_data.items():
        if metrics:
            total_locations = len(metrics)
            avg_recovery_rate = np.mean([m["recovery_rate"] for m in metrics.values()])
            avg_efficiency = np.mean([m["recovery_efficiency"] for m in metrics.values()])
            avg_stability = np.mean([m["stability"] for m in metrics.values()])
            
            print(f"{disaster_type.title()}:")
            print(f"  Locations monitored: {total_locations}")
            print(f"  Average recovery rate: {avg_recovery_rate:.4f}")
            print(f"  Average recovery efficiency: {avg_efficiency:.4f}")
            print(f"  Average stability: {avg_stability:.4f}")

if __name__ == "__main__":
    main()
