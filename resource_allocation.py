#!/usr/bin/env python3
"""
Objective 6: Resource Allocation Recommendation
Translate damage assessment into actionable relief suggestions.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T

# Set up paths
BASE_DIR = Path(".")
RESULTS_DIR = BASE_DIR / "results"
RELIEF_DIR = RESULTS_DIR / "relief"
RELIEF_DIR.mkdir(parents=True, exist_ok=True)

PREPROCESSED_ROOT = Path("preprocessed")
SAT_OUT_DIR = PREPROCESSED_ROOT / "satellite"
CRD_OUT_DIR = PREPROCESSED_ROOT / "crowd"
MODELS_DIR = Path("models")

DISASTERS = ("earthquake", "flood", "hurricane")
CLASS_NAMES = ("no_damage", "minor_damage", "major_damage", "destroyed")
DAMAGE_WEIGHTS = {"no_damage": 0.0, "minor_damage": 0.3, "major_damage": 0.7, "destroyed": 1.0}


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DamageSeverityMapper:
    """Maps satellite images to damage severity scores using the trained fusion model."""
    
    def __init__(self, device: torch.device):
        self.device = device
        self.feature_extractor, self.fusion_net = self._load_trained_model()
        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def _load_trained_model(self) -> Tuple[nn.Module, nn.Module]:
        """Load the trained fusion model."""
        model_path = MODELS_DIR / "reliability_fusion_model.pth"
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model not found at {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        model_state = checkpoint.get('model', checkpoint)
        
        # Create fusion network
        fusion_net = nn.Sequential(
            nn.Linear(1793, 1024),  # sat(512) + text(768) + img(512) + cred(1)
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 4)
        )
        
        # Load weights with 'net.' prefix handling
        try:
            fusion_net.load_state_dict(model_state)
        except RuntimeError:
            corrected_state = {}
            for key, value in model_state.items():
                if key.startswith('net.'):
                    new_key = key.replace('net.', '')
                    corrected_state[new_key] = value
                else:
                    corrected_state[key] = value
            fusion_net.load_state_dict(corrected_state)
        
        fusion_net = fusion_net.to(self.device)
        
        # Create satellite feature extractor
        feature_extractor = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        feature_extractor.fc = nn.Identity()
        feature_extractor = feature_extractor.to(self.device)
        feature_extractor.eval()
        
        return feature_extractor, fusion_net
    
    def predict_damage_severity(self, image_path: Path) -> Tuple[float, int, float]:
        """
        Predict damage severity for a satellite image.
        
        Returns:
            severity_score: Float between 0-1
            predicted_class: Integer class index
            confidence: Prediction confidence
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Get satellite features
        with torch.no_grad():
            sat_features = self.feature_extractor(image_tensor)
        
        # Load crowd data (simplified - use mean pooling)
        text_features, img_features = self._load_crowd_features()
        
        # Create fusion input
        text_pooled = torch.from_numpy(text_features.mean(axis=0, keepdims=True)).float().to(self.device)
        img_pooled = torch.from_numpy(img_features.mean(axis=0, keepdims=True)).float().to(self.device)
        credibility = torch.ones((1, 1)).float().to(self.device)
        
        combined_features = torch.cat([sat_features, text_pooled, img_pooled, credibility], dim=1)
        
        # Get prediction
        with torch.no_grad():
            logits = self.fusion_net(combined_features)
            probs = torch.softmax(logits, dim=1)
            predicted_class = logits.argmax(dim=1).item()
            confidence = probs.max().item()
        
        # Convert to severity score
        severity_score = DAMAGE_WEIGHTS[CLASS_NAMES[predicted_class]]
        
        return severity_score, predicted_class, confidence
    
    def _load_crowd_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load crowd features for fusion."""
        text_emb_path = CRD_OUT_DIR / "crowd_text_embeddings.npy"
        img_emb_path = CRD_OUT_DIR / "crowd_image_embeddings.npy"
        
        if text_emb_path.exists() and img_emb_path.exists():
            text_features = np.load(text_emb_path)
            img_features = np.load(img_emb_path)

            # Filter by credibility score from index if available
            index_path = CRD_OUT_DIR / "crowd_index.csv"
            if index_path.exists():
                try:
                    import pandas as pd  # lazy import
                    df = pd.read_csv(index_path)
                    if "credibility" in df.columns:
                        cred = df["credibility"].astype(float).fillna(-1.0).values
                        mask = cred >= 0.6
                        if mask.any():
                            text_features = text_features[mask[: len(text_features)]]
                            img_features = img_features[mask[: len(img_features)]]
                except Exception:
                    pass

            # Use first few samples after filtering to keep runtime bounded here
            text_features = text_features[:5] if len(text_features) > 5 else text_features
            img_features = img_features[:5] if len(img_features) > 5 else img_features
        else:
            # Raise error if real data is missing
            raise FileNotFoundError(f"Required crowd data files not found: {text_emb_path}, {img_emb_path}")
        
        return text_features, img_features


class PopulationDensitySimulator:
    """Simulates population density data (in place of WorldPop/OpenStreetMap)."""
    
    def __init__(self, width: int = 1000, height: int = 1000):
        self.width = width
        self.height = height
    
    def generate_population_density(self, disaster_type: str, num_regions: int = 50) -> np.ndarray:
        """
        Generate realistic population density map.
        
        Args:
            disaster_type: Type of disaster affecting population distribution
            num_regions: Number of population centers
            
        Returns:
            Population density map as numpy array
        """
        # Create base density map
        density_map = np.zeros((self.height, self.width), dtype=np.float32)
        
        # Generate population centers with different patterns based on disaster type
        if disaster_type == "earthquake":
            # Earthquakes affect urban areas more - concentrated centers
            centers = self._generate_urban_centers(num_regions)
        elif disaster_type == "flood":
            # Floods affect low-lying areas - follow river patterns
            centers = self._generate_river_centers(num_regions)
        else:  # hurricane
            # Hurricanes affect coastal areas - coastal distribution
            centers = self._generate_coastal_centers(num_regions)
        
        # Add population density around centers
        for center_x, center_y, intensity in centers:
            # Create Gaussian distribution around center
            y, x = np.ogrid[:self.height, :self.width]
            dist_sq = (x - center_x)**2 + (y - center_y)**2
            sigma = random.uniform(30, 80)  # Vary spread
            gaussian = intensity * np.exp(-dist_sq / (2 * sigma**2))
            density_map += gaussian
        
        # Normalize to [0, 1] range
        density_map = density_map / (density_map.max() + 1e-8)
        
        return density_map
    
    def _generate_urban_centers(self, num_centers: int) -> List[Tuple[int, int, float]]:
        """Generate urban population centers (concentrated)."""
        centers = []
        for _ in range(num_centers):
            x = random.randint(100, self.width - 100)
            y = random.randint(100, self.height - 100)
            intensity = random.uniform(0.5, 1.0)
            centers.append((x, y, intensity))
        return centers
    
    def _generate_river_centers(self, num_centers: int) -> List[Tuple[int, int, float]]:
        """Generate population centers along river patterns."""
        centers = []
        # Create main river
        river_x = np.linspace(50, self.width - 50, 20)
        river_y = 200 + 100 * np.sin(river_x / 100) + np.random.normal(0, 20, len(river_x))
        
        for i, (x, y) in enumerate(zip(river_x, river_y)):
            if 0 <= x < self.width and 0 <= y < self.height:
                intensity = random.uniform(0.3, 0.8)
                centers.append((int(x), int(y), intensity))
        
        # Add tributaries
        for _ in range(num_centers - len(centers)):
            x = random.randint(50, self.width - 50)
            y = random.randint(50, self.height - 50)
            intensity = random.uniform(0.2, 0.6)
            centers.append((x, y, intensity))
        
        return centers
    
    def _generate_coastal_centers(self, num_centers: int) -> List[Tuple[int, int, float]]:
        """Generate population centers along coastlines."""
        centers = []
        # Create coastline
        coast_x = np.linspace(0, self.width, 30)
        coast_y = self.height - 100 + 50 * np.sin(coast_x / 80) + np.random.normal(0, 15, len(coast_x))
        
        for i, (x, y) in enumerate(zip(coast_x, coast_y)):
            if 0 <= x < self.width and 0 <= y < self.height:
                intensity = random.uniform(0.4, 0.9)
                centers.append((int(x), int(y), intensity))
        
        # Add inland centers
        for _ in range(num_centers - len(centers)):
            x = random.randint(50, self.width - 50)
            y = random.randint(50, self.height - 200)  # Avoid coast
            intensity = random.uniform(0.2, 0.7)
            centers.append((x, y, intensity))
        
        return centers


class ReliefPriorityCalculator:
    """Calculates relief priority scores and generates recommendations."""
    
    def __init__(self, damage_mapper: DamageSeverityMapper, pop_simulator: PopulationDensitySimulator):
        self.damage_mapper = damage_mapper
        self.pop_simulator = pop_simulator
    
    def calculate_priority_scores(self, disaster_type: str, satellite_images: List[Path]) -> Dict:
        """
        Calculate priority scores for relief allocation.
        
        Args:
            disaster_type: Type of disaster
            satellite_images: List of satellite image paths
            
        Returns:
            Dictionary containing priority data
        """
        # Generate population density map
        pop_density = self.pop_simulator.generate_population_density(disaster_type)
        
        # Process satellite images
        damage_scores = []
        confidence_scores = []
        image_regions = []
        
        for i, img_path in enumerate(satellite_images):
            try:
                severity, pred_class, confidence = self.damage_mapper.predict_damage_severity(img_path)
                damage_scores.append(severity)
                confidence_scores.append(confidence)
                
                # Create region coordinates (simulate geographic distribution)
                region_x = random.randint(50, pop_density.shape[1] - 50)
                region_y = random.randint(50, pop_density.shape[0] - 50)
                image_regions.append((region_x, region_y, severity, confidence))
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
        
        # Calculate priority scores
        priority_map = np.zeros_like(pop_density)
        region_data = []
        
        for region_x, region_y, severity, confidence in image_regions:
            # Get population density at region
            pop_density_val = pop_density[region_y, region_x]
            
            # Calculate priority score: damage × population × confidence
            priority_score = severity * pop_density_val * confidence
            
            # Add to priority map (Gaussian spread around region)
            y, x = np.ogrid[:pop_density.shape[0], :pop_density.shape[1]]
            dist_sq = (x - region_x)**2 + (y - region_y)**2
            sigma = 50  # Spread of influence
            gaussian = priority_score * np.exp(-dist_sq / (2 * sigma**2))
            priority_map += gaussian
            
            region_data.append({
                'x': region_x,
                'y': region_y,
                'damage_severity': severity,
                'population_density': pop_density_val,
                'confidence': confidence,
                'priority_score': priority_score,
                'damage_class': CLASS_NAMES[pred_class] if 'pred_class' in locals() else 'unknown'
            })
        
        # Normalize priority map
        priority_map = priority_map / (priority_map.max() + 1e-8)
        
        return {
            'priority_map': priority_map,
            'population_density': pop_density,
            'damage_scores': damage_scores,
            'confidence_scores': confidence_scores,
            'region_data': region_data,
            'disaster_type': disaster_type
        }
    
    def generate_relief_recommendations(self, priority_data: Dict) -> List[Dict]:
        """Generate actionable relief recommendations."""
        region_data = priority_data['region_data']
        
        # Sort regions by priority score
        sorted_regions = sorted(region_data, key=lambda x: x['priority_score'], reverse=True)
        
        recommendations = []
        resource_types = [
            "Emergency Medical Teams", "Food & Water Supplies", "Shelter Materials",
            "Search & Rescue Teams", "Communication Equipment", "Heavy Machinery",
            "Medical Supplies", "Power Generators", "Transportation Vehicles"
        ]
        
        for i, region in enumerate(sorted_regions[:10]):  # Top 10 priority regions
            # Determine resource needs based on damage severity
            if region['damage_severity'] > 0.7:
                resources = random.sample(resource_types, 4)  # High damage = more resources
                urgency = "CRITICAL"
            elif region['damage_severity'] > 0.3:
                resources = random.sample(resource_types, 3)
                urgency = "HIGH"
            else:
                resources = random.sample(resource_types, 2)
                urgency = "MEDIUM"
            
            recommendations.append({
                'region_id': i + 1,
                'coordinates': (region['x'], region['y']),
                'priority_score': region['priority_score'],
                'damage_severity': region['damage_severity'],
                'population_density': region['population_density'],
                'urgency_level': urgency,
                'recommended_resources': resources,
                'estimated_people_affected': int(region['population_density'] * 1000),
                'confidence': region['confidence']
            })
        
        return recommendations


def create_relief_priority_visualization(priority_data: Dict, recommendations: List[Dict], 
                                       output_path: Path) -> None:
    """Create comprehensive relief priority visualization."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f'Resource Allocation Recommendations - {priority_data["disaster_type"].title()}', 
                fontsize=16, fontweight='bold')
    
    # Plot 1: Population Density
    im1 = axes[0, 0].imshow(priority_data['population_density'], cmap='Blues', alpha=0.8)
    axes[0, 0].set_title('Population Density Map')
    axes[0, 0].set_xlabel('Longitude')
    axes[0, 0].set_ylabel('Latitude')
    plt.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04)
    
    # Plot 2: Damage Severity
    damage_map = np.zeros_like(priority_data['population_density'])
    for region in priority_data['region_data']:
        x, y = region['x'], region['y']
        damage_map[y-10:y+10, x-10:x+10] = region['damage_severity']
    
    im2 = axes[0, 1].imshow(damage_map, cmap='Reds', alpha=0.8)
    axes[0, 1].set_title('Damage Severity Map')
    axes[0, 1].set_xlabel('Longitude')
    axes[0, 1].set_ylabel('Latitude')
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)
    
    # Plot 3: Priority Map
    im3 = axes[0, 2].imshow(priority_data['priority_map'], cmap='hot', alpha=0.8)
    axes[0, 2].set_title('Relief Priority Map\n(Damage × Population)')
    axes[0, 2].set_xlabel('Longitude')
    axes[0, 2].set_ylabel('Latitude')
    plt.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.04)
    
    # Plot 4: Top Priority Regions
    top_regions = recommendations[:5]
    region_ids = [f"Region {r['region_id']}" for r in top_regions]
    priority_scores = [r['priority_score'] for r in top_regions]
    colors = ['red' if r['urgency_level'] == 'CRITICAL' else 
              'orange' if r['urgency_level'] == 'HIGH' else 'yellow' 
              for r in top_regions]
    
    bars = axes[1, 0].bar(region_ids, priority_scores, color=colors, alpha=0.7)
    axes[1, 0].set_title('Top Priority Regions')
    axes[1, 0].set_ylabel('Priority Score')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, score in zip(bars, priority_scores):
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{score:.3f}', ha='center', va='bottom')
    
    # Plot 5: Resource Distribution
    resource_counts = {}
    for rec in recommendations:
        for resource in rec['recommended_resources']:
            resource_counts[resource] = resource_counts.get(resource, 0) + 1
    
    if resource_counts:
        resources = list(resource_counts.keys())
        counts = list(resource_counts.values())
        axes[1, 1].barh(resources, counts, color='skyblue', alpha=0.7)
        axes[1, 1].set_title('Resource Distribution')
        axes[1, 1].set_xlabel('Number of Regions')
    
    # Plot 6: Urgency Levels
    urgency_counts = {}
    for rec in recommendations:
        urgency = rec['urgency_level']
        urgency_counts[urgency] = urgency_counts.get(urgency, 0) + 1
    
    urgency_colors = {'CRITICAL': 'red', 'HIGH': 'orange', 'MEDIUM': 'yellow'}
    urgencies = list(urgency_counts.keys())
    counts = list(urgency_counts.values())
    colors = [urgency_colors.get(u, 'gray') for u in urgencies]
    
    axes[1, 2].pie(counts, labels=urgencies, colors=colors, autopct='%1.1f%%', startangle=90)
    axes[1, 2].set_title('Urgency Level Distribution')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_relief_priority_map(disaster_type: str, num_samples: int = 10) -> None:
    """Generate relief priority map for a specific disaster type."""
    print(f"Generating relief priority map for {disaster_type}...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize components
    damage_mapper = DamageSeverityMapper(device)
    pop_simulator = PopulationDensitySimulator()
    priority_calculator = ReliefPriorityCalculator(damage_mapper, pop_simulator)
    
    # Load satellite images
    sat_dir = SAT_OUT_DIR / disaster_type
    if not sat_dir.exists():
        print(f"No satellite data found for {disaster_type}")
        return
    
    # Get all available satellite images or limit by num_samples
    all_images = list(sat_dir.glob("*_diff.png"))
    if num_samples == -1:
        satellite_images = all_images  # Use all available images
    else:
        satellite_images = all_images[:num_samples]
    
    if not satellite_images:
        print(f"No satellite images found for {disaster_type}")
        return
    
    print(f"Processing {len(satellite_images)} satellite images...")
    
    # Calculate priority scores
    priority_data = priority_calculator.calculate_priority_scores(disaster_type, satellite_images)
    
    # Generate recommendations
    recommendations = priority_calculator.generate_relief_recommendations(priority_data)
    
    # Create visualization
    output_path = RELIEF_DIR / f"relief_priority_map_{disaster_type}.png"
    create_relief_priority_visualization(priority_data, recommendations, output_path)
    
    # Save recommendations as JSON (convert numpy types to Python types)
    def convert_numpy_types(obj):
        if isinstance(obj, np.float32):
            return float(obj)
        elif isinstance(obj, np.int64):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        return obj
    
    recommendations_serializable = convert_numpy_types(recommendations)
    rec_path = RELIEF_DIR / f"relief_recommendations_{disaster_type}.json"
    with open(rec_path, 'w') as f:
        json.dump(recommendations_serializable, f, indent=2)
    
    print(f"Saved relief priority map: {output_path}")
    print(f"Saved recommendations: {rec_path}")
    print(f"Generated {len(recommendations)} relief recommendations")


def main():
    """Main function to generate relief priority maps."""
    parser = argparse.ArgumentParser(description="Generate relief priority maps and recommendations")
    parser.add_argument("--disasters", nargs="+", default=list(DISASTERS), 
                       help="Disaster types to analyze")
    parser.add_argument("--num_samples", type=int, default=-1, 
                       help="Number of satellite samples to process (-1 for all available)")
    parser.add_argument("--seed", type=int, default=42, 
                       help="Random seed")
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    print("=" * 60)
    print("RESOURCE ALLOCATION RECOMMENDATION SYSTEM")
    print("=" * 60)
    
    for disaster_type in args.disasters:
        try:
            generate_relief_priority_map(disaster_type, args.num_samples)
        except Exception as e:
            print(f"Error processing {disaster_type}: {e}")
            continue
    
    print("\n" + "=" * 60)
    print("RELIEF PRIORITY ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {RELIEF_DIR}")


if __name__ == "__main__":
    main()
