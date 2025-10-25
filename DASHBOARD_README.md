# Disaster Relief Allocation Dashboard

## Overview
Interactive Streamlit dashboard for visualizing damage assessment, recovery trends, explainability analysis, and relief recommendations.

## Features
- **Damage Assessment**: Real-time damage severity mapping using trained fusion model
- **Population Integration**: Simulated population density data for priority calculation
- **Recovery Monitoring**: Temporal recovery trend analysis
- **Explainable AI**: Grad-CAM and attention visualizations
- **Relief Recommendations**: Actionable resource allocation suggestions

## Installation

1. Install dashboard dependencies:
```bash
pip install -r dashboard_requirements.txt
```

2. Ensure you have generated the required data:
```bash
# Generate relief priority maps and recommendations
python resource_allocation.py --disasters earthquake flood hurricane --num_samples 10

# Generate explainability visualizations
python correct_explainable_fusion.py --disasters earthquake flood hurricane --num_samples 2

# Generate recovery monitoring data
python advanced_recovery_monitoring.py
```

## Running the Dashboard

```bash
streamlit run relief_dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

## Dashboard Sections

### 1. Relief Priority Analysis
- Priority heatmap showing damage × population density
- Resource distribution charts
- Recovery trends analysis

### 2. Relief Recommendations
- Urgency level distribution (Critical/High/Medium)
- Detailed recommendations table with:
  - Priority scores
  - Damage severity
  - Population density
  - Estimated people affected
  - Recommended resources

### 3. Explainability Analysis
- Grad-CAM visualizations showing CNN attention
- Crowd data attention analysis
- Feature contribution summaries

### 4. Summary Statistics
- Total regions analyzed
- Critical regions count
- Average priority scores
- Estimated total people affected

## Data Sources
- **Satellite Data**: Preprocessed difference images from xBD dataset
- **Crowd Data**: Text and image embeddings from CrisisMMD dataset
- **Population Data**: Simulated population density maps
- **Recovery Data**: Temporal recovery metrics from monitoring system

## Output Files
- `results/relief/relief_priority_map_*.png` - Priority heatmaps
- `results/relief/relief_recommendations_*.json` - Detailed recommendations
- `results/explainability/*/real_explainability_sample_*.png` - Explainability visualizations
- `results/recovery_metrics_*.csv` - Recovery trend data

## Customization
- Modify disaster types in the sidebar
- Adjust sample numbers for analysis
- Customize resource types and urgency levels
- Add real population data sources (WorldPop, OpenStreetMap)
