# 🌍 Post-Disaster Damage Assessment Project

## 📁 Cleaned Project Structure

### 🔧 Core Pipeline Files (4)
- `clean_data.py` - Data cleaning and organization
- `preprocess.py` - Feature extraction and preprocessing
- `reliability_fusion_train.py` - Model training
- `fusion_model.py` - AI model architecture

### 📊 Analysis Files (4)
- `correct_explainable_fusion.py` - Explainability analysis (Grad-CAM)
- `resource_allocation.py` - Relief recommendations
- `advanced_recovery_monitoring.py` - Recovery trend analysis
- `generate_credibility_scores.py` - Credibility scoring

### 🖥️ Dashboard (1)
- `comprehensive_disaster_dashboard.py` - Main Streamlit dashboard

### 🛠️ Tools (3)
- `diagnose_samples.py` - Sample diagnosis tool
- `merge_cleaned.py` - Data merging tool
- `peek_label.py` - Label inspection tool

### 🚀 Project Runners (2)
- `run_project.bat` - Windows batch script
- `run_project.py` - Python runner script

## 🎯 How to Run the Project

### Option 1: Quick Dashboard Launch
```bash
streamlit run comprehensive_disaster_dashboard.py
```

### Option 2: Complete Pipeline
```bash
# Windows
run_project.bat

# Or Python
python run_project.py
```

### Option 3: Manual Steps
```bash
python resource_allocation.py --disasters earthquake flood hurricane --num_samples -1
python correct_explainable_fusion.py --disasters earthquake flood hurricane --num_samples -1
python advanced_recovery_monitoring.py
streamlit run comprehensive_disaster_dashboard.py
```

## 📊 Project Outputs
- **Dashboard**: http://localhost:8501
- **Results**: `outputs/` directory
- **Models**: `models/` directory
- **Data**: `data/` and `datasets/` directories

## 🎓 For Viva/Demo
1. Run: `streamlit run comprehensive_disaster_dashboard.py`
2. Open: http://localhost:8501
3. Show all features: damage maps, explainability, recovery, resource allocation
