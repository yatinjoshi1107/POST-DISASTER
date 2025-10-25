#!/usr/bin/env python3
"""
Post-Disaster Damage Assessment Project
Complete Pipeline Runner
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"\n🔄 {description}...")
    print(f"Running: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ ERROR: {description} failed")
        print(f"Error: {e.stderr}")
        return False

def main():
    """Run the complete project pipeline."""
    print("=" * 60)
    print("🌍 POST-DISASTER DAMAGE ASSESSMENT PROJECT")
    print("🚀 Complete Pipeline Runner")
    print("=" * 60)
    
    # Check if we're in the right directory
    if not os.path.exists("comprehensive_disaster_dashboard.py"):
        print("❌ ERROR: Please run this script from the project root directory")
        sys.exit(1)
    
    # Step 1: Resource Allocation
    if not run_command(
        "python resource_allocation.py --disasters earthquake flood hurricane --num_samples -1",
        "Resource Allocation Analysis"
    ):
        sys.exit(1)
    
    # Step 2: Explainability Analysis
    if not run_command(
        "python correct_explainable_fusion.py --disasters earthquake flood hurricane --num_samples -1",
        "Explainability Analysis"
    ):
        sys.exit(1)
    
    # Step 3: Recovery Monitoring
    if not run_command(
        "python advanced_recovery_monitoring.py",
        "Recovery Monitoring"
    ):
        sys.exit(1)
    
    # Step 4: Launch Dashboard
    print("\n🖥️ Launching Streamlit Dashboard...")
    print("Dashboard will open at: http://localhost:8501")
    print("Press Ctrl+C to stop the dashboard")
    
    try:
        subprocess.run("python -m streamlit run comprehensive_disaster_dashboard.py", shell=True)
    except KeyboardInterrupt:
        print("\n👋 Dashboard stopped by user")
    
    print("\n" + "=" * 60)
    print("🎉 PROJECT PIPELINE COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
