@echo off
echo ============================================================
echo POST-DISASTER DAMAGE ASSESSMENT PROJECT
echo Complete Pipeline Runner
echo ============================================================
echo.

echo Step 1: Resource Allocation Analysis...
python resource_allocation.py --disasters earthquake flood hurricane --num_samples -1
if %errorlevel% neq 0 (
    echo ERROR: Resource allocation failed
    pause
    exit /b 1
)

echo.
echo Step 2: Explainability Analysis...
python correct_explainable_fusion.py --disasters earthquake flood hurricane --num_samples -1
if %errorlevel% neq 0 (
    echo ERROR: Explainability analysis failed
    pause
    exit /b 1
)

echo.
echo Step 3: Recovery Monitoring...
python advanced_recovery_monitoring.py
if %errorlevel% neq 0 (
    echo ERROR: Recovery monitoring failed
    pause
    exit /b 1
)

echo.
echo Step 4: Launching Dashboard...
echo Dashboard will open at http://localhost:8501
python -m streamlit run comprehensive_disaster_dashboard.py

echo.
echo ============================================================
echo PROJECT PIPELINE COMPLETE
echo ============================================================
pause
