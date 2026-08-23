@echo off
cd /d "%~dp0"
echo Launching Assay Dashboard...
.venv\Scripts\python.exe -m streamlit run ui/dashboard.py
