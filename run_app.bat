@echo off
cd /d "%~dp0"
echo Starting the Sentiment Analyzer...
python -m pip install --quiet streamlit pandas
python -m streamlit run app.py
pause
