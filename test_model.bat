@echo off
cd /d "%~dp0"
echo Installing packages (first time only, may take a few minutes)...
python -m pip install --quiet --extra-index-url https://download.pytorch.org/whl/cpu transformers torch > test_output.txt 2>&1
echo Running model test...
python test_model.py >> test_output.txt 2>&1
echo DONE >> test_output.txt
type test_output.txt
pause
