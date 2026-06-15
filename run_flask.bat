@echo off
set PYTHONIOENCODING=utf-8
cd /d e:\MCA\Projects\DL\sign-lingo
venv\Scripts\python.exe backend\App.py > flask.log 2>&1
