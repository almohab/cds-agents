@echo off
REM Double-click to run the FULL Phase-1 experiment (1-3 days on one GPU). Resumable.
call conda activate cdsa
set PYTHONUTF8=1
python scripts\run_phase1.py --workers 4
pause
