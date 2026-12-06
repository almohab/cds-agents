@echo off
REM Double-click to run the Phase-1 pilot (20 questions). Requires steps 1-2 of RUN_ON_MY_PC.md.
call conda activate cdsa
set PYTHONUTF8=1
python scripts\run_phase1.py --pilot 20 --workers 4
pause
