@echo off
rem Clinic One reference benchmarks: runs run_all.py until ALL_DONE.txt exists (resumable; restarted at logon).
cd /d C:\Users\Jean-Emmanuel\clinicone-bench\tools\ecos-bench
set CLAUDE_BIN=C:\Users\Jean-Emmanuel\.local\bin\claude.exe
set OLLAMA_URL=http://127.0.0.1:11434
if exist C:\Users\Jean-Emmanuel\clinicone-bench\.venv-helm\Scripts\python.exe set HELM_PY=C:\Users\Jean-Emmanuel\clinicone-bench\.venv-helm\Scripts\python.exe
set PYTHONUTF8=1
:loop
if exist ALL_DONE.txt goto end
C:\Users\Jean-Emmanuel\clinicone-bench\.venv\Scripts\python.exe run_all.py >> run_all.console.log 2>&1
timeout /t 600 /nobreak > nul
goto loop
:end
