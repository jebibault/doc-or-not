cd /d C:\Users\Jean-Emmanuel\clinicone-bench\tools\ecos-bench
set PYTHONUTF8=1
set CLAUDE_BIN=C:\Users\Jean-Emmanuel\.local\bin\claude.exe
C:\Users\Jean-Emmanuel\clinicone-bench\.venv\Scripts\python.exe -X utf8 -u cloud_queue.py Mistral-Large-4 >> cloud_mistral.out 2>&1
