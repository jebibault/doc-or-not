cd /d C:\Users\Jean-Emmanuel\clinicone-bench\tools\ecos-bench
set PYTHONUTF8=1
set CLOUD_PROXY=http://127.0.0.1:11501/v1
C:\Users\Jean-Emmanuel\clinicone-bench\.venv\Scripts\python.exe -X utf8 -u medhelm_cloud.py Astra-6.2,Mistral-Large-4 >> medhelm_cloud.out 2>&1
