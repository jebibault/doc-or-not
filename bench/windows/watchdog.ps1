# Clinic One bench watchdog (02/12/2026): every 15 min (task ClinicOneWatchdog), relaunch through WMI (no console window)
# the local queue (start_bench.cmd -> run_all.py loop) and the cloud chain (cloud_chain_pc.cmd) when they are not running
# and not finished. Log: watchdog.log. Touches no result file.
$B = 'C:\Users\Jean-Emmanuel\clinicone-bench'
$E = "$B\tools\ecos-bench"
$log = "$E\watchdog.log"
$procs = Get-CimInstance Win32_Process | Where-Object { $_.Name -in @('cmd.exe', 'python.exe') } | ForEach-Object { [string]$_.CommandLine }
$dry = Test-Path "$E\watchdog.dry"
$nb = @($procs | Where-Object { $_ -match 'start_bench\.cmd|run_all\.py' }).Count
$nc = @($procs | Where-Object { $_ -match 'cloud_chain_pc' }).Count
Add-Content $log ((Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " seen: local=$nb chain=$nc (of $(@($procs).Count) cmd/python; $(@($procs | Where-Object { $_ }).Count) readable)")
if (@($procs | Where-Object { $_ }).Count -lt @($procs).Count -or $dry) { Add-Content $log "  no relaunch (dry run or command lines unreadable)"; exit }
function Start-Detached($cmd, $dir) {
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "cmd.exe /c $cmd"; CurrentDirectory = $dir }
    Add-Content $log ((Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " relaunched $cmd rc=$($r.ReturnValue)")
}
if (-not (Test-Path "$E\ALL_DONE.txt") -and -not ($procs | Where-Object { $_ -match 'start_bench\.cmd|run_all\.py' })) {
    Start-Detached "$B\start_bench.cmd" $B
}
if (-not (Test-Path "$E\CLOUD_CHAIN_DONE.txt") -and -not ($procs | Where-Object { $_ -match 'cloud_chain_pc' })) {
    Start-Detached "$E\cloud_chain_pc.cmd" $E
}
Add-Content $log ((Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " check ok")
