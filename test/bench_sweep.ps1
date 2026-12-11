# 批量扫描编码配置：每个配置独立进程运行，避免 CPU 线程互相干扰。
# 用法（项目根目录）：pwsh -NoProfile -File test\bench_sweep.ps1
#
# ⚠️ 必须串行执行。并发跑多个配置会让 CPU 争抢线程，实测同一配置两次结果
#    可相差 43%（1.34 vs 1.92 块/秒），那样得到的数据没有参考价值。

$ErrorActionPreference = "Continue"
$py     = Join-Path $PSScriptRoot "..\portable_python\python.exe"
$script = Join-Path $PSScriptRoot "bench_encode.py"

Write-Output "=== batch_size 扫描（max_length=1024, threads=16, chars=700）==="
foreach ($bs in @(1, 2, 4, 8, 16, 32, 48, 64)) {
  $r = & $py $script $bs 1024 16 700 2>$null | Select-String '^\{' | Select-Object -Last 1
  if ($r) { Write-Output $r.Line } else { Write-Output "FAILED bs=$bs" }
}

Write-Output ""
Write-Output "=== 线程数扫描（bs=16, max_length=1024, chars=700）==="
foreach ($t in @(4, 8, 16, 32)) {
  $r = & $py $script 16 1024 $t 700 2>$null | Select-String '^\{' | Select-Object -Last 1
  if ($r) { Write-Output $r.Line } else { Write-Output "FAILED threads=$t" }
}

Write-Output ""
Write-Output "=== max_length 与 dtype（bs=16, threads=16, chars=700）==="
foreach ($c in @(@(512,"float32"), @(1024,"float32"), @(1024,"bfloat16"))) {
  $r = & $py $script 16 $c[0] 16 700 $c[1] 2>$null | Select-String '^\{' | Select-Object -Last 1
  if ($r) { Write-Output $r.Line } else { Write-Output "FAILED max_length=$($c[0]) dtype=$($c[1])" }
}

Write-Output ""
Write-Output "=== SWEEP DONE ==="
