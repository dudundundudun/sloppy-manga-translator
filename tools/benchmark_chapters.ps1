#requires -Version 7.0
# One process per case. The optional CUDA run requires local ONNX, NVIDIA and Windows GPU counters.
param(
    [switch]$CudaClean,
    [switch]$SkipBuild,
    [ValidateSet('25','100','300','cache','sqlite')]
    [string[]]$Cases
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Cases) {
    $Cases = @('25','100','300')
    if (-not $CudaClean) { $Cases += @('cache','sqlite') }
}
Push-Location -LiteralPath $root
try {
    if (-not $SkipBuild) {
        cargo build --locked --release -p miko-server --example chapter_bench
        if ($LASTEXITCODE) { throw 'chapter_bench build failed' }
    }
    $exe = (Resolve-Path 'target/release/examples/chapter_bench.exe').Path
    $gpuClass = 'Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory'
    if ($CudaClean) {
        if ($Cases -contains 'cache' -or $Cases -contains 'sqlite') { throw 'CUDA is only available for chapter cases' }
        Get-CimInstance -ClassName $gpuClass -Filter "Name LIKE 'pid_0_%'" | Out-Null
    }
    foreach ($size in $Cases) {
        if (-not $CudaClean) {
            & $exe $size
            if ($LASTEXITCODE) { throw "Benchmark failed for $size" }
            continue
        }
        $info = [Diagnostics.ProcessStartInfo]::new($exe, "$size --cuda-clean")
        $info.UseShellExecute = $false
        $info.CreateNoWindow = $true
        $info.RedirectStandardOutput = $true
        $info.WorkingDirectory = $root
        $process = [Diagnostics.Process]::Start($info)
        try {
            $output = $process.StandardOutput.ReadToEndAsync()
            $peak = 0L
            $samples = 0
            $prefix = "pid_$($process.Id)_"
            while (-not $process.WaitForExit(200)) {
                $rows = Get-CimInstance -ClassName $gpuClass -Filter "Name LIKE '$prefix%'" |
                    Where-Object { $_.Name.StartsWith($prefix) }
                if ($rows) {
                    $bytes = ($rows | Measure-Object -Property DedicatedUsage -Sum).Sum
                    $peak = [Math]::Max($peak, [long]$bytes)
                    $samples++
                }
            }
            $output.GetAwaiter().GetResult().TrimEnd()
            if ($process.ExitCode) { throw "CUDA benchmark failed for $size" }
            if (-not $peak) { throw 'Windows did not report dedicated memory for this process' }
            @{case=[int]$size;phase='gpu';sampled_peak_vram_bytes=$peak;samples=$samples} | ConvertTo-Json -Compress
        } finally {
            $process.Dispose()
        }
    }
} finally {
    Pop-Location
}
