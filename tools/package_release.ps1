param(
    [ValidateSet("Lite", "Full", "OnnxPack", "All")]
    [string]$Mode = "All",
    [switch]$SkipBuild,
    [string]$OutputDir,
    [string]$CudaDir = $env:MIKO_CUDA_DLL_DIR
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Compression.FileSystem
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$SrcExe = Join-Path $Root "target\release\miko-studio-rs.exe"
if (-not $OutputDir) { $OutputDir = Join-Path $Root "dist" }
$DistRoot = (New-Item -ItemType Directory -Force -Path $OutputDir).FullName
$RunId = [guid]::NewGuid().ToString('N')
$Work = (New-Item -ItemType Directory -Path (Join-Path $DistRoot ".stage-$RunId")).FullName

function Get-PackageHashes([string]$Directory) {
    Get-ChildItem -File -Force -Recurse -LiteralPath $Directory | Sort-Object FullName | ForEach-Object {
        $relative = $_.FullName.Substring($Directory.Length + 1).Replace('\','/')
        if ($relative -ne "SHA256SUMS.txt") {
            $hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
            "$hash  $relative"
        }
    }
}

function Publish-PackageItem([string]$Source) {
    $destination = Join-Path $DistRoot (Split-Path -Leaf $Source)
    if (Test-Path -LiteralPath $destination -PathType Leaf) {
        [IO.File]::Replace($Source, $destination, "$destination.previous-$RunId")
    } elseif (Test-Path -LiteralPath $destination -PathType Container) {
        $backup = "$destination.previous-$RunId"
        [IO.Directory]::Move($destination, $backup)
        try { [IO.Directory]::Move($Source, $destination) } catch {
            [IO.Directory]::Move($backup, $destination)
            throw
        }
    } else {
        Move-Item -LiteralPath $Source -Destination $destination
    }
    Write-Host "[OK] $destination"
}

function Copy-PackageModels([string]$Directory, [switch]$CustomOnly) {
    New-Item -ItemType Directory -Force -Path $Directory | Out-Null
    foreach ($model in $Inventory.models) {
        if ($CustomOnly -and $model.source_kind -ne "github_onnx_pack") { continue }
        $path = Join-Path $Directory $model.filename
        Copy-Item -LiteralPath (Join-Path $Root "models\onnx\$($model.filename)") -Destination $path
        if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $model.sha256) {
            throw "SHA-256 не совпадает для $($model.filename)"
        }
    }
}

function Copy-PackageRuntime([string]$Directory) {
    $runtime = Join-Path $Root 'models\ort_runtime'
    $dirs = @($runtime, $CudaDir) + @($Inventory.cuda_dirs) + @($env:Path -split ';')
    $dirs = $dirs | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Container) } | Select-Object -Unique
    $ort = @('onnxruntime.dll', 'onnxruntime_providers_cuda.dll', 'onnxruntime_providers_shared.dll')
    $cuda = @('cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll', 'cufft64_12.dll',
        'cudnn64_9.dll', 'cudnn_adv64_9.dll', 'cudnn_cnn64_9.dll', 'cudnn_engines_precompiled64_9.dll',
        'cudnn_engines_runtime_compiled64_9.dll', 'cudnn_graph64_9.dll', 'cudnn_heuristic64_9.dll',
        'cudnn_ops64_9.dll', 'nvrtc64_130_0.dll', 'nvrtc-builtins64_130.dll', 'zlibwapi.dll')
    New-Item -ItemType Directory -Force -Path $Directory | Out-Null
    foreach ($name in ($ort + $cuda)) {
        $source = Join-Path $runtime $name
        if ($name -in $cuda) {
            $source = $dirs | ForEach-Object { Join-Path $_ $name } |
                Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
        }
        if (-not $source -or -not (Test-Path -LiteralPath $source -PathType Leaf)) {
            throw "Для Full требуется $name. Каталог CUDA можно указать параметром -CudaDir."
        }
        Copy-Item -LiteralPath $source -Destination (Join-Path $Directory $name)
    }
}

function Test-PortableStudio([string]$Directory, [bool]$Full) {
    $oldPath = $env:Path
    $oldOrt = $env:ORT_DYLIB_PATH
    $oldCuda = $env:MIKO_CUDA_DLL_DIR
    Push-Location -LiteralPath $Directory
    try {
        $env:Path = "$env:SystemRoot\System32;$env:SystemRoot"
        $env:ORT_DYLIB_PATH = $null
        $env:MIKO_CUDA_DLL_DIR = $null
        $exe = Join-Path $Directory 'MikoStudio.exe'
        & $exe --base-dir $Directory --self-check
        if ($LASTEXITCODE -ne 0) { throw "Ошибка самопроверки распакованной студии" }
        if ($Full) {
            & $exe --base-dir $Directory --verify-onnx-cuda
            if ($LASTEXITCODE -ne 0) { throw "Не все шесть ONNX прошли проверку на CUDA" }
        }
    } finally {
        $env:Path = $oldPath
        $env:ORT_DYLIB_PATH = $oldOrt
        $env:MIKO_CUDA_DLL_DIR = $oldCuda
        Pop-Location
    }
}

function New-PortablePackage([bool]$Full) {
    $name = 'MikoStudio-Portable'
    $archive = 'MikoStudio-Portable-Lite-win64.zip'
    $notice = 'При первом запуске нажмите «Скачать и настроить всё автоматически». Для загрузки моделей нужен интернет.'
    if ($Full) {
        $name = 'MikoStudio-Portable-Full-CUDA'
        $archive = "$name-win64.zip"
        $notice = 'В комплекте шесть моделей ONNX и библиотеки CUDA. При первом запуске выберите проверку без загрузки.'
    }
    $stage = (New-Item -ItemType Directory -Path (Join-Path $Work $name)).FullName
    Copy-Item -LiteralPath $SrcExe -Destination (Join-Path $stage 'MikoStudio.exe')
    Set-Content -LiteralPath (Join-Path $stage "ПРОЧТИ_МЕНЯ.txt") -Encoding UTF8 -Value @(
        'Miko-chan Manga Studio', 'Распакуйте архив в отдельную папку. Запустите MikoStudio.exe.', $notice,
        'Для перевода текста настройте облачный API или локальную языковую модель. Ключи и языковые модели в архив не входят.'
    )
    if ($Full) {
        Copy-PackageRuntime (Join-Path $stage 'models\ort_runtime')
        Copy-PackageModels (Join-Path $stage 'models\onnx')
        $fonts = New-Item -ItemType Directory -Path (Join-Path $stage 'fonts')
        foreach ($font in @('BalsamiqSans-Bold.ttf','ComicNeue-Bold.ttf','Neucha.ttf','Pangolin-Regular.ttf')) {
            Copy-Item -LiteralPath (Join-Path $Root "fonts\$font") -Destination $fonts.FullName
        }
    }
    $expected = @(Get-PackageHashes $stage)
    [IO.File]::WriteAllLines((Join-Path $stage 'SHA256SUMS.txt'), [string[]]$expected, [Text.UTF8Encoding]::new($false))
    $zip = Join-Path $Work $archive
    $utf8Zip = [System.Text.UTF8Encoding]::new($false)
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $stage,
        $zip,
        [System.IO.Compression.CompressionLevel]::Optimal,
        $true,
        $utf8Zip
    )
    $empty = (New-Item -ItemType Directory -Path (Join-Path $Work "test-$name")).FullName
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $empty, $utf8Zip)
    $unpacked = Join-Path $empty $name
    $actual = @(Get-PackageHashes $unpacked)
    $manifest = Get-Content -LiteralPath (Join-Path $unpacked 'SHA256SUMS.txt') -Encoding UTF8
    if ((Compare-Object $expected $manifest -CaseSensitive) -or (Compare-Object $expected $actual -CaseSensitive)) {
        Compare-Object $expected $manifest -CaseSensitive | Out-Host
        Compare-Object $expected $actual -CaseSensitive | Out-Host
        throw "Проверка состава или SHA-256 не прошла для $archive"
    }
    Test-PortableStudio $unpacked $Full
    $hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
    Set-Content -LiteralPath "$zip.sha256" -Value "$hash  $archive" -Encoding ASCII
    Publish-PackageItem $zip
    Publish-PackageItem "$zip.sha256"
}

Push-Location -LiteralPath $Root
try {
    if (-not $SkipBuild) {
        & cargo build --release --bin miko-studio-rs
        if ($LASTEXITCODE -ne 0) { throw "Ошибка сборки" }
    }
    if (-not (Test-Path -LiteralPath $SrcExe -PathType Leaf)) { throw "Отсутствует $SrcExe" }
    if ($Mode -ne 'Lite') {
        $Inventory = & $SrcExe --package-inventory | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0 -or $Inventory.models.Count -ne 6) { throw "Пересоберите студию" }
    }
    if ($Mode -in @('Lite','All')) { New-PortablePackage $false }
    if ($Mode -in @('OnnxPack','All')) {
        $pack = Join-Path $Work 'onnx-models-v1'
        Copy-PackageModels $pack -CustomOnly
        Set-Content -LiteralPath (Join-Path $pack 'SHA256SUMS.txt') -Value @(Get-PackageHashes $pack) -Encoding ASCII
        Publish-PackageItem $pack
    }
    if ($Mode -in @('Full','All')) { New-PortablePackage $true }
} finally {
    Pop-Location
    $resolved = (Resolve-Path -LiteralPath $Work).Path
    if ((Split-Path -Parent $resolved) -eq $DistRoot -and (Split-Path -Leaf $resolved) -eq ".stage-$RunId") {
        Remove-Item -LiteralPath $resolved -Force -Recurse
    }
}
