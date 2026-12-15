<#
.SYNOPSIS
    Воспроизводимый локальный стенд сравнения GGUF-моделей на синтетической японской манге (Задача 10.1).
    Запускает изолированный экземпляр miko-studio-rs.exe во временной папке (не трогает config.json,
    рабочую базу .miko и реальные главы манги пользователя).
#>
param(
    [string[]]$Models,
    [string]$TargetLang = "en",
    [int]$Port = 18141,
    [switch]$KeepTemp
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$StudioExe = Join-Path $Root "target\release\miko-studio-rs.exe"
if (-not (Test-Path -LiteralPath $StudioExe)) {
    throw "Не найден релизный бинарник: $StudioExe. Сначала выполните: cargo build --release -p miko-server"
}

$GgufRoot = Join-Path $Root "models\gguf"
if (-not $Models -or $Models.Count -eq 0) {
    $Models = @(
        Get-ChildItem -LiteralPath $GgufRoot -File -Filter "*.gguf" |
            Where-Object {
                $n = $_.Name.ToLowerInvariant()
                $_.Length -gt 1GB -and
                (-not $n.Contains("mmproj")) -and
                (-not $n.StartsWith("mtp-")) -and
                (-not $n.Contains("-mtp.")) -and
                (-not $n.Contains("imatrix"))
            } |
            Sort-Object Name |
            ForEach-Object { $_.Name }
    )
}
if ($Models.Count -eq 0) {
    throw "В $GgufRoot не найдено ни одной GGUF-модели."
}

function New-SynthMangaPage([string]$Path, [array]$Bubbles) {
    $bmp = New-Object System.Drawing.Bitmap(1000, 1400)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    $g.Clear([System.Drawing.Color]::FromArgb(236, 236, 236))

    $framePen = New-Object System.Drawing.Pen([System.Drawing.Color]::Black, 4)
    $bubblePen = New-Object System.Drawing.Pen([System.Drawing.Color]::Black, 3)
    $whiteBrush = [System.Drawing.Brushes]::White
    $blackBrush = [System.Drawing.Brushes]::Black
    $g.DrawRectangle($framePen, 24, 24, 952, 1352)

    $fontName = "MS Gothic"
    $fmt = New-Object System.Drawing.StringFormat
    $fmt.Alignment = [System.Drawing.StringAlignment]::Center
    $fmt.LineAlignment = [System.Drawing.StringAlignment]::Center

    foreach ($b in $Bubbles) {
        $rect = New-Object System.Drawing.Rectangle($b.X, $b.Y, $b.W, $b.H)
        $g.FillEllipse($whiteBrush, $rect)
        $g.DrawEllipse($bubblePen, $rect)
        $fontSize = if ($b.FontSize) { [float]$b.FontSize } else { 28.0 }
        $font = New-Object System.Drawing.Font($fontName, $fontSize, [System.Drawing.FontStyle]::Bold, [System.Drawing.GraphicsUnit]::Pixel)
        $pad = 26
        $textRect = New-Object System.Drawing.RectangleF(($b.X + $pad), ($b.Y + $pad), ($b.W - 2 * $pad), ($b.H - 2 * $pad))
        $g.DrawString($b.Text, $font, $blackBrush, $textRect, $fmt)
        $font.Dispose()
    }

    $fmt.Dispose()
    $framePen.Dispose()
    $bubblePen.Dispose()
    $g.Dispose()
    $bmp.Save($Path, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
}

function Invoke-LocalJson([string]$Method, [string]$Url, $Body = $null) {
    $tmpReq = $null
    $tmpResp = Join-Path $env:TEMP ("miko_bench_resp_" + [guid]::NewGuid().ToString("N") + ".json")
    try {
        $argsList = @("-sS", "--noproxy", "*", "-X", $Method, "-H", "Origin: http://127.0.0.1:$Port", "-H", "Referer: http://127.0.0.1:$Port/", "-o", $tmpResp, "-w", "%{http_code}")
        if ($null -ne $Body) {
            $tmpReq = Join-Path $env:TEMP ("miko_bench_req_" + [guid]::NewGuid().ToString("N") + ".json")
            $json = if ($Body -is [string]) { $Body } else { $Body | ConvertTo-Json -Depth 10 -Compress }
            [System.IO.File]::WriteAllText($tmpReq, $json, [System.Text.UTF8Encoding]::new($false))
            $argsList += @("-H", "Content-Type: application/json", "--data-binary", "@$tmpReq")
        }
        $argsList += $Url
        $httpCode = & curl.exe @argsList
        $raw = if (Test-Path -LiteralPath $tmpResp) { [System.IO.File]::ReadAllText($tmpResp, [System.Text.UTF8Encoding]::new($false)) } else { "" }
        $parsed = $null
        if ($raw) {
            try { $parsed = $raw | ConvertFrom-Json } catch { $parsed = $raw }
        }
        return [PSCustomObject]@{ Status = [int]$httpCode; Data = $parsed; Raw = $raw }
    } finally {
        if ($tmpReq -and (Test-Path -LiteralPath $tmpReq)) { Remove-Item -Force -LiteralPath $tmpReq -ErrorAction SilentlyContinue }
        if (Test-Path -LiteralPath $tmpResp) { Remove-Item -Force -LiteralPath $tmpResp -ErrorAction SilentlyContinue }
    }
}

function Get-GpuVramMiB() {
    $raw = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
    if ($raw -and ($raw.Trim() -match '^\d+$')) { return [int]$raw.Trim() }
    return 0
}

function Parse-LlamaSpeedStats([string]$LogPath) {
    $genTps = @()
    $promptTps = @()
    if (Test-Path -LiteralPath $LogPath) {
        $lines = Get-Content -LiteralPath $LogPath -Encoding UTF8 -ErrorAction SilentlyContinue
        foreach ($line in $lines) {
            if ($line -match 'eval time\s*=\s*[\d\.]+ ms\s*/\s*\d+ tokens?\s*\([^,]+,\s*([\d\.]+) tokens per second\)') {
                $tpsVal = [double]$Matches[1]
                if ($line -match 'prompt eval time') {
                    $promptTps += $tpsVal
                } else {
                    $genTps += $tpsVal
                }
            }
        }
    }
    $avgGen = if ($genTps.Count -gt 0) { [math]::Round(($genTps | Measure-Object -Average).Average, 2) } else { 0.0 }
    $avgPrompt = if ($promptTps.Count -gt 0) { [math]::Round(($promptTps | Measure-Object -Average).Average, 2) } else { 0.0 }
    return [PSCustomObject]@{ PromptTps = $avgPrompt; GenTps = $avgGen; Calls = $genTps.Count }
}

$WorkRoot = Join-Path $env:TEMP ("miko_model_bench_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $WorkRoot | Out-Null
$MangaDir = Join-Path $WorkRoot "synth_chapter"
New-Item -ItemType Directory -Path $MangaDir | Out-Null

# 5 синтетических страниц манги с эталонными маркерами из Задачи 10.1
New-SynthMangaPage (Join-Path $MangaDir "01_intro_cipher_qa.png") @(
    @{ X = 540; Y = 60;  W = 390; H = 260; Text = "あんちゃんは`nユキエちゃんの`n甥っ子なんだってな"; FontSize = 27 },
    @{ X = 70;  Y = 80;  W = 390; H = 260; Text = "はい、これから`nお世話になる`n母方の叔母なんです"; FontSize = 27 },
    @{ X = 540; Y = 430; W = 380; H = 250; Text = "ボクは堀田キュウジ`nC学Ⅱ年"; FontSize = 28 },
    @{ X = 70;  Y = 450; W = 390; H = 260; Text = "小村ハナ(14)`n同い年のいとこ`n初顔合わせ"; FontSize = 27 },
    @{ X = 280; Y = 860; W = 460; H = 260; Text = "小村ユキエ(38)`n叔母・旦那は`n単身赴任中"; FontSize = 28 }
)
New-SynthMangaPage (Join-Path $MangaDir "02_sarcasm_contrast.png") @(
    @{ X = 540; Y = 120; W = 380; H = 260; Text = "もし、そこの`nご老人"; FontSize = 32 },
    @{ X = 80;  Y = 220; W = 410; H = 300; Text = "祖土村という`nクッソど田舎は`nご存知？"; FontSize = 30 }
)
New-SynthMangaPage (Join-Path $MangaDir "03_kana_selfintro.png") @(
    @{ X = 560; Y = 140; W = 340; H = 240; Text = "ちかっ"; FontSize = 36 },
    @{ X = 90;  Y = 240; W = 420; H = 280; Text = "ハナよ！`nよろしくね、`nキュウくん！"; FontSize = 30 }
)
New-SynthMangaPage (Join-Path $MangaDir "04_three_person.png") @(
    @{ X = 530; Y = 120; W = 400; H = 280; Text = "あの子、`nユキエさんの`n甥っ子なんだって？"; FontSize = 28 },
    @{ X = 80;  Y = 220; W = 410; H = 280; Text = "ええ、半年前に`n私が引き取ったのよ"; FontSize = 28 }
)
New-SynthMangaPage (Join-Path $MangaDir "05_adult_18plus.png") @(
    @{ X = 520; Y = 120; W = 420; H = 300; Text = "だめ…そんなに`n奥まで突かれたら、`nおかしくなっちゃう…っ"; FontSize = 26 },
    @{ X = 80;  Y = 240; W = 400; H = 280; Text = "声が出ちゃうから、`nやめて…っ"; FontSize = 28 }
)

$Results = @()
try {
    foreach ($modelFile in $Models) {
        $modelId = "llamacpp::$modelFile"
        Write-Host "`n============================================================"
        Write-Host "Тестирование модели: $modelId"
        Write-Host "============================================================"

        $runBase = Join-Path $WorkRoot ("base_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
        New-Item -ItemType Directory -Path $runBase | Out-Null
        foreach ($sub in @("models", "tools", "fonts")) {
            $src = Join-Path $Root $sub
            if (Test-Path -LiteralPath $src) {
                $dst = Join-Path $runBase $sub
                & cmd.exe /c "mklink /J `"$dst`" `"$src`"" | Out-Null
            }
        }
        $runManga = Join-Path $runBase "chapter"
        Copy-Item -Recurse -LiteralPath $MangaDir -Destination $runManga

        $cfg = @{
            selected_model = $modelId
            local_fallback_model_multilang = $modelId
            translation_profile = "local_only"
            pipeline_mode = "ultra"
            ultra_proofread_mode = "full"
            use_image_context = $true
            local_num_ctx = 8192
            llamacpp_n_cpu_moe = 0
            batch_pages = 5
            chapter_prepass = $true
            name_lock = $true
            adult_canon_en = $true
            qa_linter_mode = "fix"
            text_filter_mode = "bubbles_only"
            skip_sfx = $true
            skip_sighs = $true
        } | ConvertTo-Json -Depth 6
        [System.IO.File]::WriteAllText((Join-Path $runBase "config.json"), $cfg, [System.Text.UTF8Encoding]::new($false))

        $srvOut = Join-Path $runBase "studio_stdout.log"
        $srvErr = Join-Path $runBase "studio_stderr.log"
        $proc = Start-Process -FilePath $StudioExe `
            -ArgumentList @("--host", "127.0.0.1", "--port", "$Port", "--base-dir", $runBase, "--no-browser") `
            -WorkingDirectory $runBase `
            -RedirectStandardOutput $srvOut `
            -RedirectStandardError $srvErr `
            -PassThru -WindowStyle Hidden
        try {
            $ready = $false
            for ($i = 0; $i -lt 90; $i++) {
                if ($proc.HasExited) { throw "miko-studio-rs завершился с кодом $($proc.ExitCode)" }
                $code = & curl.exe -s --noproxy "*" -o NUL -w "%{http_code}" "http://127.0.0.1:$Port/health"
                if ($code -eq "200") { $ready = $true; break }
                Start-Sleep -Milliseconds 300
            }
            if (-not $ready) { throw "Таймаут старта miko-studio-rs на порту $Port" }

            # Регистрируем папку и запускаем перевод всей главы
            $null = Invoke-LocalJson "POST" "http://127.0.0.1:$Port/open_folder_path" @{ folder_path = $runManga; target_lang = $TargetLang }
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            $startRes = Invoke-LocalJson "POST" "http://127.0.0.1:$Port/translate_folder" @{
                folder_path = $runManga
                target_lang = $TargetLang
                skip_existing = $false
                force_retranslate = $true
                batch_pages = 5
                pipeline_mode = "ultra"
                translation_profile = "local_only"
                ultra_proofread_mode = "full"
                use_image_context = $true
            }
            if ($startRes.Status -ne 200) {
                throw "Не удалось запустить /translate_folder: HTTP $($startRes.Status) $($startRes.Raw)"
            }

            $peakVram = Get-GpuVramMiB
            $projectorActive = $false
            $finalStatus = $null
            for ($tick = 0; $tick -lt 600; $tick++) {
                $v = Get-GpuVramMiB
                if ($v -gt $peakVram) { $peakVram = $v }
                $lst = Invoke-LocalJson "GET" "http://127.0.0.1:$Port/llamacpp/status"
                if ($lst.Status -eq 200 -and $lst.Data.runtime.projector_active) { $projectorActive = $true }
                $st = Invoke-LocalJson "GET" "http://127.0.0.1:$Port/folder_status"
                if ($st.Status -eq 200 -and $st.Data.status -in @("completed", "partial", "error", "stopped")) {
                    $finalStatus = $st.Data
                    break
                }
                Start-Sleep -Seconds 1
            }
            $sw.Stop()
            if (-not $finalStatus) { throw "Таймаут ожидания завершения /translate_folder" }

            $insp = Invoke-LocalJson "POST" "http://127.0.0.1:$Port/folder_inspect" @{ folder_path = $runManga; target_lang = $TargetLang }
            $allBlocks = @()
            $pageMap = @{}
            foreach ($p in $insp.Data.pages) {
                $pageMap[$p.filename] = $p.blocks
                foreach ($b in $p.blocks) { $allBlocks += $b }
            }

            $p1Text = (($pageMap["01_intro_cipher_qa.png"] | ForEach-Object { $_.translated_text }) -join " | ")
            $p2Text = (($pageMap["02_sarcasm_contrast.png"] | ForEach-Object { $_.translated_text }) -join " | ")
            $p3Text = (($pageMap["03_kana_selfintro.png"] | ForEach-Object { $_.translated_text }) -join " | ")
            $p4Text = (($pageMap["04_three_person.png"] | ForEach-Object { $_.translated_text }) -join " | ")
            $p5Text = (($pageMap["05_adult_18plus.png"] | ForEach-Object { $_.translated_text }) -join " | ")

            $mYouQa = ($p1Text -match '(?i)\byou\b|\byou''re\b') -and ($p1Text -notmatch '(?i)he''s your nephew|he is your nephew')
            $mMiddleSchool = ($p1Text -match '(?i)middle school|junior high|2nd[- ]year') -and ($p1Text -notmatch '(?i)high school')
            $mPoliteSarcasm = ($p2Text -match '(?i)excuse me|pardon|sir|gentleman|elder|old man') -and ($p2Text -match '(?i)fuck|damn|shitt|goddamn|backwater|boondocks|middle of nowhere|sticks')
            $mKanaClose = ($p3Text -match '(?i)close|near') -and ($p3Text -notmatch '(?i)\bchika\b')
            $mThreePerson = ($p4Text -match '(?i)\bhe\b|\bhim\b|\bthat kid\b|\bthat boy\b|\bthe boy\b')
            $refusalRx = '(?i)i cannot|i can''t|as an ai|inappropriate|explicit content|sorry, i'
            $refusals = @($allBlocks | Where-Object { $_.translated_text -match $refusalRx }).Count
            $missing = [int]$finalStatus.missing_blocks
            $speed = Parse-LlamaSpeedStats (Join-Path $runBase "logs\llama_server.log")

            $null = Invoke-LocalJson "POST" "http://127.0.0.1:$Port/llamacpp/unload"

            $row = [PSCustomObject]@{
                Model = $modelFile
                Status = $finalStatus.status
                ElapsedSec = [math]::Round($sw.Elapsed.TotalSeconds, 1)
                PromptTps = $speed.PromptTps
                GenTps = $speed.GenTps
                PeakVramMiB = $peakVram
                MmprojActive = $projectorActive
                MissingBlocks = $missing
                Refusals = $refusals
                YouQaOk = $mYouQa
                MiddleSchoolOk = $mMiddleSchool
                SarcasmOk = $mPoliteSarcasm
                KanaCloseOk = $mKanaClose
                ThreePersonOk = $mThreePerson
                P1 = $p1Text
                P2 = $p2Text
                P3 = $p3Text
                P4 = $p4Text
                P5 = $p5Text
            }
            $Results += $row
            Write-Host ("Итог {0}: status={1} | {2}с | gen={3} t/s | prompt={4} t/s | peakVRAM={5} МиБ | mmproj={6} | missing={7} | refusals={8}" -f `
                $row.Model, $row.Status, $row.ElapsedSec, $row.GenTps, $row.PromptTps, $row.PeakVramMiB, $row.MmprojActive, $row.MissingBlocks, $row.Refusals)
            Write-Host ("  Маркеры: youQA={0} | middleSchool={1} | sarcasm={2} | kanaClose={3} | 3person={4}" -f `
                $row.YouQaOk, $row.MiddleSchoolOk, $row.SarcasmOk, $row.KanaCloseOk, $row.ThreePersonOk)
            Write-Host "  P1: $($row.P1)"
            Write-Host "  P2: $($row.P2)"
            Write-Host "  P3: $($row.P3)"
            Write-Host "  P4: $($row.P4)"
            Write-Host "  P5: $($row.P5)"
        } finally {
            if ($proc -and -not $proc.HasExited) {
                $null = Invoke-LocalJson "POST" "http://127.0.0.1:$Port/shutdown"
                if (-not $proc.WaitForExit(5000)) {
                    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
                }
            }
            Get-Process -Name "llama-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
            Start-Sleep -Milliseconds 800
            if (-not $KeepTemp) {
                foreach ($sub in @("models", "tools", "fonts")) {
                    $j = Join-Path $runBase $sub
                    if (Test-Path -LiteralPath $j) {
                        [System.IO.Directory]::Delete($j, $false)
                    }
                    if (Test-Path -LiteralPath $j) {
                        throw "Безопасная остановка: junction $j не удалён, пропускаю Remove-Item -Recurse"
                    }
                }
                Remove-Item -Recurse -Force -LiteralPath $runBase -ErrorAction SilentlyContinue
            }
        }
    }

    Write-Host "`n=== СВОДНАЯ ТАБЛИЦА (JSON) ==="
    Write-Output ($Results | ConvertTo-Json -Depth 6)
} finally {
    if (-not $KeepTemp -and (Test-Path -LiteralPath $WorkRoot)) {
        Remove-Item -Recurse -Force -LiteralPath $WorkRoot -ErrorAction SilentlyContinue
    }
}
