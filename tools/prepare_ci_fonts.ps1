#requires -Version 7.0
# Exact inputs for renderer and release tests. Never overwrite a developer's fonts.
$ErrorActionPreference = 'Stop'
$folder = Join-Path (Split-Path -Parent $PSScriptRoot) 'fonts'
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$fonts = [ordered]@{
    'balsamiqsans/BalsamiqSans-Bold.ttf' = 'A3302BD8424E6A37704EB5E20D5C5A3A2FD80FEAF57E48A19D261F8E0C583621'
    'comicneue/ComicNeue-Bold.ttf' = '3E7E5FCCFD7E0788F317B43312151C1BD5CF058C9697A8D83EAC3939050BD61E'
    'neucha/Neucha.ttf' = '7927BD6CE090FA032857DCBC3AD0E8B765C462D0A72A8779068132496B4E087D'
    'pangolin/Pangolin-Regular.ttf' = 'CF4F0A46704C7859D4943320FCE6C6D06CC7DC450EF971C3676EF36F9F482299'
}
foreach ($key in $fonts.Keys) {
    $dest = Join-Path $folder (Split-Path -Leaf $key)
    if (Test-Path -LiteralPath $dest) {
        if ((Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash -ne $fonts[$key]) {
            throw "Unexpected existing font, left untouched: $dest"
        }
    } else {
        $pending = "$dest.$([guid]::NewGuid().ToString('N')).part"
        try {
            Invoke-WebRequest -Uri "https://raw.githubusercontent.com/google/fonts/main/ofl/$key" -OutFile $pending -MaximumRetryCount 2
            if ((Get-FileHash -LiteralPath $pending -Algorithm SHA256).Hash -ne $fonts[$key]) {
                throw "Incorrect font checksum for $key"
            }
            [IO.File]::Move($pending, $dest)
        } finally {
            if (Test-Path -LiteralPath $pending) { Remove-Item -LiteralPath $pending }
        }
    }
    Write-Host "[OK] $key"
}
