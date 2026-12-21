param([string]$RunName = 'local-patchcore-2026-12-15')

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$Python = Join-Path $Root '.venv/Scripts/python.exe'
$Status = Join-Path $Root 'logs/continuation-status.json'

function Write-Status([string]$Phase, [string]$Detail) {
    $entry = [ordered]@{
        phase = $Phase
        detail = $Detail
        run = $RunName
        updated = (Get-Date).ToString('o')
    } | ConvertTo-Json
    $entry | Set-Content -LiteralPath $Status -Encoding utf8
    Write-Output $entry
}

function Invoke-Python([string[]]$Arguments, [string]$LogPath) {
    & $Python @Arguments *> $LogPath
    if ($LASTEXITCODE -ne 0) {
        throw "Python exited with code $LASTEXITCODE. See $LogPath."
    }
}

try {
    $packages = & $Python -m pip list --format=json | ConvertFrom-Json
    if ('anomalib' -notin $packages.name -or 'torchvision' -notin $packages.name) {
        Write-Status 'environment' 'Waiting for the local package installation.'
        while (Get-CimInstance Win32_Process -Filter "Name='uv.exe'" |
               Where-Object { $_.CommandLine -like '*downloads/dependencies-only.txt*' }) {
            Start-Sleep -Seconds 30
        }
        $packages = & $Python -m pip list --format=json | ConvertFrom-Json
        if ('anomalib' -notin $packages.name -or 'torchvision' -notin $packages.name) {
            Invoke-Python @('-m', 'pip', 'install', '--index-url', 'https://pypi.org/simple',
                            '--extra-index-url', 'https://download.pytorch.org/whl/cu130',
                            '-r', 'requirements.lock.txt') 'logs/continuation-install.log'
        }
    }
    foreach ($version in @('v4', 'v3')) {
        $smoke = "results/patchcore_$version-aitex-smoke"
        if (-not (Test-Path -LiteralPath "$smoke/report.json")) {
            Write-Status 'smoke' "Verifying PatchCore $version on the 50 restored AITEX validation images."
            Invoke-Python @('scripts/patchcore.py', '--checkpoint', "models/patchcore_$version/patchcore_$version.pt",
                            '--output', $smoke, '--aitex-smoke', '--localization', '--batch', '2') "logs/$version-aitex-smoke.log"
        }
    }
    $archives = @(
        @{ Name = 'Kaggle-v3.zip'; Url = 'https://api.kaggle.com/v1/datasets/download/ziya07/multi-class-fabric-defect-detection-dataset?datasetVersionNumber=3' },
        @{ Name = 'WFDD.archive'; Url = 'https://drive.usercontent.google.com/download?id=1P8yfNnfoFsb0Lv-HRzkPQ2nD9qsL--Vk&export=download&confirm=t' },
        @{ Name = 'RAW-FABRID.zip'; Url = 'https://data.mendeley.com/public-api/zip/db6g85xsyg/download/1' }
    )
    foreach ($archive in $archives) {
        $path = "downloads/$($archive.Name)"
        if (Test-Path -LiteralPath $path) { continue }
        $part = "$path.part"
        $partName = Split-Path -Leaf $part
        Write-Status 'download' "Waiting for $($archive.Name)."
        while ((-not (Test-Path -LiteralPath $path)) -and
               (Get-CimInstance Win32_Process -Filter "Name='curl.exe'" |
                Where-Object { $_.CommandLine -like "*$partName*" })) {
            Start-Sleep -Seconds 30
        }
        if (Test-Path -LiteralPath $path) { continue }
        $curlArgs = @('-fSL', '--retry', '8', '--retry-all-errors', '--speed-limit', '8192',
                      '--speed-time', '60', '--continue-at', '-', '--output', $part, $archive.Url)
        & curl.exe @curlArgs 2> "logs/continuation-$($archive.Name).log"
        if ($LASTEXITCODE -ne 0) { throw "Transfer failed for $($archive.Name) with code $LASTEXITCODE" }
        Move-Item -LiteralPath $part -Destination $path
    }
    Write-Status 'benchmark' 'Verifying all restored hashes, then running the full V4 and V3 validation.'
    Invoke-Python @('scripts/run_patchcore_pipeline.py', '--run-name', $RunName) 'logs/continuation-pipeline.log'
    Write-Status 'complete' "Final test and CPU benchmark saved under results/$RunName."
} catch {
    Write-Status 'error' $_.Exception.Message
    exit 1
}
