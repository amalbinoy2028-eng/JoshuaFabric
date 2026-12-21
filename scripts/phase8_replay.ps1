param([switch]$SkipCompleted,[switch]$Warm,[switch]$RoiOnly)
$ErrorActionPreference = 'Stop'
$root = 'runs/phase8'
$deadline = (Get-Date).AddMinutes(10)
while (-not (Test-Path "$root/development_exact.json")) {
    if ((Get-Date) -gt $deadline) { throw 'Exact Mobile calibration expired' }
    Start-Sleep -Seconds 5
}
$dev = Get-Content "$root/development_exact.json" -Raw | ConvertFrom-Json
$roi = ($dev.roi_normalized | ForEach-Object { ([double]$_).ToString('R',[cultureinfo]::InvariantCulture) }) -join ','
$classifier = 'models/experiments/classifier_c2_d0_resume36/best.pt'
$nano = 'runs/phase6_rolls/stain_pattern/epoch1.pt'
$configs = @()
foreach ($model in @('nano','mobile')) {
    $base = $dev.modes."${model}_roi"
    $half = $dev.modes."${model}_roi_fp16"
    $amp = $null -ne $half.threshold -and $half.iou50 -ge ($base.iou50-2) -and
           $half.clean_alerts -eq $base.clean_alerts -and
           $half.mean_proposal_ms.dev_spot -lt (.9*$base.mean_proposal_ms.dev_spot)
    $configs += @{name="${model}_full";model=$model;metrics=$dev.modes."${model}_full";roi=$false;amp=$false}
    $configs += @{name="${model}_roi";model=$model;metrics=$(if($amp){$half}else{$base});roi=$true;amp=$amp}
}
foreach ($clip in @('fabric stain','pant dirt','shirt ink')) {
    foreach ($config in $configs) {
        if ($RoiOnly -and -not $config.roi) { continue }
        $folder = if ($Warm) { 'replay_warm' } else { 'replay' }
        $out = "$root/$folder/$($clip.Replace(' ','_'))/$($config.name)"
        if ($SkipCompleted -and (Test-Path "$out/inspection_summary.json")) { continue }
        $cutoff = ([double]$config.metrics.threshold).ToString('R',[cultureinfo]::InvariantCulture)
        $options = @('scripts/live_inspection.py','--source',"video/$clip.mp4",'--roll',"PHASE8-$clip",
            '--classifier-checkpoint',$classifier,'--output',$out,'--device','cuda',
            '--localizer-mode',"phase4-$($config.model)",'--grouped-dev-preprocessing',
            '--detector-score-threshold',$cutoff,'--headless','--pace-video','--fast-path')
        if ($config.model -eq 'nano') { $options += @('--detector-checkpoint',$nano) }
        else { $options += @('--mobile-score-floor','0.001') }
        if ($config.roi) { $options += @('--roi',$roi) }
        if ($config.amp) { $options += '--fp16' }
        if ($Warm) { $options += @('--warmup','--batch-evidence') }
        & .\.venv\Scripts\python.exe @options
        if ($LASTEXITCODE -ne 0) { throw "Replay failed for $clip $($config.name)" }
    }
}
Write-Output 'Phase 8 replay complete'
