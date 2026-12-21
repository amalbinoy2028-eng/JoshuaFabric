param(
    [Parameter(Mandatory = $true)]
    [string]$CandidateEpoch,
    [ValidateSet('stain_pattern', 'combined', 'control')]
    [string]$CandidateArm = 'stain_pattern'
)

$ErrorActionPreference = 'Stop'
$runRoot = 'runs/phase6_rolls'
$comparison = Get-Content "$runRoot/matched_roll_alerts.json" -Raw | ConvertFrom-Json
$checkpoint = "$runRoot/$CandidateArm/$CandidateEpoch.pt"
$candidate = $comparison."$CandidateArm $CandidateEpoch".'0.05'
if (-not $candidate -or -not (Test-Path -LiteralPath $checkpoint)) {
    throw "No scored stain checkpoint for $CandidateEpoch"
}
$classifier = 'models/experiments/classifier_c2_d0_resume36/best.pt'
$modes = @(
    @{ name = 'nano_frozen'; mode = 'phase4-nano'; threshold = $comparison.'Frozen Nano'.'0.05'.threshold },
    @{ name = "nano_${CandidateArm}_$CandidateEpoch"; mode = 'phase4-nano'; threshold = $candidate.threshold; checkpoint = $checkpoint },
    @{ name = "nano_${CandidateArm}_${CandidateEpoch}_d1"; mode = 'phase4-nano'; threshold = $candidate.threshold; checkpoint = $checkpoint
       classifier = 'models/experiments/classifier_c2_d1_garment_resume24/best.pt' },
    @{ name = 'mobile'; mode = 'phase4-mobile'; threshold = $comparison.'Frozen Mobile'.'0.05'.threshold },
    @{ name = 'unet'; mode = 'unet' },
    @{ name = 'patchcore'; mode = 'patchcore' }
)
foreach ($model in $modes) {
    $output = "$runRoot/replay/$($model.name)"
    if (Test-Path "$output/inspection_summary.json") { continue }
    $modelClassifier = if ($model.ContainsKey('classifier')) { $model.classifier } else { $classifier }
    $options = @('scripts/live_inspection.py', '--source', "$runRoot/staged_720p_replay.mp4",
        '--roll', 'PHASE6-STAGED', '--device', 'cuda', '--localizer-mode', $model.mode,
        '--classifier-checkpoint', $modelClassifier, '--pace-video', '--headless', '--output', $output)
    if ($model.ContainsKey('threshold')) {
        $options += @('--grouped-dev-preprocessing', '--detector-score-threshold',
            ([double]$model.threshold).ToString('R', [cultureinfo]::InvariantCulture))
    }
    if ($model.ContainsKey('checkpoint')) {
        $options += @('--detector-checkpoint', $model.checkpoint)
    }
    & .\.venv\Scripts\python.exe @options
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $($model.name)" }
}
