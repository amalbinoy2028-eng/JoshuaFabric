param([switch]$SkipCompleted)

$ErrorActionPreference = 'Stop'
$root = 'runs/phase7'
$selected = Get-Content "$root/evaluation/training_comparison.json" -Raw | ConvertFrom-Json
$full = $selected.scores.($selected.selected).'threshold'
$mobile = $selected.scores.mobile.threshold
$baseline = Get-Content "$root/inference_experiments/phase6/scores.json" -Raw | ConvertFrom-Json
$tile = $baseline.modes.fusion.'7'.threshold
$reference = 'runs/phase6_rolls/stain_pattern/epoch1.pt'
$classifier = 'models/experiments/classifier_c2_d0_resume36/best.pt'
$configs = @(
    @{name='nano_full'; mode='phase4-nano'; cutoff=$full; checkpoint=$selected.checkpoint},
    @{name='nano_fusion'; mode='phase4-nano'; cutoff=$tile; checkpoint=$reference; tiles=$true},
    @{name='mobile'; mode='phase4-mobile'; cutoff=$mobile}
)
foreach ($clip in @('fabric stain','pant dirt','shirt ink')) {
    foreach ($config in $configs) {
        $out = "$root/live_validation/$($clip.Replace(' ','_'))/$($config.name)"
        if ($SkipCompleted -and (Test-Path "$out/inspection_summary.json")) { continue }
        $cutoff = ([double]$config.cutoff).ToString('R',[cultureinfo]::InvariantCulture)
        $options = @('scripts/live_inspection.py','--source',"video/$clip.mp4",'--roll',"PHASE7-$clip",
            '--classifier-checkpoint',$classifier,'--output',$out,'--device','cuda',
            '--localizer-mode',$config.mode,'--grouped-dev-preprocessing',
            '--detector-score-threshold',$cutoff,'--headless','--pace-video')
        if ($config.ContainsKey('checkpoint')) { $options += @('--detector-checkpoint',$config.checkpoint) }
        if ($config.ContainsKey('tiles')) { $options += '--nano-tiles' }
        & .\.venv\Scripts\python.exe @options
        if ($LASTEXITCODE -ne 0) { throw "Replay failed for $clip $($config.name)" }
    }
}
