#requires -Version 7.2
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$Prompt,
    [string]$ModelDir = 'E:\models\MAGI-2-NVFP4',
    [string]$Encoder,
    [string]$Vae,
    [string]$BinDir,
    [string]$WorkDir = './magi2-output',
    [ValidateRange(1,2147483647)][int]$Device = 1,
    [int]$Width = 512, [int]$Height = 512, [int]$Frames = 17,
    [ValidateRange(1,2147483647)][int]$Steps = 16
)
$ErrorActionPreference = 'Stop'
if ($Width -le 0 -or $Height -le 0 -or $Width % 16 -or $Height % 16 -or
    $Frames -lt 5 -or ($Frames - 1) % 4) {
    throw 'Use positive multiples of 16 for dimensions and 4n+1 frames (at least 5).'
}

function Find-Program([string]$Name) {
    if ($BinDir) {
        $path = Join-Path $BinDir "$Name.exe"
        if (Test-Path -LiteralPath $path -PathType Leaf) { return (Get-Item -LiteralPath $path).FullName }
    }
    return (Get-Command $Name -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
}

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with $LASTEXITCODE" }
}

$ModelDir = (Get-Item -LiteralPath $ModelDir).FullName
$WorkDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($WorkDir)
foreach ($root in @($ModelDir, 'E:\models')) {
    if (($WorkDir.TrimEnd('\') + '\').StartsWith($root.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Choose a work directory outside the model store.'
    }
}
if (!$Vae) { $Vae = Join-Path $ModelDir 'turbovaed.safetensors' }
$Vae = (Get-Item -LiteralPath $Vae).FullName
$index = Join-Path $ModelDir 'model.safetensors.index.json'
$manifest = Get-Content -LiteralPath $index -Raw | ConvertFrom-Json -AsHashtable
if (!$manifest.weight_map.Count) { throw "Missing weight_map in $index" }
$bf16 = Join-Path $WorkDir 'encoder-bf16.gguf'
$convert = !(Test-Path -LiteralPath $bf16 -PathType Leaf)
if ($convert) {
    if (!$Encoder) {
        $files = @(Get-ChildItem -LiteralPath $ModelDir -File -Filter '*.gguf')
        if ($files.Count -ne 1) { throw 'Specify -Encoder with the K-quant text GGUF path.' }
        $Encoder = $files[0].FullName
    }
    $Encoder = (Get-Item -LiteralPath $Encoder).FullName
    $converter = Find-Program gguf_kquant_to_bf16
}
$exporter = Find-Program strix-magi2-prompt-export
$runner = Find-Program strix-magi2-t2v
$ffmpeg = Find-Program ffmpeg
$ffprobe = Find-Program ffprobe
$helpText = (Invoke-Checked $runner @('--help')) -join "`n"
$options = @()
foreach ($flag in '--cache-vram-gib','--cache-ram-gib','--io-threads','--stats') {
    if ($helpText -notmatch "(?<![\w-])$flag(?![\w-])") {
        Write-Warning "Runner help omits $flag. Skipping it."
        continue
    }
    $options += $flag
    if ($flag -eq '--io-threads') { $options += '8' }
    elseif ($flag -ne '--stats') { $options += 'auto' }
}

$run = Join-Path $WorkDir ([guid]::NewGuid().ToString('N'))
$stage = Join-Path $run 'model'
[void][IO.Directory]::CreateDirectory($run)
Write-Host "Run directory $run"
$config = Join-Path $ModelDir 'magi2.json'
if (Test-Path -LiteralPath $config -PathType Leaf) {
    # The complete native layout needs no overlay or link privileges.
    $stage = $ModelDir
} else {
    [void][IO.Directory]::CreateDirectory($stage)
    Copy-Item -LiteralPath $index -Destination $stage
    foreach ($file in ($manifest.weight_map.Values | Sort-Object -Unique)) {
        if ($file -cnotmatch '^[a-zA-Z0-9_.-]+\.safetensors$') { throw "Invalid shard name $file" }
        $source = (Get-Item -LiteralPath (Join-Path $ModelDir $file)).FullName
        New-Item -ItemType SymbolicLink -Path (Join-Path $stage $file) -Target $source | Out-Null
    }
    # Native architecture and sampling defaults from the T2V fixture.
    @"
{
  "arch_config":{"moe_config":{"num_heads":16,"num_experts":256,"top_k":8,"route_scale":5.16},
    "num_layers":40,"video_in_channels":48,"audio_in_channels":64,
    "mhc_config":{"num_stream":4},"use_multimodal_rope":true},
  "evaluation_config":{"num_inference_steps":16,"shift":7,"audio_shift":3,
    "data_proxy_config":{"audio_latent_fps":43.066,"time_pos_fps":5}}
}
"@ | Set-Content -LiteralPath (Join-Path $stage 'magi2.json') -Encoding utf8NoBOM
}

if ($convert) {
    $temp = Join-Path $run 'encoder.partial.gguf'
    Invoke-Checked $converter @($Encoder,$temp)
    if ((Get-Item -LiteralPath $temp).Length -eq 0) { throw 'Empty conversion output' }
    [IO.File]::Move($temp,$bf16)
}
$features = Join-Path $run 'prompt.f32'
$rgb = Join-Path $run 'video.rgb'
$mp4 = Join-Path $run 'clip.mp4'
Invoke-Checked $exporter @('--device',$Device,'--model',$bf16,'--prompt',$Prompt,'--out',$features)
$job = @('--device',$Device,'--model-dir',$stage,'--turbo-vaed',$Vae,'--prompt-features',$features,
         '--width',$Width,'--height',$Height,'--frames',$Frames,'--steps',$Steps,'--out',$rgb)
Invoke-Checked $runner ($job + $options)
if ((Get-Item -LiteralPath $rgb).Length -ne 3L * $Width * $Height * $Frames) { throw 'Wrong RGB byte count' }
Invoke-Checked $ffmpeg @('-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',"${Width}x$Height",
    '-framerate','25','-i',$rgb,'-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',$mp4)
$probe = Invoke-Checked $ffprobe @('-v','error','-select_streams','v:0','-count_frames',
    '-show_entries','stream=width,height,nb_read_frames,avg_frame_rate','-of','json',$mp4) | ConvertFrom-Json
$stream = $probe.streams[0]
if ($stream.width -ne $Width -or $stream.height -ne $Height -or
    $stream.nb_read_frames -ne "$Frames" -or $stream.avg_frame_rate -ne '25/1') {
    throw 'Unexpected MP4 dimensions, frame count or rate'
}

# Inspect decoded luma, including every adjacent pair. The first YDIF has no predecessor.
$lines = Invoke-Checked $ffmpeg @('-v','error','-xerror','-i',$mp4,'-vf',
    'signalstats,metadata=print:file=-','-f','null','-')
$lines | Set-Content -LiteralPath (Join-Path $run 'frames.txt')
$count = 0
foreach ($line in $lines) {
    if ($line -match '^frame:') { $low = $high = $null }
    if ($line -match '^lavfi\.signalstats\.YLOW=(.+)$') { $low = [double]$Matches[1] }
    if ($line -match '^lavfi\.signalstats\.YHIGH=(.+)$') { $high = [double]$Matches[1] }
    if ($line -match '^lavfi\.signalstats\.YDIF=(.+)$') {
        if ($null -eq $low -or $null -eq $high -or $high - $low -lt 2) { throw "Blank or low contrast frame $count" }
        if ($count -gt 0 -and [double]$Matches[1] -lt 0.1) { throw "No detectable motion at frame $count" }
        $count++
    }
}
if ($count -ne $Frames) { throw "Incomplete frame analysis ($count of $Frames)" }
Write-Host "Verified $count frames at 25 fps in $mp4"
