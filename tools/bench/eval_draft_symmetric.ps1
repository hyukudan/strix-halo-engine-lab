#requires -Version 7.0
<#
.SYNOPSIS
Compare one exported Nano draft against a fresh target-only decode on GPU 0.
.EXAMPLE
./eval_draft_symmetric.ps1 -DryRun -Draft ./dflash_k4_big.mxfp4.bin
.DESCRIPTION
Pass -Runner, -Model, -PromptFile and -Draft for live use. GRU exports include
draft_v8_fp16.bin and draft_v9_v2_{fp16,mxfp4}.bin with sibling JSON manifests.
DFlash exports dflash_k4_big.{fp16,mxfp4}.bin are self-contained.
Full sweeps require a runner supporting K=4 and the selected draft CLI.
For older GRU runners use -NoSpecTiming -MaxK 3. Timing is always symmetric.
Keep private logs and results outside the checkout.
#>
param(
    [switch]$DryRun,
    [string]$Runner = './strix-nemochonk-run.exe',
    [string]$Model = './model',
    [string]$PromptFile = './prompt_ids.txt',
    [string]$Draft = './draft_v8_fp16.bin',
    [string]$OutputDir = (Join-Path ([IO.Path]::GetTempPath()) "draft-eval-$([guid]::NewGuid())"),
    [ValidateRange(1,4)][int]$MaxK = 4,
    [ValidateRange(2,2147483647)][int]$Tokens = 256,
    [ValidateRange(1,2147483647)][int]$Context = 10240,
    [ValidateSet('exact','fast','turbo')][string]$Profile = 'turbo',
    [switch]$NoSpecTiming,
    [string]$DFlashDraftFlag = '--dflash-draft',
    [string]$DFlashKFlag = '--dflash-k'
)
$ErrorActionPreference = 'Stop'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$Profile = $Profile.ToLowerInvariant()
$base = @('--model', $Model, '--prompt-ids-file', $PromptFile, '--ctx', "$Context",
          '--tokens', "$Tokens", '--profile', $Profile)
if (!$NoSpecTiming) { $base += '--spec-timing' }

$required = @($Runner, $Model, $PromptFile, $Draft)
if ([IO.Path]::GetFileName($Draft) -match '^dflash_') {
    $spec = @($DFlashDraftFlag, $Draft, $DFlashKFlag)
    $route = 'DFlash'
} else {
    $spec = @('--eagle3-draft', $Draft, '--eagle3-k')
    $route = 'EAGLE-3'
    $required += [IO.Path]::ChangeExtension($Draft, 'json')
}

"CUDA_DEVICE_ORDER=$env:CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES=$env:CUDA_VISIBLE_DEVICES"
if (!$DryRun) {
    foreach ($path in $required) {
        if (!(Test-Path -LiteralPath $path)) { throw "Missing $path" }
    }
    New-Item -ItemType Directory -Path $OutputDir | Out-Null
    "Results in $OutputDir"
}

$rows = @()
foreach ($k in 0..$MaxK) {
    $cmd = $base.Clone()
    if ($k) { $cmd += $spec + "$k" }
    else { $cmd += '--target-only' }
    if ($DryRun) {
        (@($Runner) + $cmd | ForEach-Object { if ($_ -match '\s') { '"{0}"' -f $_ } else { $_ } }) -join ' '
        continue
    }

    $log = Join-Path $OutputDir "k$k.log"
    & $Runner @cmd *> $log
    if ($LASTEXITCODE) { throw "Runner failed ($LASTEXITCODE) in $log" }
    $raw = Get-Content -LiteralPath $log -Raw
    if ($raw -notmatch "(?m)^Profile: $Profile\b" -or
        $raw -notmatch '(?m)^Device 0: ([^\r\n]+)') { throw "Unexpected profile or device in $log" }
    $device = $Matches[1]
    if ($raw -notmatch '(?m)^Decode:.*\((\d+(?:\.\d+)?) tok/s\)') { throw "Missing decode rate in $log" }
    $rate = [double]::Parse($Matches[1], [cultureinfo]::InvariantCulture)
    if ($raw -notmatch '(?m)^Token IDs:([ 0-9]+)\r?$') { throw "Missing token IDs in $log" }
    $ids = $Matches[1].Trim() -split '\s+'
    if ($ids.Count -ne $Tokens) { throw "Expected $Tokens tokens in $log" }

    $alpha = $accepted = $drafted = $null
    if (!$k) {
        $reference = $ids
    } else {
        if ($raw -notmatch "(?m)^${route}: K=$k rounds=\d+ drafted=(\d+) accepted=(\d+)\b") {
            throw "Missing $route K=$k counts in $log"
        }
        $drafted = [long]$Matches[1]
        $accepted = [long]$Matches[2]
        if (!$drafted -or $accepted -gt $drafted) { throw "Invalid counts in $log" }
        $alpha = $accepted / $drafted
    }
    $matched = 0
    for ($i = 0; $i -lt $Tokens; $i++) {
        if ($ids[$i] -eq $reference[$i]) { $matched++ }
    }
    $rows += [pscustomobject]@{
        k = $k
        arguments = $cmd
        device = $device
        accepted = $accepted
        drafted = $drafted
        alpha = $alpha
        matched = $matched
        parity = ($matched -eq $Tokens)
        tok_s = $rate
    }
    # Preserve completed measurements if a later K is unsupported.
    [ordered]@{
        runner = $Runner
        draft = $Draft
        CUDA_DEVICE_ORDER = $env:CUDA_DEVICE_ORDER
        CUDA_VISIBLE_DEVICES = $env:CUDA_VISIBLE_DEVICES
        results = $rows
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $OutputDir 'results.json')
}
if ($rows.parity -contains $false) { throw "Token mismatch. See $OutputDir" }
