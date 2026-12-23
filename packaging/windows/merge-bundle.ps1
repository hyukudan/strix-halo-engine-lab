<#
.SYNOPSIS
Combines a Windows CUDA Qwen ZIP and a Windows CUDA DS41 ZIP into one unified CUDA bundle.

.DESCRIPTION
Extracts both archives into a temporary staging directory, verifies that shared files match
(allowing shared core executables in bin\ when both archives come from the same git revision),
merges share\strix\support\ metadata (executables-cuda.txt, without-help-cuda.txt, cuda-archs.txt,
server.json, and build-cuda.txt), and writes strix-cuda-<ver>-windows-<arch>.zip plus its .sha256.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File packaging\windows\merge-bundle.ps1 `
    -QwenZip build-qwen\strix-cuda-qwen-0.1.0-windows-x86_64.zip `
    -Ds41Zip build-ds41\strix-cuda-ds41-0.1.0-windows-x86_64.zip `
    -OutDir build-all
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$QwenZip,
    [Parameter(Mandatory)][string]$Ds41Zip,
    [Parameter(Mandatory)][string]$OutDir,
    [string]$PackageName = '',
    [switch]$AllowDifferentRevisions
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem

$QwenZip = [IO.Path]::GetFullPath($QwenZip)
$Ds41Zip = [IO.Path]::GetFullPath($Ds41Zip)
$OutDir = [IO.Path]::GetFullPath($OutDir)
if (-not (Test-Path -LiteralPath $QwenZip -PathType Leaf)) { throw "missing Qwen ZIP: $QwenZip" }
if (-not (Test-Path -LiteralPath $Ds41Zip -PathType Leaf)) { throw "missing DS41 ZIP: $Ds41Zip" }

if ($PackageName -eq '') {
    $base = [IO.Path]::GetFileNameWithoutExtension($QwenZip)
    if ($base -match '^strix-cuda-qwen-(.+)$') {
        $PackageName = "strix-cuda-$($Matches[1])"
    } else {
        $PackageName = 'strix-cuda-windows-x86_64'
    }
}

function Get-SingleRoot([string]$extractDir) {
    $children = @(Get-ChildItem -LiteralPath $extractDir)
    if ($children.Count -eq 1 -and $children[0].PSIsContainer) {
        return $children[0].FullName
    }
    return $extractDir
}

function Get-ReceiptField([string]$path, [string]$field) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $null }
    foreach ($line in (Get-Content -LiteralPath $path)) {
        if ($line -match "^$([regex]::Escape($field)):\s*(.+)$") { return $Matches[1].Trim() }
    }
    return $null
}

function Merge-UniqueLines([string]$existingPath, [string]$incomingPath) {
    $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    $lines = [Collections.Generic.List[string]]::new()
    foreach ($p in @($existingPath, $incomingPath)) {
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { continue }
        foreach ($raw in (Get-Content -LiteralPath $p)) {
            $line = $raw.Trim()
            if ($line -and $seen.Add($line)) { $lines.Add($line) }
        }
    }
    if ($lines.Count -eq 0) { return '' }
    return ($lines -join "`n") + "`n"
}

function Merge-BuildReceipt([string]$existingPath, [string]$incomingPath) {
    $header = [Collections.Generic.List[string]]::new()
    $archs = [Collections.Generic.List[string]]::new()
    $archSeen = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    $exes = [Collections.Generic.List[string]]::new()
    $exeSeen = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    $qualLine = $null
    $first = $true
    foreach ($p in @($existingPath, $incomingPath)) {
        $section = ''
        foreach ($line in (Get-Content -LiteralPath $p)) {
            if ($line -eq 'archs:') { $section = 'archs'; continue }
            if ($line -eq 'executables:') { $section = 'executables'; continue }
            if ($line.StartsWith('qualified:')) { $section = ''; $qualLine = $line; continue }
            if ($section -eq 'archs' -and $line -match '^\s+(.+)$') {
                if ($archSeen.Add($Matches[1])) { $archs.Add($line) }
            } elseif ($section -eq 'executables' -and $line -match '^\s+(.+)$') {
                if ($exeSeen.Add($Matches[1])) { $exes.Add($line) }
            } elseif ($first) {
                if ($line -match '^build-mode:') { $header.Add('build-mode: cuda-all') }
                else { $header.Add($line) }
            }
        }
        $first = $false
    }
    $out = [Collections.Generic.List[string]]::new()
    foreach ($l in $header) { $out.Add($l) }
    if ($archs.Count -gt 0) { $out.Add('archs:'); foreach ($l in $archs) { $out.Add($l) } }
    if ($qualLine) { $out.Add($qualLine) }
    if ($exes.Count -gt 0) { $out.Add('executables:'); foreach ($l in $exes) { $out.Add($l) } }
    return ($out -join "`n") + "`n"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$work = Join-Path $OutDir ('.strix-merge-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
try {
    $qwenDir = Join-Path $work 'qwen'
    $ds41Dir = Join-Path $work 'ds41'
    $stageParent = Join-Path $work 'stage'
    $stageRoot = Join-Path $stageParent $PackageName
    [IO.Compression.ZipFile]::ExtractToDirectory($QwenZip, $qwenDir)
    [IO.Compression.ZipFile]::ExtractToDirectory($Ds41Zip, $ds41Dir)
    $qwenRoot = Get-SingleRoot $qwenDir
    $ds41Root = Get-SingleRoot $ds41Dir

    $qwenReceipt = Join-Path $qwenRoot 'share\strix\support\build-cuda.txt'
    $ds41Receipt = Join-Path $ds41Root 'share\strix\support\build-cuda.txt'
    $qwenRev = Get-ReceiptField $qwenReceipt 'revision'
    $ds41Rev = Get-ReceiptField $ds41Receipt 'revision'
    $sameRev = ($qwenRev -and $ds41Rev -and ($qwenRev -ieq $ds41Rev))
    if ((-not $AllowDifferentRevisions) -and $qwenRev -and $ds41Rev -and (-not $sameRev)) {
        throw "cannot merge bundles from different revisions: qwen=$qwenRev ds41=$ds41Rev"
    }

    # Copy all Qwen files as the base.
    foreach ($file in (Get-ChildItem -LiteralPath $qwenRoot -File -Recurse)) {
        $rel = $file.FullName.Substring($qwenRoot.Length + 1)
        $dst = Join-Path $stageRoot $rel
        New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
        [IO.File]::Copy($file.FullName, $dst, $true)
    }

    $mergeLineFiles = @(
        'share\strix\support\executables-cuda.txt',
        'share\strix\support\without-help-cuda.txt',
        'share\strix\support\cuda-archs.txt'
    )

    # Merge DS41 files on top.
    foreach ($file in (Get-ChildItem -LiteralPath $ds41Root -File -Recurse)) {
        $rel = $file.FullName.Substring($ds41Root.Length + 1)
        $dst = Join-Path $stageRoot $rel
        if (-not (Test-Path -LiteralPath $dst -PathType Leaf)) {
            New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
            [IO.File]::Copy($file.FullName, $dst, $true)
            continue
        }
        if ($mergeLineFiles -contains $rel) {
            $merged = Merge-UniqueLines $dst $file.FullName
            [IO.File]::WriteAllText($dst, $merged, [Text.UTF8Encoding]::new($false))
            continue
        }
        if ($rel -ieq 'share\strix\support\server.json') {
            $existingMeta = Get-Content -LiteralPath $dst -Raw | ConvertFrom-Json
            $incomingMeta = Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json
            if ((-not $existingMeta.health) -and $incomingMeta.health) {
                [IO.File]::Copy($file.FullName, $dst, $true)
            }
            continue
        }
        if ($rel -ieq 'share\strix\support\build-cuda.txt') {
            $qwenMode = Get-ReceiptField $dst 'build-mode'
            $ds41Mode = Get-ReceiptField $file.FullName 'build-mode'
            if ($qwenMode -and ($qwenMode -ine 'cuda-all')) {
                [IO.File]::Copy($dst, (Join-Path $stageRoot "share\strix\support\build-$qwenMode.txt"), $true)
            }
            if ($ds41Mode -and ($ds41Mode -ine 'cuda-all')) {
                [IO.File]::Copy($file.FullName, (Join-Path $stageRoot "share\strix\support\build-$ds41Mode.txt"), $true)
            }
            $mergedReceipt = Merge-BuildReceipt $dst $file.FullName
            [IO.File]::WriteAllText($dst, $mergedReceipt, [Text.UTF8Encoding]::new($false))
            continue
        }
        $dstHash = (Get-FileHash -LiteralPath $dst).Hash
        $srcHash = (Get-FileHash -LiteralPath $file.FullName).Hash
        if ($dstHash -eq $srcHash) { continue }
        # Shared core executables under bin\ compiled in separate build trees may differ in PE timestamp/PDB path.
        if (($sameRev -or $AllowDifferentRevisions) -and $rel.StartsWith('bin\', [StringComparison]::OrdinalIgnoreCase)) {
            continue
        }
        throw "conflicting file in merged CUDA bundle: $rel"
    }

    $outZip = Join-Path $OutDir ($PackageName + '.zip')
    if (Test-Path -LiteralPath $outZip) { Remove-Item -LiteralPath $outZip -Force }
    [IO.Compression.ZipFile]::CreateFromDirectory($stageParent, $outZip, [IO.Compression.CompressionLevel]::Optimal, $false)
    $zipHash = (Get-FileHash -LiteralPath $outZip -Algorithm SHA256).Hash.ToLowerInvariant()
    [IO.File]::WriteAllText($outZip + '.sha256', "$zipHash  $PackageName.zip`n", [Text.UTF8Encoding]::new($false))
    Write-Host "merged: $outZip"
} finally {
    if (Test-Path -LiteralPath $work) { Remove-Item -LiteralPath $work -Recurse -Force }
}
