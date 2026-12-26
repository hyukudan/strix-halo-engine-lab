<#
.SYNOPSIS
Combines two or more Windows CUDA family ZIP archives into one unified CUDA bundle.

.DESCRIPTION
Extracts all input archives into a temporary staging directory, verifies that shared files match
(allowing shared core executables in bin\ when archives come from the same git revision),
merges share\strix\support\ metadata (executables-*.txt, without-help-*.txt, cuda-archs.txt,
server.json, and build-cuda.txt), and writes strix-cuda-<ver>-windows-<arch>.zip plus its .sha256.

Supports both the generalized -Archives list (any number of CUDA family ZIPs) and the
backwards-compatible -QwenZip / -Ds41Zip parameters.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File packaging\windows\merge-bundle.ps1 `
    -Archives build-qwen\strix-cuda-qwen-0.1.0-windows-x86_64.zip, `
              build-ds41\strix-cuda-ds41-0.1.0-windows-x86_64.zip, `
              build-full\strix-cuda-full-0.1.0-windows-x86_64.zip `
    -OutDir build-all

.EXAMPLE
powershell -ExecutionPolicy Bypass -File packaging\windows\merge-bundle.ps1 `
    -QwenZip build-qwen\strix-cuda-qwen-0.1.0-windows-x86_64.zip `
    -Ds41Zip build-ds41\strix-cuda-ds41-0.1.0-windows-x86_64.zip `
    -OutDir build-all
#>
[CmdletBinding()]
param(
    [string[]]$Archives = @(),
    [string]$QwenZip = '',
    [string]$Ds41Zip = '',
    [Parameter(Mandatory)][string]$OutDir,
    [string]$PackageName = '',
    [switch]$AllowDifferentRevisions
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem

$inputArchives = [Collections.Generic.List[string]]::new()
if ($QwenZip -ne '') {
    $full = [IO.Path]::GetFullPath($QwenZip)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) { throw "missing Qwen ZIP: $full" }
    $inputArchives.Add($full)
}
if ($Ds41Zip -ne '') {
    $full = [IO.Path]::GetFullPath($Ds41Zip)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) { throw "missing DS41 ZIP: $full" }
    $inputArchives.Add($full)
}
foreach ($arch in $Archives) {
    if ([string]::IsNullOrWhiteSpace($arch)) { continue }
    $full = [IO.Path]::GetFullPath($arch)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) { throw "missing CUDA archive: $full" }
    $inputArchives.Add($full)
}
if ($inputArchives.Count -lt 2) {
    throw "merge-bundle.ps1 requires at least two archives via -Archives or -QwenZip/-Ds41Zip (got $($inputArchives.Count))"
}

$OutDir = [IO.Path]::GetFullPath($OutDir)

if ($PackageName -eq '') {
    $base = [IO.Path]::GetFileNameWithoutExtension($inputArchives[0])
    if ($base -match '^strix-cuda-[a-z0-9_-]+-(\d+\..+)$') {
        $PackageName = "strix-cuda-$($Matches[1])"
    } elseif ($base -match '^strix-cuda-[a-z0-9]+-(.+)$') {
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
    $roots = [Collections.Generic.List[string]]::new()
    $revs = [Collections.Generic.List[string]]::new()
    $baseRev = $null
    $sameRev = $true
    for ($i = 0; $i -lt $inputArchives.Count; $i++) {
        $extractDir = Join-Path $work "archive-$i"
        [IO.Compression.ZipFile]::ExtractToDirectory($inputArchives[$i], $extractDir)
        $root = Get-SingleRoot $extractDir
        $roots.Add($root)
        $receiptPath = Join-Path $root 'share\strix\support\build-cuda.txt'
        $rev = Get-ReceiptField $receiptPath 'revision'
        $revs.Add($rev)
        if ($rev) {
            if ($null -eq $baseRev) {
                $baseRev = $rev
            } elseif ($rev -ine $baseRev) {
                $sameRev = $false
                if (-not $AllowDifferentRevisions) {
                    throw "cannot merge bundles from different revisions: base=$baseRev archive[$i]=$rev"
                }
            }
        }
    }
    if ($null -eq $baseRev) { $sameRev = $false }

    $stageParent = Join-Path $work 'stage'
    $stageRoot = Join-Path $stageParent $PackageName

    # Copy all files from the first archive as the base.
    $baseRoot = $roots[0]
    foreach ($file in (Get-ChildItem -LiteralPath $baseRoot -File -Recurse)) {
        $rel = $file.FullName.Substring($baseRoot.Length + 1)
        $dst = Join-Path $stageRoot $rel
        New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
        [IO.File]::Copy($file.FullName, $dst, $true)
    }

    $mergeLineFiles = @(
        'share\strix\support\executables-cuda.txt',
        'share\strix\support\without-help-cuda.txt',
        'share\strix\support\executables-core.txt',
        'share\strix\support\without-help-core.txt',
        'share\strix\support\executables-tools.txt',
        'share\strix\support\without-help-tools.txt',
        'share\strix\support\cuda-archs.txt'
    )

    # Merge each remaining archive on top.
    for ($i = 1; $i -lt $roots.Count; $i++) {
        $curRoot = $roots[$i]
        foreach ($file in (Get-ChildItem -LiteralPath $curRoot -File -Recurse)) {
            $rel = $file.FullName.Substring($curRoot.Length + 1)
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
                $existingMode = Get-ReceiptField $dst 'build-mode'
                $incomingMode = Get-ReceiptField $file.FullName 'build-mode'
                if ($existingMode -and ($existingMode -ine 'cuda-all')) {
                    [IO.File]::Copy($dst, (Join-Path $stageRoot "share\strix\support\build-$existingMode.txt"), $true)
                }
                if ($incomingMode -and ($incomingMode -ine 'cuda-all')) {
                    [IO.File]::Copy($file.FullName, (Join-Path $stageRoot "share\strix\support\build-$incomingMode.txt"), $true)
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
