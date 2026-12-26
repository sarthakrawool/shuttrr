<#
Shuttrr launcher for Windows 11 + WSL2 Ubuntu + NVIDIA CUDA.

Runs the Linux bootstrap inside WSL2 Ubuntu, opens the dashboard without
restarting a healthy engine, and runs the engine in the foreground until
Ctrl+C or exit. It never installs NVIDIA drivers or CUDA packages, never
downloads model weights, never submits jobs, and never stops another process.

Usage:
  powershell.exe -ExecutionPolicy Bypass -File scripts\windows\shuttrr.ps1 [options]

Options:
  -Distro NAME             WSL Ubuntu distro (default: default Ubuntu, or the only Ubuntu)
  -ShutterHome DIR         Absolute WSL Linux path (default: ~/.shutter inside WSL)
  -WeightsDir DIR          Absolute WSL Linux path with manually provisioned weights
  -Port N                  Loopback port (default 8484)
  -RuntimeRequirements P   Requirements file for the separate CUDA runtime venv
  -Check                   Run Windows host and WSL bootstrap prerequisite checks only
  -SkipGpuCheck            Skip NVIDIA host/WSL GPU diagnostics for this run
  -SkipBootstrap           Do not install/repair the engine; serve if it is installed
  -InstallPrereqs          Let the WSL bootstrap apt-install its documented prerequisites
  -NoBrowser               Do not open the dashboard in a browser
  -Help                    Show this help

Exit codes:
  0   healthy engine, check passed, or serve ended normally
  1   prerequisite, bootstrap, check, or serve failure
  2   port is occupied by a non-Shuttrr/unhealthy service; nothing was stopped
  3   port is free and the engine is installed (only with -SkipBootstrap)
  4   port is free and the engine is missing (only with -SkipBootstrap)
  64  invalid launcher option or path
#>

#Requires -Version 5.1

[CmdletBinding()]
param(
    [string]$Distro = '',
    [string]$ShutterHome = '',
    [string]$WeightsDir = '',
    [string]$Port = '8484',
    [string]$RuntimeRequirements = '',
    [switch]$Check,
    [switch]$SkipGpuCheck,
    [switch]$SkipBootstrap,
    [switch]$InstallPrereqs,
    [switch]$NoBrowser,
    [switch]$Help
)

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'

$script:WslExe = $null
$script:LastWslExit = -1
$script:LastBootstrapExit = -1
$script:WslRuntimeRequirements = ''
$script:DistroName = ''

function Show-Usage {
    $text = @'
Shuttrr launcher for Windows 11 + WSL2 Ubuntu + NVIDIA CUDA

Usage:
  powershell.exe -ExecutionPolicy Bypass -File scripts\windows\shuttrr.ps1 [options]

Options:
  -Distro NAME             WSL Ubuntu distro (default: default Ubuntu, or the only Ubuntu)
  -ShutterHome DIR         Absolute WSL Linux path (default: ~/.shutter inside WSL)
  -WeightsDir DIR          Absolute WSL Linux path with manually provisioned weights
  -Port N                  Loopback port (default 8484)
  -RuntimeRequirements P   Requirements file for the separate CUDA runtime venv
  -Check                   Run Windows host and WSL bootstrap prerequisite checks only
  -SkipGpuCheck            Skip NVIDIA host/WSL GPU diagnostics for this run
  -SkipBootstrap           Do not install/repair the engine; serve if it is installed
  -InstallPrereqs          Let the WSL bootstrap apt-install its documented prerequisites
  -NoBrowser               Do not open the dashboard in a browser
  -Help                    Show this help

What happens in normal mode:
  1. Probes 127.0.0.1:<Port> from inside the selected WSL distro.
  2. A healthy Shuttrr engine is opened in the browser without restarting it.
  3. An occupied/non-healthy port exits 2 and nothing is stopped or changed.
  4. A free port runs the idempotent WSL bootstrap unless -SkipBootstrap, then
     starts the engine in the foreground on 127.0.0.1:<Port> with --serve.

State, venvs and models stay on the Linux filesystem (under ~/.shutter by default).
The Windows repo is read-only source and is translated with wslpath. Model weights
must be provisioned manually under the Linux filesystem; this launcher never
downloads weights, never installs NVIDIA/CUDA drivers or packages, and never
submits jobs.

Exit codes:
  0 healthy/success, 1 failure, 2 port occupied/unhealthy, 3 free+engine installed
  (with -SkipBootstrap), 4 engine missing (with -SkipBootstrap), 64 usage error.
'@
    Write-Host $text
}

function Stop-WithError {
    param(
        [string]$Message,
        [int]$Code = 1
    )
    [Console]::Error.WriteLine("error: $Message")
    exit $Code
}

function Stop-WithUsage {
    param([string]$Message)
    [Console]::Error.WriteLine("error: $Message")
    [Console]::Error.WriteLine('Try: powershell.exe -ExecutionPolicy Bypass -File scripts\windows\shuttrr.ps1 -Help')
    exit 64
}

function ConvertFrom-WslText {
    param($Output)
    if ($null -eq $Output) { return '' }
    $parts = @()
    foreach ($item in @($Output)) {
        if ($null -ne $item) { $parts += [string]$item }
    }
    $text = [string]::Join("`n", $parts)
    $text = $text.Replace([string][char]0, '')
    $text = $text.TrimStart([char[]]@([char]0xFEFF))
    return $text
}

function Resolve-WslExe {
    $cmd = Get-Command -Name 'wsl.exe' -CommandType Application -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        $first = @($cmd)[0]
        if ($first.Source) { return [string]$first.Source }
        if ($first.Path) { return [string]$first.Path }
        if ($first.Definition) { return [string]$first.Definition }
    }
    if ($env:SystemRoot) {
        $candidate = Join-Path $env:SystemRoot 'System32\wsl.exe'
        if (Test-Path -LiteralPath $candidate) { return $candidate }
    }
    return $null
}

function Invoke-WslCapture {
    param(
        [string[]]$WslArguments,
        [switch]$MergeStderr
    )
    $out = @()
    try {
        if ($MergeStderr) {
            $out = @(& $script:WslExe @WslArguments 2>&1)
        } else {
            $out = @(& $script:WslExe @WslArguments 2>$null)
        }
        $script:LastWslExit = $LASTEXITCODE
    } catch {
        $script:LastWslExit = -1
        return @()
    }
    return $out
}

function Assert-WslLinuxDataPath {
    param(
        [string]$Name,
        [string]$Value
    )
    if ([string]::IsNullOrWhiteSpace($Value)) { return }
    if ($Value.Contains('\') -or $Value -match '^[A-Za-z]:' -or $Value.StartsWith('//')) {
        Stop-WithUsage "$Name must be an absolute WSL Linux path such as /home/you/.shutter, not a Windows path: $Value"
    }
    if (-not $Value.StartsWith('/')) {
        Stop-WithUsage "$Name must be an absolute WSL Linux path such as /home/you/.shutter (not a relative path): $Value"
    }
    if ($Value -eq '/' -or $Value -match '^/mnt(/|$)') {
        Stop-WithUsage "$Name must be on the Linux filesystem, not / or /mnt (Windows filesystem): $Value"
    }
    $parts = $Value.Split('/')
    if (($parts -contains '..') -or ($parts -contains '.')) {
        Stop-WithUsage "$Name must be a clean absolute WSL Linux path without . or .. segments: $Value"
    }
}

function Get-WslRegistryDefault {
    try {
        $rootPath = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss'
        if (-not (Test-Path -Path $rootPath)) { return $null }
        $root = Get-ItemProperty -Path $rootPath -ErrorAction SilentlyContinue
        if ($null -eq $root) { return $null }
        $defaultGuid = $null
        $prop = $root.PSObject.Properties['DefaultDistribution']
        if ($null -ne $prop) { $defaultGuid = [string]$prop.Value }
        if ([string]::IsNullOrWhiteSpace($defaultGuid)) { return $null }
        $keyPath = $rootPath + '\' + $defaultGuid
        $key = Get-ItemProperty -Path $keyPath -ErrorAction SilentlyContinue
        if ($null -eq $key) { return $null }
        $nameProp = $key.PSObject.Properties['DistributionName']
        if ($null -ne $nameProp) { return [string]$nameProp.Value }
    } catch {
        return $null
    }
    return $null
}

function Get-WslDistros {
    $distros = New-Object System.Collections.ArrayList

    $verboseRaw = Invoke-WslCapture -WslArguments @('--list', '--verbose')
    $verboseExit = $script:LastWslExit
    if ($verboseExit -eq 0) {
        $text = ConvertFrom-WslText $verboseRaw
        foreach ($line in ($text -split "`r?`n")) {
            if ($line -match '^\s*\*?\s*(?<name>\S.*?)\s{2,}(?<state>\S+)\s+(?<ver>\d+)\s*$') {
                $name = $Matches['name'].Trim()
                $ver = [int]$Matches['ver']
                if ($name -and ($name -notmatch '^NAME$') -and ($ver -ge 1) -and ($ver -le 9)) {
                    $isDefault = $line -match '^\s*\*'
                    $row = New-Object PSObject -Property @{
                        Name = $name
                        State = [string]$Matches['state']
                        Version = $ver
                        IsDefault = $isDefault
                    }
                    [void]$distros.Add($row)
                }
            }
        }
    }

    if ($distros.Count -eq 0) {
        $quietRaw = Invoke-WslCapture -WslArguments @('--list', '--quiet')
        $quietExit = $script:LastWslExit
        if ($quietExit -eq 0) {
            $text = ConvertFrom-WslText $quietRaw
            foreach ($line in ($text -split "`r?`n")) {
                $name = $line.Trim()
                if ($name -and ($name -notmatch '^NAME$')) {
                    $row = New-Object PSObject -Property @{
                        Name = $name
                        State = ''
                        Version = 0
                        IsDefault = $false
                    }
                    [void]$distros.Add($row)
                }
            }
        }
    }

    $result = @()
    foreach ($d in $distros) { $result += $d }
    return $result
}

function Show-WslDistros {
    param([object[]]$Distros)
    if (($null -eq $Distros) -or ($Distros.Count -eq 0)) {
        Write-Host '  (no WSL distributions found)'
        return
    }
    foreach ($d in $Distros) {
        $versionText = 'unknown'
        if ($d.Version -gt 0) { $versionText = [string]$d.Version }
        $defaultText = ''
        if ($d.IsDefault) { $defaultText = ' (default)' }
        Write-Host ("  {0}{1}  WSL version {2}" -f $d.Name, $defaultText, $versionText)
    }
}

function Select-WslDistro {
    param(
        [string]$Requested,
        [object[]]$Distros,
        [string]$DefaultName
    )
    if ($Requested) {
        foreach ($d in $Distros) {
            if ($d.Name -ieq $Requested) { return $d }
        }
        return $null
    }
    if ($DefaultName) {
        foreach ($d in $Distros) {
            if (($d.Name -ieq $DefaultName) -and ($d.Name -imatch '^Ubuntu')) { return $d }
        }
    }
    $ubuntus = @()
    foreach ($d in $Distros) {
        if ($d.Name -imatch '^Ubuntu') { $ubuntus += $d }
    }
    if ($ubuntus.Count -eq 1) { return $ubuntus[0] }
    return $null
}

function Assert-Wsl2 {
    param([object]$Selected)
    if (($Selected.Version -gt 0) -and ($Selected.Version -ne 2)) {
        Stop-WithError ("Distro '{0}' is WSL version {1}. WSL2 is required. In Windows PowerShell run: wsl.exe --set-version `"{0}`" 2" -f $Selected.Name, $Selected.Version) 1
    }
    $raw = Invoke-WslCapture -WslArguments @('-d', $Selected.Name, '--exec', 'uname', '-r')
    if ($script:LastWslExit -ne 0) {
        Stop-WithError ("Could not run uname inside '{0}'. Check that the distro starts: wsl.exe -d `"{0}`" --exec uname -r" -f $Selected.Name) 1
    }
    $kernel = (ConvertFrom-WslText $raw).Trim()
    if ($kernel -notmatch 'WSL2') {
        Stop-WithError ("Distro '{0}' kernel '{1}' does not report WSL2 (WSL1 or native Linux). WSL2 is required; in Windows PowerShell run wsl.exe --set-default-version 2 and wsl.exe --set-version `"{0}`" 2" -f $Selected.Name, $kernel) 1
    }
    Write-Host ("WSL2: {0} (kernel {1})" -f $Selected.Name, $kernel)
}

function ConvertTo-WslPath {
    param(
        [string]$DistroName,
        [string]$WindowsPath
    )
    $raw = Invoke-WslCapture -WslArguments @('-d', $DistroName, '--exec', 'wslpath', '-a', '-u', '--', $WindowsPath)
    if ($script:LastWslExit -ne 0) {
        Stop-WithError ("Could not translate Windows path to a WSL path with wslpath: {0}" -f $WindowsPath) 1
    }
    $wslPath = ((ConvertFrom-WslText $raw) -split "`r?`n")[0].Trim()
    if (-not $wslPath.StartsWith('/')) {
        Stop-WithError ("wslpath returned an unexpected path for '{0}': '{1}'" -f $WindowsPath, $wslPath) 1
    }
    return $wslPath
}

function Resolve-RuntimeRequirementsPath {
    param(
        [string]$DistroName,
        [string]$Value
    )
    if ([string]::IsNullOrWhiteSpace($Value)) { return '' }
    $trimmed = $Value.Trim()
    if ($trimmed.StartsWith('/')) {
        if ($trimmed.Contains('\')) {
            Stop-WithUsage "-RuntimeRequirements is not a valid Linux path: $Value"
        }
        return $trimmed
    }
    $fullWindows = $trimmed
    if ($trimmed -match '^[A-Za-z]:$') {
        Stop-WithUsage "-RuntimeRequirements must name a file, not a drive: $Value"
    }
    if (-not ($trimmed -match '^[A-Za-z]:[\\/]') -and -not ($trimmed.StartsWith('\\'))) {
        try {
            $cwd = (Get-Location).Path
            $fullWindows = [System.IO.Path]::GetFullPath((Join-Path $cwd $trimmed))
        } catch {
            Stop-WithUsage "-RuntimeRequirements is not a valid path: $Value"
        }
    }
    if ($trimmed -match '^[A-Za-z]:[^\\/]') {
        Stop-WithUsage "-RuntimeRequirements must be an absolute Windows path or a WSL Linux path: $Value"
    }
    return (ConvertTo-WslPath -DistroName $DistroName -WindowsPath $fullWindows)
}

function Find-HostNvidiaSmi {
    $cmd = Get-Command -Name 'nvidia-smi.exe' -CommandType Application -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        $first = @($cmd)[0]
        if ($first.Source) { return [string]$first.Source }
        if ($first.Path) { return [string]$first.Path }
        if ($first.Definition) { return [string]$first.Definition }
    }
    $candidates = @()
    if ($env:SystemRoot) {
        $candidates += (Join-Path $env:SystemRoot 'System32\nvidia-smi.exe')
    }
    if ($env:ProgramFiles) {
        $candidates += (Join-Path $env:ProgramFiles 'NVIDIA Corporation\NVSMI\nvidia-smi.exe')
    }
    if (${env:ProgramW6432}) {
        $candidates += (Join-Path ${env:ProgramW6432} 'NVIDIA Corporation\NVSMI\nvidia-smi.exe')
    }
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) { return $candidate }
    }
    return $null
}

function Test-HostGpu {
    if ($SkipGpuCheck) {
        Write-Host 'Windows host GPU: skipped (-SkipGpuCheck)'
        return $true
    }
    $smi = Find-HostNvidiaSmi
    if (-not $smi) {
        Write-Host 'Windows host GPU check failed: nvidia-smi.exe was not found on PATH, in System32, or in Program Files\NVIDIA Corporation\NVSMI.'
        Write-Host 'Update/install the NVIDIA Windows host driver manually (WSL CUDA support comes from the Windows driver). This launcher never installs drivers or CUDA packages.'
        return $false
    }
    $out = @()
    try {
        $out = @(& $smi '--query-gpu=name,driver_version' '--format=csv,noheader' 2>&1)
        $code = $LASTEXITCODE
    } catch {
        Write-Host ("Windows host GPU check failed: could not run {0}: {1}" -f $smi, $_.Exception.Message)
        return $false
    }
    if ($code -ne 0) {
        Write-Host ("Windows host GPU check failed: {0} exited with code {1}." -f $smi, $code)
        Write-Host 'Update/install the NVIDIA Windows host driver manually; do not install Linux GPU drivers inside WSL. This launcher never installs drivers or CUDA packages.'
        return $false
    }
    $text = (ConvertFrom-WslText $out).Trim()
    if (-not $text) {
        Write-Host ("Windows host GPU check failed: {0} reported no NVIDIA GPU/driver." -f $smi)
        return $false
    }
    $firstLine = ($text -split "`r?`n")[0].Trim()
    Write-Host ("Windows host GPU: {0} (via {1})" -f $firstLine, $smi)
    return $true
}

function Invoke-Bootstrap {
    param([string]$Mode)
    $bootstrapArgs = @(
        '-d', $script:DistroName,
        '--exec', 'bash', $script:WslBootstrap,
        '--source', $script:WslRepo,
        '--port', [string]$Port
    )
    if ($ShutterHome) {
        $bootstrapArgs += @('--home', $ShutterHome)
    }
    if ($WeightsDir) {
        $bootstrapArgs += @('--weights', $WeightsDir)
    }
    if ($script:WslRuntimeRequirements) {
        $bootstrapArgs += @('--runtime-requirements', $script:WslRuntimeRequirements)
    }
    if ($SkipGpuCheck) {
        $bootstrapArgs += '--skip-gpu-check'
    }
    if ($Mode -eq 'check') {
        $bootstrapArgs += '--check'
    } elseif ($Mode -eq 'status') {
        $bootstrapArgs += '--status'
    } elseif ($Mode -eq 'serve') {
        $bootstrapArgs += '--serve'
    } elseif ($Mode -eq 'install') {
        if ($InstallPrereqs) {
            $bootstrapArgs += '--install-prereqs'
        }
    }
    & $script:WslExe @bootstrapArgs
    $script:LastBootstrapExit = $LASTEXITCODE
}

function Open-Dashboard {
    param([string]$Url)
    try {
        Start-Process -FilePath $Url | Out-Null
    } catch {
        Write-Host ("Could not open the browser automatically ({0}). Open {1} manually." -f $_.Exception.Message, $Url)
    }
}

function Schedule-DashboardOpen {
    param([string]$Url)
    try {
        $psExe = 'powershell.exe'
        if ($env:SystemRoot) {
            $candidate = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
            if (Test-Path -LiteralPath $candidate) { $psExe = $candidate }
        }
        $safeUrl = $Url.Replace("'", "''")
        $command = "Start-Sleep -Seconds 3; Start-Process -FilePath '$safeUrl'"
        $encoded = [Convert]::ToBase64String([System.Text.Encoding]::Unicode.GetBytes($command))
        $helperArgs = "-NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand $encoded"
        Start-Process -FilePath $psExe -ArgumentList $helperArgs -WindowStyle Hidden | Out-Null
    } catch {
        Write-Host ("Could not schedule the browser to open ({0}). Open {1} manually after the engine starts." -f $_.Exception.Message, $Url)
    }
}

# --------------------------------------------------------------------------- main

if ($Help) {
    Show-Usage
    exit 0
}

if ($Port -notmatch '^[0-9]+$') {
    Stop-WithUsage "-Port must be an integer from 1 to 65535 (got '$Port')"
}
$portNumber = 0
if (-not [int]::TryParse($Port, [ref]$portNumber) -or ($portNumber -lt 1) -or ($portNumber -gt 65535)) {
    Stop-WithUsage "-Port must be an integer from 1 to 65535 (got '$Port')"
}
$Port = $portNumber

if ($ShutterHome) {
    Assert-WslLinuxDataPath '-ShutterHome' $ShutterHome
}
if ($WeightsDir) {
    Assert-WslLinuxDataPath '-WeightsDir' $WeightsDir
}

$script:WslExe = Resolve-WslExe
if (-not $script:WslExe) {
    Stop-WithError 'wsl.exe was not found. Enable WSL2 and install Ubuntu 22.04 or newer (for example: wsl.exe --install -d Ubuntu-24.04).' 1
}

$distros = @(Get-WslDistros)
if ($distros.Count -eq 0) {
    Stop-WithError 'No WSL distributions were found. Install WSL2 and Ubuntu 22.04 or newer (for example: wsl.exe --install -d Ubuntu-24.04).' 1
}

$defaultName = $null
foreach ($d in $distros) {
    if ($d.IsDefault) {
        $defaultName = $d.Name
        break
    }
}
if (-not $defaultName) {
    $defaultName = Get-WslRegistryDefault
}

$selected = Select-WslDistro -Requested $Distro -Distros $distros -DefaultName $defaultName
if ($null -eq $selected) {
    Write-Host 'Installed WSL distributions:'
    Show-WslDistros -Distros $distros
    if ($Distro) {
        Stop-WithError ("WSL distro '{0}' was not found. Pass -Distro with one of the names above (use wsl.exe --list --verbose)." -f $Distro) 1
    }
    Stop-WithError 'Could not choose an Ubuntu distro automatically (need a default Ubuntu distro or exactly one Ubuntu distro). Install Ubuntu 22.04+ or pass -Distro NAME from the list above.' 1
}

$script:DistroName = $selected.Name
Write-Host ("Using WSL distro: {0}" -f $selected.Name)

Assert-Wsl2 -Selected $selected

$scriptDir = $PSScriptRoot
if (-not $scriptDir) {
    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
}
$bootstrapWin = Join-Path $scriptDir 'bootstrap-wsl.sh'
if (-not (Test-Path -LiteralPath $bootstrapWin)) {
    Stop-WithError ("bootstrap-wsl.sh was not found next to this launcher: {0}" -f $bootstrapWin) 1
}
$repoWin = Split-Path -Parent (Split-Path -Parent $scriptDir)
if (-not $repoWin) {
    Stop-WithError 'Could not determine the repository root above scripts\windows.' 1
}

$script:WslBootstrap = ConvertTo-WslPath -DistroName $selected.Name -WindowsPath $bootstrapWin
$script:WslRepo = ConvertTo-WslPath -DistroName $selected.Name -WindowsPath $repoWin
if ($RuntimeRequirements) {
    $script:WslRuntimeRequirements = Resolve-RuntimeRequirementsPath -DistroName $selected.Name -Value $RuntimeRequirements
}

$url = "http://127.0.0.1:$Port/"

if ($Check) {
    $hostOk = Test-HostGpu
    Invoke-Bootstrap -Mode 'check'
    $checkCode = $script:LastBootstrapExit
    if ($hostOk -and ($checkCode -eq 0)) {
        Write-Host 'Check passed.'
        exit 0
    }
    Write-Host ("Check failed (host GPU ok={0}, bootstrap exit={1})." -f $hostOk, $checkCode)
    exit 1
}

# Normal run: probe first, then bootstrap only when the engine is not already healthy.
# Health probe: bootstrap-wsl.sh --status checks loopback HTTP read-only; nothing is stopped here.
Invoke-Bootstrap -Mode 'status'
$statusCode = $script:LastBootstrapExit

if ($statusCode -eq 0) {
    Write-Host ("Shuttrr is already running at {0}; opening the dashboard without restarting it." -f $url)
    if (-not $NoBrowser) {
        Open-Dashboard -Url $url
    }
    exit 0
}

if ($statusCode -eq 2) {
    Write-Host ("Port {0} is occupied by a service that is not a healthy Shuttrr engine. Nothing was stopped, restarted, or changed." -f $Port)
    exit 2
}

if (($statusCode -ne 3) -and ($statusCode -ne 4)) {
    Write-Host ("Status probe failed with bootstrap exit code {0}." -f $statusCode)
    exit $statusCode
}

if (-not (Test-HostGpu)) {
    exit 1
}

$readyToServe = $false
if ($statusCode -eq 4) {
    if ($SkipBootstrap) {
        Stop-WithError 'The Shuttrr engine is not installed and -SkipBootstrap was given. Rerun without -SkipBootstrap to install it.' 4
    }
    Invoke-Bootstrap -Mode 'install'
    $installCode = $script:LastBootstrapExit
    if ($installCode -ne 0) {
        Write-Host ("Bootstrap failed with exit code {0}." -f $installCode)
        exit $installCode
    }
    Invoke-Bootstrap -Mode 'status'
    $statusCode = $script:LastBootstrapExit
    if ($statusCode -eq 0) {
        Write-Host ("Shuttrr is already running at {0}; opening the dashboard without restarting it." -f $url)
        if (-not $NoBrowser) {
            Open-Dashboard -Url $url
        }
        exit 0
    }
    if ($statusCode -eq 2) {
        Write-Host ("Port {0} is occupied by a service that is not a healthy Shuttrr engine. Nothing was stopped, restarted, or changed." -f $Port)
        exit 2
    }
    if ($statusCode -eq 3) {
        $readyToServe = $true
    } elseif ($statusCode -eq 4) {
        Stop-WithError 'Bootstrap finished but the engine is still missing. Review the bootstrap output above.' 4
    } else {
        Write-Host ("Status probe failed with exit code {0}." -f $statusCode)
        exit $statusCode
    }
} elseif ($statusCode -eq 3) {
    if ($SkipBootstrap) {
        $readyToServe = $true
    } else {
        Invoke-Bootstrap -Mode 'install'
        $installCode = $script:LastBootstrapExit
        if ($installCode -ne 0) {
            Write-Host ("Bootstrap failed with exit code {0}." -f $installCode)
            exit $installCode
        }
        Invoke-Bootstrap -Mode 'status'
        $statusCode = $script:LastBootstrapExit
        if ($statusCode -eq 0) {
            Write-Host ("Shuttrr is already running at {0}; opening the dashboard without restarting it." -f $url)
            if (-not $NoBrowser) {
                Open-Dashboard -Url $url
            }
            exit 0
        }
        if ($statusCode -eq 2) {
            Write-Host ("Port {0} is occupied by a service that is not a healthy Shuttrr engine. Nothing was stopped, restarted, or changed." -f $Port)
            exit 2
        }
        if ($statusCode -eq 3) {
            $readyToServe = $true
        } else {
            Write-Host ("Status probe failed with exit code {0}." -f $statusCode)
            exit $statusCode
        }
    }
}

if (-not $readyToServe) {
    Stop-WithError 'The engine is not ready to serve.' 1
}

if (-not $NoBrowser) {
    Schedule-DashboardOpen -Url $url
}

# Foreground server: Ctrl+C is delivered to wsl.exe, which forwards it and exits;
# the exit code below propagates to the caller. No other process is touched.
$serveArgs = @(
    '-d', $script:DistroName,
    '--exec', 'bash', $script:WslBootstrap,
    '--source', $script:WslRepo,
    '--port', [string]$Port
)
if ($ShutterHome) { $serveArgs += @('--home', $ShutterHome) }
if ($WeightsDir) { $serveArgs += @('--weights', $WeightsDir) }
if ($script:WslRuntimeRequirements) { $serveArgs += @('--runtime-requirements', $script:WslRuntimeRequirements) }
if ($SkipGpuCheck) { $serveArgs += '--skip-gpu-check' }
$serveArgs += '--serve'

& $script:WslExe @serveArgs
$serveCode = $LASTEXITCODE
exit $serveCode
