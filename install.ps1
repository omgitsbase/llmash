# llmash installer
#
#   irm https://raw.githubusercontent.com/omgitsbase/llmash/main/install.ps1 | iex
#
# A normal window installs for this user, into %LOCALAPPDATA%\llmash. An admin
# window installs for the machine, into %ProgramData%\llmash, which other users
# can run but not change.
#
#   -Uninstall        remove everything the installer created (models are kept)
#   -NoOllama         do not shadow the `ollama` command, do not stop Ollama
#   -NoStartup        do not start llmash at login
#   -Runtime <kind>   llama.cpp build to fetch: auto (default), cuda, vulkan, cpu, none
#   -Dir <path>       install somewhere other than %LOCALAPPDATA%\llmash, or
#                     %ProgramData%\llmash from an admin window
#   -Tag <tag>        take the program from that release instead of the latest
#   -Mbps <n>         cap the download at n megabits per second (default 0, no cap)
#   -Streams <n>      parallel ranged connections per file (default 8)
#   -Yes              answer yes to every prompt

[CmdletBinding()]
param(
    [switch]$Uninstall,
    [switch]$NoOllama,
    [switch]$NoStartup,
    [ValidateSet('auto', 'cuda', 'vulkan', 'cpu', 'none')]
    [string]$Runtime = 'auto',
    [string]$Dir,
    [string]$Tag,
    [double]$Mbps = 0,
    [int]$Streams = 8,
    [switch]$Yes
)

$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$Repo = if ($env:LLMASH_REPO) { $env:LLMASH_REPO } else { 'omgitsbase/llmash' }
$Asset = 'llmash-win-x64.zip'

$Startup   = [Environment]::GetFolderPath('Startup')
$Lnk       = Join-Path $Startup 'llmash.lnk'
$RegKey    = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\llmash'
$Shims     = @('llmash')
$Releases  = 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10'

function Say  ($m) { Write-Host "  $m" }
function Step ($m) { Write-Host ''; Write-Host "> $m" -ForegroundColor Cyan }
function Good ($m) { Write-Host "  $m" -ForegroundColor Green }
function Warn ($m) { Write-Host "  $m" -ForegroundColor Yellow }
function Die  ($m) { Write-Host ''; Write-Host "  $m" -ForegroundColor Red; exit 1 }

# A private channel (LLMASH_REPO other than the public repo) needs a GitHub login to read its releases: the token from
# LLMASH_GITHUB_TOKEN, GH_TOKEN or GITHUB_TOKEN, else the GitHub CLI's own (gh auth login). The public repo never gets one
$Token = ''
if ($Repo -ne 'omgitsbase/llmash') {
    foreach ($v in @($env:LLMASH_GITHUB_TOKEN, $env:GH_TOKEN, $env:GITHUB_TOKEN)) { if ($v) { $Token = $v; break } }
    if (-not $Token -and (Get-Command gh -ErrorAction SilentlyContinue)) {
        try { $Token = ([string](& gh auth token 2>$null)).Trim() } catch { $Token = '' }
    }
    if (-not $Token) { Die "$Repo is private: sign in with 'gh auth login' (an account that can see it), or set LLMASH_GITHUB_TOKEN" }
}
function ApiHeaders {
    $h = @{ 'User-Agent' = 'llmash-installer'; Accept = 'application/vnd.github+json' }
    if ($Token) { $h['Authorization'] = "Bearer $Token" }
    return $h
}
# where an asset downloads from: on a private channel its API address answers (with the login) with a short-lived link
# to the file, which needs none
function AssetUrl ($asset) {
    if (-not $Token) { return $asset.browser_download_url }
    $req = [System.Net.HttpWebRequest]::Create($asset.url)
    $req.UserAgent = 'llmash-installer'; $req.Accept = 'application/octet-stream'; $req.Timeout = 60000
    $req.Headers['Authorization'] = "Bearer $Token"
    $req.AllowAutoRedirect = $false
    $resp = $req.GetResponse()
    try { $loc = $resp.Headers['Location'] } finally { $resp.Close() }
    if (-not $loc) { throw "GitHub gave no link for $($asset.name)" }
    return $loc
}

# With no keyboard to answer on (SSH, a script), it installs only as spelled out.
$Interactive = [Environment]::UserInteractive -and -not [Console]::IsInputRedirected
$Elevated    = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $Interactive -and $PSBoundParameters.Count -eq 0) {
    [Console]::Error.WriteLine(@'
Nothing here can answer the installer's questions, so it needs its options up front.
Save it, then run it with the ones you want:

  irm https://raw.githubusercontent.com/omgitsbase/llmash/main/install.ps1 -OutFile install.ps1
  powershell -ExecutionPolicy RemoteSigned -File .\install.ps1 -NoOllama

  -NoOllama         leave Ollama and the `ollama` command alone
  -Yes              close Ollama and take it off startup, so llmash gets port 11434
  -NoStartup        do not start llmash at login
  -Runtime <kind>   llama.cpp build to fetch: auto (default), cuda, vulkan, cpu, none
  -Dir <path>       install somewhere other than %LOCALAPPDATA%\llmash (%ProgramData% as admin)
  -Tag <tag>        take the program from that release
  -Mbps <n>         cap the download at n megabits per second
  -Streams <n>      parallel connections per file (default 8)
  -Uninstall        remove llmash (models are kept)
'@)
    exit 2
}

function Native ($exe, [string[]]$a) {
    $ErrorActionPreference = 'Continue'
    $out = & $exe @a 2>&1
    $code = $LASTEXITCODE
    $text = @($out | Where-Object { $_ -is [string] })
    return @{ code = $code; out = $text; all = @($out | ForEach-Object { "$_" }) }
}

function MB ($bytes) { return [math]::Round($bytes / 1MB) }

function Size ($bytes) {
    if ($bytes -lt 1MB)   { return "$([math]::Round($bytes / 1KB)) KB" }
    if ($bytes -lt 100MB) { return ('{0:N1} MB' -f ($bytes / 1MB)) }
    if ($bytes -lt 1GB)   { return "$([math]::Round($bytes / 1MB)) MB" }
    return ('{0:N2} GB' -f ($bytes / 1GB))
}

function Bar ($label, $done, $total, $rate) {
    $w = 28
    $done = [long]$done; $total = [long]$total; $rate = [double]$rate
    $known = $total -gt 0
    $pct = if ($known) { [math]::Min(100, [math]::Floor(100 * $done / $total)) } else { 0 }
    $fill = if ($known) { [math]::Floor($w * $pct / 100) } else { 0 }
    $bar = ([string][char]0x2588) * $fill + ' ' * ($w - $fill)
    $pctText = if ($known) { '{0,3}%' -f $pct } else { '    ' }
    $size = if ($known) { "$(Size $done) / $(Size $total)" } else { Size $done }
    $speed = if ($rate -gt 0) { "  $(Size $rate)/s" } else { '' }
    $left = if ($rate -gt 0 -and $known -and $done -lt $total) { "  $([math]::Ceiling(($total - $done) / $rate))s left" } else { '' }
    $line = "  {0,-38} {1} {2}{3}{4}  {5}{6}" -f $label, $pctText, [char]0x2595, $bar, [char]0x258F, $size, ($speed + $left)
    # pad to the window so a shorter redraw covers the previous one, and no
    # wider so it never wraps and leaves a tail on the next line
    $cols = 110
    try { $cols = [Console]::WindowWidth } catch {}
    if ($cols -lt 40) { $cols = 40 }
    if ($line.Length -ge $cols) { $line = $line.Substring(0, $cols - 1) }
    return $line.PadRight($cols - 1)
}

if (-not (Get-Command Start-ThreadJob -ErrorAction SilentlyContinue)) {
    function Start-ThreadJob { param($ScriptBlock, $ArgumentList) Start-Job -ScriptBlock $ScriptBlock -ArgumentList $ArgumentList }
}

# A release asset, checked against the digest GitHub records for it and
# opened as a zip, with two more tries before giving up.
function Fetch ($asset, $dest) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    for ($try = 1; ; $try++) {
        try {
            Download (AssetUrl $asset) $dest $asset.name
            if ("$($asset.digest)" -match '^sha256:([0-9a-f]{64})$' -and
                (Get-FileHash $dest -Algorithm SHA256).Hash -ne $Matches[1]) {
                throw "$($asset.name) does not match the release's SHA-256"
            }
            if ($dest -like '*.zip') { ([IO.Compression.ZipFile]::OpenRead($dest)).Dispose() }
            return
        } catch {
            Remove-Item $dest -Force -EA SilentlyContinue
            if ($try -ge 3) { throw }
            Warn "$($_.Exception.Message); trying again"
        }
    }
}

function Download ($url, $dest, $label) {
    # One HEAD to learn the size and whether ranges are honoured. A file that
    # cannot be ranged, or is small, comes down on one stream.
    $head = [System.Net.HttpWebRequest]::Create($url)
    $head.UserAgent = 'llmash-installer'; $head.Method = 'HEAD'; $head.Timeout = 60000
    $total = -1L; $ranged = $false
    try {
        $hr = $head.GetResponse()
        $total  = $hr.ContentLength
        $ranged = ($hr.Headers['Accept-Ranges'] -eq 'bytes')
        $hr.Close()
    } catch {}
    $n = if ($ranged -and $total -gt 8MB -and $Streams -gt 1) { [math]::Min($Streams, [int][math]::Ceiling($total / 4MB)) } else { 1 }

    $out = [System.IO.File]::Create($dest)
    if ($total -gt 0) { $out.SetLength($total) }
    $out.Close()

    # each stream is its own process, so progress comes back through a small
    # file per stream rather than shared memory
    $progDir = Join-Path $env:TEMP ("llmash-dl-" + [IO.Path]::GetFileNameWithoutExtension($dest))
    New-Item -ItemType Directory -Force $progDir | Out-Null
    Get-ChildItem $progDir -File | Remove-Item -Force
    $jobs = @()
    $chunk = if ($total -gt 0) { [long][math]::Ceiling($total / $n) } else { 0 }
    for ($i = 0; $i -lt $n; $i++) {
        $from = $i * $chunk
        $to = if ($n -eq 1) { -1L } else { [math]::Min($total - 1, $from + $chunk - 1) }
        $jobs += Start-ThreadJob -ScriptBlock {
            param($url, $dest, $from, $to, $progFile)
            $req = [System.Net.HttpWebRequest]::Create($url)
            $req.UserAgent = 'llmash-installer'; $req.Timeout = 60000
            if ($to -ge 0) { $req.AddRange($from, $to) }
            $resp = $req.GetResponse()
            $in = $resp.GetResponseStream()
            $fs = [System.IO.File]::Open($dest, 'Open', 'Write', 'ReadWrite')
            $fs.Position = $from
            $buf = New-Object byte[] (1MB)
            $done = 0L; $last = Get-Date
            try {
                while (($k = $in.Read($buf, 0, $buf.Length)) -gt 0) {
                    $fs.Write($buf, 0, $k)
                    $done += $k
                    if (((Get-Date) - $last).TotalMilliseconds -ge 200) { [IO.File]::WriteAllText($progFile, "$done"); $last = Get-Date }
                }
            } finally { $fs.Close(); $in.Close(); $resp.Close(); [IO.File]::WriteAllText($progFile, "$done") }
        } -ArgumentList $url, $dest, $from, $to, (Join-Path $progDir "$i")
    }

    $read = {
        $d = 0L
        foreach ($f in Get-ChildItem $progDir -File -EA SilentlyContinue) {
            try { $d += [long](Get-Content $f.FullName -Raw -EA SilentlyContinue) } catch {}
        }
        $d
    }
    $t0 = Get-Date; $tick = $t0; $tickDone = 0L; $rate = 0.0
    Write-Host -NoNewline ("`r" + (Bar $label 0 $total 0))
    while ($jobs | Where-Object { $_.State -eq 'Running' }) {
        Start-Sleep -Milliseconds 250
        $done = & $read
        if ($Mbps -gt 0) {
            # a cap is a courtesy to the rest of the network: pause the poll,
            # not the streams, so it stays approximate
            $target = $done / ($Mbps * 1000000 / 8)
            $ahead = $target - ((Get-Date) - $t0).TotalSeconds
            if ($ahead -gt 0.25) { Start-Sleep -Milliseconds ([int][math]::Min(1000, $ahead * 1000)) }
        }
        $now = Get-Date; $dt = ($now - $tick).TotalSeconds
        if ($dt -ge 0.25) {
            $inst = ($done - $tickDone) / $dt
            $rate = if ($rate -eq 0) { $inst } else { 0.7 * $rate + 0.3 * $inst }
            $tick = $now; $tickDone = $done
            Write-Host -NoNewline ("`r" + (Bar $label $done $total $rate))
        }
    }
    $failed = @($jobs | Where-Object { $_.State -eq 'Failed' })
    $jobs | Receive-Job -ErrorAction SilentlyContinue | Out-Null
    $jobs | Remove-Job -Force
    $done = & $read
    Remove-Item $progDir -Recurse -Force -EA SilentlyContinue
    if ($failed.Count) { throw "download of $label failed on $($failed.Count) stream(s)" }
    $got = (Get-Item $dest).Length
    # the file is sized up front, so its length says nothing; what the streams wrote does
    if ($total -gt 0 -and $done -ne $total) { throw "download of $label is incomplete: $done of $total bytes" }
    $secs = [math]::Max(0.1, ((Get-Date) - $t0).TotalSeconds)
    Write-Host ("`r" + (Bar $label $got $got ($got / $secs)).TrimEnd())
}

# ---------------------------------------------------------------- location
if ($Dir) {
    $Root = $Dir
    # an updater that named the folder above an install: the install is the target
    if (-not (Test-Path (Join-Path $Dir 'llmash.exe')) -and (Test-Path (Join-Path $Dir 'llmash\llmash.exe'))) {
        $Root = Join-Path $Dir 'llmash'
        Say "installing into $Root, where llmash already is"
    }
} else {
    # an admin window installs for the machine, any other for this user; an install already in ProgramData that
    # this user can write is upgraded where it is
    $machineRoot = Join-Path $env:ProgramData 'llmash'
    $Root = Join-Path $env:LOCALAPPDATA 'llmash'
    if ($Elevated) {
        $Root = $machineRoot
    } elseif ((Test-Path (Join-Path $machineRoot 'llmashw.exe')) -and -not (Test-Path (Join-Path $Root 'llmashw.exe'))) {
        try {
            $probe = Join-Path $machineRoot '.write-test'
            Set-Content $probe 'ok'; Remove-Item $probe
            $Root = $machineRoot
        } catch {}
    }
}

# Outside the user's profile a folder inherits rights for every user, which on ProgramData includes adding files.
# Such a root keeps SYSTEM, Administrators and this user in full and lets other users run what is there and nothing
# more; the link key stays readable by its owner alone.
function Lock-Root ($dir) {
    if (-not (Test-Path $dir)) { return }
    $profileDir = [Environment]::GetFolderPath('UserProfile')
    if ($dir.StartsWith($profileDir, [StringComparison]::OrdinalIgnoreCase)) { return }
    $me = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    $r = Native 'icacls.exe' @($dir, '/inheritance:r', '/grant:r', '*S-1-5-18:(OI)(CI)F', '*S-1-5-32-544:(OI)(CI)F',
                               "*${me}:(OI)(CI)F", '*S-1-5-32-545:(OI)(CI)RX', '/Q')
    if ($r.code -ne 0) { Warn "could not narrow the rights on ${dir}: $($r.all -join ' ')"; return }
    Native 'icacls.exe' @((Join-Path $dir '*'), '/reset', '/T', '/C', '/Q') | Out-Null
    $key = Join-Path $dir 'link.json'
    if (Test-Path $key) {
        Native 'icacls.exe' @($key, '/inheritance:r', '/grant:r', '*S-1-5-18:F', '*S-1-5-32-544:F', "*${me}:F", '/Q') | Out-Null
    }
}
$BinDir  = Join-Path $Root 'bin'
$RtDir   = Join-Path $Root 'runtime'
$RtExe   = Join-Path $RtDir 'llama-server.exe'

# The runtime is llama.cpp, whose licence has to travel with the binaries.
function Write-RuntimeNotice([string]$dir) {
    if (-not (Test-Path $dir)) { return }
    $lines = @(
        'The llama-server binary and the ggml libraries in this directory are',
        'llama.cpp, used by llmash under the licence below. llmash itself is Apache-2.0;',
        'see the LICENSE file in its install root.',
        '',
        'Upstream: https://github.com/ggml-org/llama.cpp',
        '',
        'MIT License',
        '',
        'Copyright (c) 2023-2026 The ggml authors',
        '',
        'Permission is hereby granted, free of charge, to any person obtaining a copy',
        'of this software and associated documentation files (the "Software"), to deal',
        'in the Software without restriction, including without limitation the rights',
        'to use, copy, modify, merge, publish, distribute, sublicense, and/or sell',
        'copies of the Software, and to permit persons to whom the Software is',
        'furnished to do so, subject to the following conditions:',
        '',
        'The above copyright notice and this permission notice shall be included in all',
        'copies or substantial portions of the Software.',
        '',
        'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR',
        'IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,',
        'FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE',
        'AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER',
        'LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,',
        'OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE',
        'SOFTWARE.'
    )
    Set-Content -Path (Join-Path $dir 'LICENSE.llama.cpp.txt') -Value $lines -Encoding UTF8
}
$exe     = Join-Path $Root 'llmash.exe'
$exew    = Join-Path $Root 'llmashw.exe'

Write-Host ''
Write-Host '  llmash' -ForegroundColor Cyan -NoNewline
Write-Host '  -  Ollama-compatible, less RAM, faster on llama.cpp'

# ---------------------------------------------------------------- uninstall
if ($Uninstall) {
    if (Test-Path $exe) {
        $r = Native $exe @('uninstall'); $r.all | ForEach-Object { Write-Host $_ }; return
    }
    Step 'Removing'
    foreach ($n in $Shims + @('ollama', 'llamash')) {
        $f = Join-Path $BinDir "$n.cmd"
        if (Test-Path $f) { Remove-Item $f -Force; Say "removed $n" }
    }
    if (Test-Path $Lnk) {
        $target = (New-Object -ComObject WScript.Shell).CreateShortcut($Lnk).TargetPath
        if ($target -like "$Root*") { Remove-Item $Lnk -Force; Say 'removed the startup entry' }
        else { Say "left the startup entry alone (it starts $target)" }
    }
    $disabled = Join-Path $Startup 'Ollama.lnk.disabled'
    if (Test-Path $disabled) { Move-Item $disabled (Join-Path $Startup 'Ollama.lnk') -Force; Say "restored Ollama's startup entry" }
    $saved = Join-Path $Root 'ollama-startup.json'
    if (Test-Path $saved) {
        $runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
        foreach ($e in @(Get-Content $saved -Raw | ConvertFrom-Json)) {
            Set-ItemProperty $runKey -Name $e.name -Value $e.value
        }
        Remove-Item $saved -Force
        Say "restored Ollama's startup entry"
    }
    if (Test-Path $RegKey) { Remove-Item $RegKey -Recurse -Force; Say 'removed from Settings > Apps' }
    Good "done. $Root left in place; delete it by hand if you want it gone."
    return
}

function Ask ($question) {
    if ($Yes) { return $true }
    if ($Interactive) {
        # Whatever is already in the keyboard buffer was typed at the shell,
        # not at this question: the newline that ran `irm ... | iex` among it.
        # Left there, each stray key was eaten as an answer, matched neither
        # branch, and redrew the prompt: five copies on one screen.
        try { while ([Console]::KeyAvailable) { [void][Console]::ReadKey($true) } } catch { }
        for ($i = 0; $i -lt 5; $i++) {
            Write-Host "  $question " -NoNewline
            Write-Host '[Y/n]' -ForegroundColor Cyan -NoNewline
            Write-Host ' ' -NoNewline
            try { $key = [Console]::ReadKey($true).KeyChar } catch { break }
            if ($key -eq 'y' -or $key -eq 'Y' -or $key -eq "`r" -or $key -eq "`n") {
                Write-Host 'y'; return $true
            }
            if ($key -eq 'n' -or $key -eq 'N' -or $key -eq [char]27) {
                Write-Host 'n'; return $false
            }
            Write-Host ''
        }
        # A console that cannot be read must not spin, nor take the change.
        Write-Host 'n'
        return $false
    }
    Say "$question  no (nothing is reading the keyboard; -Yes answers yes)"
    return $false
}

# ------------------------------------------------------------------ sources
# An install somewhere other than here is offered for removal, so two copies
# do not end up fighting over the port and the PATH. -Dir means the location
# was chosen deliberately, so nothing outside it is touched.
$elsewhere = @()
if (-not $Dir) {
    $elsewhere = @((Join-Path $env:ProgramData 'llmash'), (Join-Path $env:LOCALAPPDATA 'llmash')) |
        Select-Object -Unique |
        Where-Object { $_ -ne $Root -and (Test-Path (Join-Path $_ 'llmashw.exe')) }
}

# the other install's settings (model folders, context choices) carry over, kept or removed
$carried = $null
foreach ($old in $elsewhere) {
    $v = 'an unknown version'
    if (Test-Path (Join-Path $old 'VERSION')) { $v = (Get-Content (Join-Path $old 'VERSION') -Raw).Trim() }
    if (-not $carried -and (Test-Path (Join-Path $old 'local.json'))) {
        try { $carried = Get-Content (Join-Path $old 'local.json') -Raw | ConvertFrom-Json } catch { $carried = $null }
    }
    Write-Host ''
    Warn "llmash $v is already installed in $old"
    if (Ask "Remove it before installing here?") {
        # the ablation vectors of models in an Ollama store live in the install's folder: they come along, so a
        # move does not silently turn those models back into their plain selves
        $oldAbl = Join-Path $old 'ablations'
        if (Test-Path $oldAbl) {
            $newAbl = Join-Path $Root 'ablations'
            New-Item -ItemType Directory -Force $newAbl | Out-Null
            Get-ChildItem $oldAbl -File | ForEach-Object {
                $dst = Join-Path $newAbl $_.Name
                if (-not (Test-Path $dst)) { Copy-Item $_.FullName $dst }
            }
            Say "kept its ablation vectors in $newAbl"
        }
        $oldExe = Join-Path $old 'llmash.exe'
        if (Test-Path $oldExe) { $r = Native $oldExe @('uninstall'); $r.all | ForEach-Object { Say $_ } }
        Remove-Item $old -Recurse -Force -EA SilentlyContinue
        Good "removed $old"
    } else {
        Say 'left it alone; the copy installed last is the one on PATH'
    }
}

$upgrade = Test-Path (Join-Path $Root 'llmashw.exe')
Step $(if ($upgrade) { 'Upgrading llmash' } else { 'Fetching llmash' })
New-Item -ItemType Directory -Force $Root   | Out-Null
New-Item -ItemType Directory -Force $BinDir | Out-Null
Lock-Root $Root

# the running server is stopped and locked files moved aside further down,
# once the download is in hand: a failed download must leave the install alone

$zip = Join-Path $env:TEMP $Asset
try {
    $rel = Invoke-RestMethod "https://api.github.com/repos/$Repo/releases/latest" `
        -Headers (ApiHeaders) -TimeoutSec 30
} catch {
    Die "could not read the latest release of $Repo  ($($_.Exception.Message))"
}
$release = $rel
# the runtime always comes from the release; the program can come from a tag
if ($Tag) {
    try {
        $rel = Invoke-RestMethod "https://api.github.com/repos/$Repo/releases/tags/$Tag" `
            -Headers (ApiHeaders) -TimeoutSec 30
    } catch {
        Die "could not read the $Tag build of $Repo  ($($_.Exception.Message))"
    }
}
$progAsset = $rel.assets | Where-Object { $_.name -eq $Asset } | Select-Object -First 1
if (-not $progAsset) { Die "release $($rel.tag_name) has no $Asset" }
if ($rel.name -and $rel.name -ne $rel.tag_name) { Say "release $($rel.tag_name) ($($rel.name))" } else { Say "release $($rel.tag_name)" }
try {
    Fetch $progAsset $zip
} catch {
    Die "download failed  ($($_.Exception.Message))"
}
if ($upgrade) {
    Get-CimInstance Win32_Process -Filter "Name='llmashw.exe' OR Name='llmash.exe'" -EA SilentlyContinue |
        Where-Object { $_.CommandLine -like "*$Root\llmashw.exe*" -or ($_.CommandLine -like "*$Root\llmash.exe*" -and $_.CommandLine -like "* serve*") } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -EA SilentlyContinue }
    Start-Sleep -Milliseconds 500

    Get-ChildItem $Root, $BinDir -Filter '*.old-*' -File -EA SilentlyContinue |
        Remove-Item -Force -EA SilentlyContinue
    # A loaded file cannot be deleted, but it CAN be renamed, and the extract
    # then writes a fresh one beside it. This has to cover the DLLs as well as
    # the programs: `llmash update` runs the very llmash.exe in this folder,
    # which holds its own CRT DLLs open for as long as it is running, so an
    # extract that tries to replace msvcp140.dll in place is refused.
    foreach ($f in @(Get-ChildItem $Root, $BinDir -File -EA SilentlyContinue | Where-Object { $_.Extension -in '.exe', '.dll' })) {
        try {
            $h = [IO.File]::Open($f.FullName, 'Open', 'ReadWrite', 'None')
            $h.Close()
        } catch {
            Move-Item $f.FullName "$($f.FullName).old-$(Get-Random)" -Force -EA SilentlyContinue
        }
    }
}

Expand-Archive -Path $zip -DestinationPath $Root -Force
# A zip fetched over the internet stamps every file it holds as coming from
# there, and Windows treats an unsigned program carrying that mark as
# untrusted. The zip was just downloaded from the release this script names,
# so clear it; it is the difference between a warning and a refusal to start.
Get-ChildItem $Root -Recurse -File -EA SilentlyContinue | Unblock-File -EA SilentlyContinue
Remove-Item $zip -Force
Good "unpacked into $Root"

$version = '0.0.0'
if (Test-Path (Join-Path $Root 'VERSION')) { $version = (Get-Content (Join-Path $Root 'VERSION') -Raw).Trim() }
if (-not (Test-Path $exew) -or -not (Test-Path $exe)) {
    Die "that release asset is not a compiled build: llmash.exe / llmashw.exe are missing"
}
Good "llmash $version, nothing else to install"

# ----------------------------------------------------------------- llama.cpp
Step 'Checking llama.cpp'
$rtInfo = $null
$have = (Test-Path $RtExe) -or (Get-Command llama-server -ErrorAction SilentlyContinue) -or $env:LLAMA_BIN
# a runtime already here is kept unless the release names a newer one: its RUNTIME.txt
# asset carries the stamp the zip was built from, and the installed copy carries its own
$stale = $false
$stampHere = Join-Path $RtDir 'RUNTIME.txt'
if ($Runtime -eq 'auto' -and (Test-Path $RtExe) -and (Test-Path $stampHere)) {
    $stampAsset = $release.assets | Where-Object { $_.name -eq 'RUNTIME.txt' } | Select-Object -First 1
    if ($stampAsset) {
        try {
            $theirs = ([string](Invoke-RestMethod (AssetUrl $stampAsset) -TimeoutSec 30)).Trim()
            $mine   = (Get-Content $stampHere -Raw).Trim()
            if ($theirs -and $mine -ne $theirs) { $stale = $true; Say "runtime here is $mine; the release carries $theirs" }
        } catch { }
    }
}
# a llama-server that is only on PATH (someone's own llama.cpp) does not stand in for llmash's runtime on a card
# that runs it: abliteration and the fork's kernels need llmash's build, and llmash prefers its own runtime folder
$pathOnly = (-not (Test-Path $RtExe)) -and (-not $env:LLAMA_BIN) -and (Get-Command llama-server -ErrorAction SilentlyContinue)
$ownFits = $false
if ($pathOnly -and ($release.assets | Where-Object { $_.name -eq 'llmash-runtime-win-cuda-13-x64.zip' })) {
    $smi0 = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi0) {
        $r0 = Native $smi0.Source @('--query-gpu=driver_version,compute_cap', '--format=csv,noheader')
        if ($r0.code -eq 0 -and $r0.out.Count) {
            $parts = $r0.out[0] -split ','
            try {
                $ownFits = ([version]($parts[0].Trim() -replace '[^0-9.].*$', '')).Major -ge 580 -and [double]$parts[1].Trim() -ge 7.5
            } catch { }
        }
    }
}
if ($Runtime -eq 'none') {
    if ($have) { Good 'found' } else { Warn ('skipped; set LLAMA_BIN or drop llama-server.exe into ' + $RtDir) }
} elseif ($have -and $Runtime -eq 'auto' -and -not $stale -and -not $ownFits) {
    Good 'found'
} else {
    if ($ownFits) { Say 'a llama-server is on PATH, but this card runs llmash''s own runtime; fetching it' }
    $kind = $Runtime
    $driver = $null
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) { $smi = $smi.Source } elseif (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe") { $smi = "$env:SystemRoot\System32\nvidia-smi.exe" }
    if ($smi) {
        $r = Native $smi @('--query-gpu=driver_version', '--format=csv,noheader')
        if ($r.code -eq 0 -and $r.out.Count) { $driver = $r.out[0].Trim() }
    }
    if ($kind -eq 'auto') {
        if ($driver) {
            $kind = 'cuda'
        } else {
            $gpu = Get-CimInstance Win32_VideoController -EA SilentlyContinue |
                   Where-Object { $_.Name -notlike '*Microsoft Basic*' -and $_.Name -notlike '*Remote*' }
            $kind = if ($gpu) { 'vulkan' } else { 'cpu' }
        }
    }
    $cudaMajor = '13'
    if ($kind -eq 'cuda' -and $driver) {
        try { if (([version]($driver -replace '[^0-9.].*$', '')).Major -lt 580) { $cudaMajor = '12' } } catch {}
        # CUDA 13 has no code for anything before Turing (7.5); those cards stay on 12
        $r = Native $smi @('--query-gpu=compute_cap', '--format=csv,noheader')
        if ($r.code -eq 0 -and ($r.out | Where-Object { $_ -match '^\s*[0-9.]+\s*$' -and [double]$_ -lt 7.5 })) { $cudaMajor = '12' }
    }
    $pattern = switch ($kind) {
        'cuda'   { "^llama-.*-bin-win-cuda-$cudaMajor\.[0-9]+-x64\.zip$" }
        'vulkan' { '^llama-.*-bin-win-vulkan-x64\.zip$' }
        'cpu'    { '^llama-.*-bin-win-cpu-x64\.zip$' }
    }
    $label = if ($kind -eq 'cuda') { "cuda $cudaMajor (driver $driver)" } else { $kind }
    Say "this machine gets the $label build"

    # llmash's release carries its own llama.cpp build for CUDA 13, with the
    # changes upstream does not have: chained drafting and one CUDA graph per
    # graph shape. Every other case takes the matching upstream build.
    $rel = $null; $asset = $null; $cudart = $null; $own = $null
    if ($kind -eq 'cuda' -and $cudaMajor -eq '13') {
        $own = $release.assets | Where-Object { $_.name -eq "llmash-runtime-win-cuda-$cudaMajor-x64.zip" } | Select-Object -First 1
    }
    if ($own) {
        $rel = $release; $asset = $own
    } else {
        try {
            foreach ($cand in (Invoke-RestMethod $Releases -Headers @{ 'User-Agent' = 'llmash-installer' } -TimeoutSec 30)) {
                $asset = $cand.assets | Where-Object { $_.name -match $pattern } | Select-Object -First 1
                if ($asset) { $rel = $cand; break }
            }
        } catch {
            Warn "could not read llama.cpp's releases ($($_.Exception.Message))"
        }
    }
    if (-not $asset) {
        Warn 'no matching llama.cpp build found; get one from https://github.com/ggml-org/llama.cpp/releases'
        Say  "and unzip it into  $RtDir"
    } else {
        if ($kind -eq 'cuda' -and -not $own) {
            $haveCudart = Get-Command "cublas64_$cudaMajor.dll" -ErrorAction SilentlyContinue
            if (-not $haveCudart) {
                $cudart = $rel.assets | Where-Object { $_.name -match "^cudart-llama-bin-win-cuda-$cudaMajor\.[0-9]+-x64\.zip$" } | Select-Object -First 1
            }
        }
        $total = $asset.size + $(if ($cudart) { $cudart.size } else { 0 })
        $what = if ($own) { 'llmash runtime' } else { 'llama.cpp' }
        Say "$what $($rel.tag_name), about $(MB $total) MB"
        # the runtime in place stays until the new one is downloaded, checked and unpacked
        $stage = "$RtDir.new"
        if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
        New-Item -ItemType Directory -Force $stage | Out-Null
        try {
            $files = @($asset, $cudart) | Where-Object { $_ }
            foreach ($a in $files) {
                Fetch $a (Join-Path $env:TEMP $a.name)
            }
            foreach ($a in $files) {
                $tmp = Join-Path $env:TEMP $a.name
                Expand-Archive -Path $tmp -DestinationPath $stage -Force
                Remove-Item $tmp -Force
            }
            $inner = Get-ChildItem $stage -Recurse -Filter 'llama-server.exe' | Select-Object -First 1
            if (-not $inner) { throw 'the download did not contain llama-server.exe' }
            if ($inner.DirectoryName -ne $stage) {
                Get-ChildItem $inner.DirectoryName | Move-Item -Destination $stage -Force
                Get-ChildItem $stage -Directory | Where-Object { -not (Get-ChildItem $_.FullName -Recurse -File) } | Remove-Item -Recurse -Force
            }
            Get-ChildItem $stage -Recurse -File -EA SilentlyContinue | Unblock-File -EA SilentlyContinue
            Write-RuntimeNotice $stage
            $old = "$RtDir.old"
            if (Test-Path $old) { Remove-Item $old -Recurse -Force }
            if (Test-Path $RtDir) { Rename-Item $RtDir $old }
            Rename-Item $stage $RtDir
            Remove-Item $old -Recurse -Force -EA SilentlyContinue
            if (Test-Path $RtExe) {
                $rtInfo = @{ tag = $rel.tag_name; kind = $kind; asset = $asset.name; own = [bool]$own }
                Good "$what $($rel.tag_name) ($kind) in $RtDir"
            } else {
                Warn 'the download did not contain llama-server.exe'
            }
        } catch {
            Remove-Item $stage -Recurse -Force -EA SilentlyContinue
            Warn "download failed ($($_.Exception.Message))"
            if (Test-Path $RtExe) { Say 'kept the runtime already here' }
            else { Say "get $($asset.name) from https://github.com/ggml-org/llama.cpp/releases and unzip it into  $RtDir" }
        }
    }
}

@{ version = $version; repo = $Repo; installed = (Get-Date).ToString('o'); runtime = $rtInfo } |
    ConvertTo-Json | Set-Content (Join-Path $Root 'install.json') -Encoding UTF8

# --------------------------------------------------------------------- shims
Step 'Installing commands'
$names = $Shims
if (-not $NoOllama) { $names += 'ollama' }
foreach ($n in $names) {
    Remove-Item (Join-Path $BinDir "$n.cmd") -Force -EA SilentlyContinue
    Copy-Item $exe (Join-Path $BinDir "$n.exe") -Force
    Say $n
}

# a machine install is on every user's PATH, a user install on this user's
$pathScope = if ($Elevated -and $Root -eq (Join-Path $env:ProgramData 'llmash')) { 'Machine' } else { 'User' }
$userPath = [Environment]::GetEnvironmentVariable('Path', $pathScope)
if ($userPath -notlike "*$BinDir*") {
    [Environment]::SetEnvironmentVariable('Path', "$BinDir;$userPath", $pathScope)
    $env:Path = "$BinDir;$env:Path"
    Good 'added to PATH'
} else {
    Good 'already on PATH'
}

# --------------------------------------------------------- Settings > Apps
New-Item -Path $RegKey -Force | Out-Null
$reg = @{
    DisplayName     = 'llmash'
    DisplayVersion  = $version
    Publisher       = 'llmash'
    InstallLocation = $Root
    InstallDate     = (Get-Date).ToString('yyyyMMdd')
    UninstallString = "`"$exe`" uninstall"
    DisplayIcon     = "$Root\llmash.ico"
    URLInfoAbout    = $Origin
    NoModify        = 1
    NoRepair        = 1
}
foreach ($k in $reg.Keys) {
    $t = if ($reg[$k] -is [int]) { 'DWord' } else { 'String' }
    Set-ItemProperty -Path $RegKey -Name $k -Value $reg[$k] -Type $t
}
$size = [int]((Get-ChildItem $Root -Recurse -File -EA SilentlyContinue | Measure-Object Length -Sum).Sum / 1KB)
Set-ItemProperty -Path $RegKey -Name EstimatedSize -Value $size -Type DWord
Good 'registered in Settings > Apps'

# ------------------------------------------------------------------- startup
if (-not $NoStartup) {
    Step 'Starting at login'
    $ws = New-Object -ComObject WScript.Shell
    $s  = $ws.CreateShortcut($Lnk)
    $s.TargetPath       = $exew
    $s.Arguments        = 'tray'
    $s.WorkingDirectory = $Root
    $s.WindowStyle      = 7
    $s.IconLocation     = "$Root\llmash.ico"
    $s.Description      = 'llmash'
    $s.Save()
    Good 'enabled, silent, with the tray icon'

} else {
    Set-Content (Join-Path $Root 'tray.json') '{"startup": false}' -Encoding ASCII
}

# ---------------------------------------------------------------------- ollama
# Both want port 11434, so only one of them can be the server.
#
# Ollama starts itself from the Run key, not from a Startup shortcut, so
# renaming a shortcut that is not there left it starting anyway. The Run
# entry is saved into ollama-startup.json before it is deleted, because the
# key is the only record of it and uninstall has to put it back.
$ollamaLnk   = Join-Path $Startup 'Ollama.lnk'
$ollamaProcs = @(Get-Process -Name 'ollama', 'ollama app', 'ollama_llama_server' -ErrorAction SilentlyContinue)
$runKey      = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
$ollamaRun   = @()
if (Test-Path $runKey) {
    $props = Get-ItemProperty $runKey
    foreach ($p in $props.PSObject.Properties) {
        if ($p.Name -like 'PS*') { continue }
        if ("$($p.Value)" -match 'ollama') { $ollamaRun += @{ name = $p.Name; value = "$($p.Value)" } }
    }
}
$ollamaAtLogin = (Test-Path $ollamaLnk) -or $ollamaRun.Count
if (-not $NoOllama -and ($ollamaProcs.Count -or $ollamaAtLogin)) {
    Step 'Ollama'
    if ($ollamaProcs.Count) { Say 'Ollama is running' }
    if ($ollamaAtLogin)     { Say 'Ollama starts at login' }
    Say 'llmash serves the same API on the same port, so they cannot both run.'
    if (Ask 'Close Ollama and take it off startup?') {
        if ($ollamaProcs.Count) {
            $ollamaProcs | Stop-Process -Force -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 2
            Good 'closed Ollama'
        }
        if (Test-Path $ollamaLnk) {
            Move-Item $ollamaLnk "$ollamaLnk.disabled" -Force
        }
        if ($ollamaRun.Count) {
            $ollamaRun | ConvertTo-Json -Depth 3 |
                Set-Content (Join-Path $Root 'ollama-startup.json') -Encoding UTF8
            foreach ($e in $ollamaRun) { Remove-ItemProperty $runKey -Name $e.name -Force }
        }
        if ($ollamaAtLogin) { Good 'took Ollama off startup (put back by llmash uninstall)' }
    } else {
        Warn 'left Ollama alone; whichever starts first will hold port 11434'
    }
}

# --------------------------------------------------------- ollama's models
# One setting, OLLAMA_MODELS (LLMASH_MODELS is the same thing under llmash's
# name), read for what it points at: an Ollama store, which llmash reads
# directly and pulls into, or a folder of GGUFs, which it reads in place.
# `llmash models set` writes the same setting to local.json. A store a
# previous install used is read alongside.
function EnvAny($name) {
    $v = [Environment]::GetEnvironmentVariable($name, 'Process')
    if (-not $v) { $v = [Environment]::GetEnvironmentVariable($name, 'User') }
    if (-not $v) { $v = [Environment]::GetEnvironmentVariable($name, 'Machine') }
    return $v
}
function IsStore($p) { return [bool]($p -and (Test-Path (Join-Path $p 'manifests'))) }
function IsGgufFolder($p) {
    return [bool]($p -and (Test-Path $p) -and -not (IsStore $p) -and
        @(Get-ChildItem $p -Recurse -Filter '*.gguf' -File -EA SilentlyContinue).Count)
}
$ollamaStore = Join-Path $env:USERPROFILE '.ollama\models'
$modelsVar = EnvAny 'OLLAMA_MODELS'
if (-not $modelsVar) { $modelsVar = EnvAny 'LLMASH_MODELS' }

$localPath = Join-Path $Root 'local.json'
$localCfg = @{}
if (Test-Path $localPath) {
    try { (Get-Content $localPath -Raw | ConvertFrom-Json).PSObject.Properties |
            ForEach-Object { $localCfg[$_.Name] = $_.Value } } catch { $localCfg = @{} }
} elseif ($carried) {
    $carried.PSObject.Properties | ForEach-Object { $localCfg[$_.Name] = $_.Value }
    Say 'settings carried over from the other install'
}

$extras = @()
if ($localCfg['extra_roots']) { $extras = @($localCfg['extra_roots']) }
$previous = $localCfg['models_root']

# models_root: the variable when set, else a folder of GGUFs a previous
# `llmash models set` chose, else Ollama's store
$modelsRoot = $ollamaStore
if ($modelsVar) { $modelsRoot = $modelsVar }
# A root already chosen is kept whichever shape it has: a folder of loose
# GGUFs, or a store moved off the system drive. Testing only for the folder
# sent an upgrade back to the default under the profile every time.
elseif ((IsGgufFolder $previous) -or (IsStore $previous)) { $modelsRoot = $previous }
# the store is the setting when it is one (or does not exist yet), else Ollama's own
$ollamaModels = if ((IsStore $modelsRoot) -or -not (Test-Path $modelsRoot)) { $modelsRoot } else { $ollamaStore }
if ((IsStore $previous) -and ((Resolve-Path $previous -EA SilentlyContinue).Path -ne (Resolve-Path $ollamaModels -EA SilentlyContinue).Path)) {
    if ($extras -notcontains $previous) { $extras += $previous }
}
$localCfg['models_root'] = $modelsRoot
if ($extras.Count) { $localCfg['extra_roots'] = $extras }
[IO.File]::WriteAllText($localPath, ($localCfg | ConvertTo-Json -Depth 10), (New-Object Text.UTF8Encoding $false))
$count = @(Get-ChildItem (Join-Path $ollamaModels 'manifests') -Recurse -File -EA SilentlyContinue).Count
Step 'Models'
if ($count -gt 0) { Say ("{0} model(s) already in {1}; llmash serves them from there and pulls into it" -f $count, $ollamaModels) }
else { Say "models go in $ollamaModels" }
if (IsGgufFolder $modelsRoot) {
    $n = @(Get-ChildItem $modelsRoot -Recurse -Filter '*.gguf' -File -EA SilentlyContinue).Count
    Say ("reading the {0} GGUF(s) in {1} where they are" -f $n, $modelsRoot)
}
foreach ($e in $extras) { Say "also reading the models in $e" }

# --------------------------------------------------------------------- start
Step 'Starting llmash'
function PortBusy { try { $null = Invoke-WebRequest 'http://127.0.0.1:11434/' -UseBasicParsing -TimeoutSec 2; return $true } catch { return $false } }
$busy = PortBusy
if ($busy) {
    if ($upgrade) {
        Warn 'something else is already on 11434 (an older llmash?); restart it with:  llmash start'
    } else {
        Warn 'port 11434 is already in use, not starting a second server'
        Say  'stop whatever holds it, then run:  llmash start'
    }
} else {
    $started = $true
    try {
        Start-Process -FilePath $exew -ArgumentList 'tray' -WorkingDirectory $Root -WindowStyle Hidden
    } catch {
        $started = $false
        $msg = $_.Exception.Message
        if ($msg -match 'virus|potentially unwanted|1265|225') {
            Warn 'your antivirus blocked llmashw.exe from starting'
            Say  'Everything is installed and the command line works; only the tray was stopped.'
            Say  'llmash is unsigned, and a freshly built program with no reputation is a common false positive.'
            Say  'Allow it in your antivirus (in Windows Security it is under Protection history), then:  llmash start'
            Say  'Reporting it also helps everyone else: https://www.microsoft.com/en-us/wdsi/filesubmission'
        } else {
            Warn "could not start the tray: $msg"
            Say  'Everything is installed; start it yourself with:  llmash start'
        }
    }
    $ok = $false
    if (-not $started) { $ok = $null }
    foreach ($i in 1..40) {
        Start-Sleep -Milliseconds 400
        if (PortBusy) { $ok = $true; break }
    }
    if ($ok) { Good 'listening on 127.0.0.1:11434 - look for the icon in the tray' } elseif ($null -eq $ok) { } else { Warn 'not answering yet; try:  llmash start' }
}

Write-Host ''
Write-Host "  llmash $version is ready." -ForegroundColor Green
Write-Host ''
Write-Host '    llmash install qwen3.6:a3b'
Write-Host '    llmash run qwen3.6:a3b'
Write-Host '    llmash list'
Write-Host '    llmash start        (if you closed it)'
Write-Host ''
if (-not $NoOllama) { Say '`ollama` now runs llmash too, so anything already pointed at Ollama keeps working.' }
Say 'Open a new terminal to pick up the PATH change.   Remove with:  llmash uninstall'
Write-Host ''
