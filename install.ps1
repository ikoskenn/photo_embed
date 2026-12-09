# photo-embed installer for Windows. Installs (or updates) photo-embed, starts it at logon in the
# background and opens it in the browser. In PowerShell:
#
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/ikoskenn/photo_embed/main/install.ps1 | iex"
#
# Run it again to update. Settings (environment variables, e.g. $env:PHOTO_EMBED_PORT = "8766"):
#   PHOTO_EMBED_FACES=0        leave out face recognition (InsightFace; its models are for
#                              non-commercial use; it stays off until turned on in the web page)
#   PHOTO_EMBED_PORT=8765      the port of the web page
#   PHOTO_EMBED_SOURCE=...     a version (v0.2.0), a branch (main), an archive URL or a local folder;
#                              default: the latest release, else main
#   PHOTO_EMBED_NO_SERVICE=1   install only: no background task, no browser
#   PHOTO_EMBED_NO_BROWSER=1   don't open the browser
#   PHOTO_EMBED_TORCH=cpu      the PyTorch build (uv's --torch-backend: cpu, auto, cu128, ...);
#                              default: auto with an NVIDIA driver, else cpu

function Install-PhotoEmbed {
    $ErrorActionPreference = "Stop"
    $Repo = "ikoskenn/photo_embed"
    $Port = if ($env:PHOTO_EMBED_PORT) { $env:PHOTO_EMBED_PORT } else { "8765" }
    $Url = "http://127.0.0.1:$Port"
    function Say($msg) { Write-Host "==> $msg" -ForegroundColor Cyan }

    # 1. uv: installs Python and photo-embed's packages, kept apart from the rest of the system
    $OrigPath = $env:Path
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Say "Installing uv (https://docs.astral.sh/uv)"
        powershell -ExecutionPolicy ByPass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            Write-Error "uv was installed but is not on PATH; open a new PowerShell window and run this again"
            return
        }
    }

    # 2. what to install
    $Source = $env:PHOTO_EMBED_SOURCE
    if (-not $Source) {
        try { $Source = (Invoke-RestMethod "https://api.github.com/repos/$Repo/releases/latest").tag_name } catch { }
        if (-not $Source) { $Source = "main" }
    }
    if (Test-Path -PathType Container $Source) {
        $Spec = ([System.Uri](Resolve-Path $Source).Path).AbsoluteUri
    } elseif ($Source -match "://") {
        $Spec = $Source
    } elseif ($Source -match "^v[0-9]") {
        $Spec = "https://github.com/$Repo/archive/refs/tags/$Source.zip"
    } else {
        $Spec = "https://github.com/$Repo/archive/refs/heads/$Source.zip"
    }
    $Extra = if ($env:PHOTO_EMBED_FACES -eq "0") { "" } else { "[faces]" }

    # 3. an update: stop the running server first; Windows can't replace files that are in use
    #    ("failed to remove directory"). Its background task is set up again below.
    $ToolDir = Join-Path (uv tool dir) "photo-embed"
    $Running = @(Get-Process -ErrorAction SilentlyContinue |
                 Where-Object { $_.Path -and $_.Path.StartsWith($ToolDir, [StringComparison]::OrdinalIgnoreCase) })
    if ($Running.Count -gt 0) {
        Say "Stopping the running photo-embed to update it"
        try { schtasks /End /TN photo-embed *> $null } catch { }   # else the task would restart it
        $Running | Stop-Process -Force -ErrorAction SilentlyContinue
        $Running | Wait-Process -Timeout 30 -ErrorAction SilentlyContinue
    }

    # 4. photo-embed itself, with the PyTorch build for this computer: with an NVIDIA driver uv's
    #    choice (CUDA), else the much smaller CPU build. Not uv's choice everywhere: it picks the
    #    Intel GPU build ("xpu") for Intel graphics, which photo-embed doesn't use and which fails
    #    without Intel's GPU runtime ("Error loading ...\torch\lib\shm.dll").
    $Torch = if ($env:PHOTO_EMBED_TORCH) { $env:PHOTO_EMBED_TORCH }
             elseif (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { "auto" } else { "cpu" }
    $Xpu = Get-ChildItem (Join-Path $ToolDir "Lib\site-packages") -Directory -Filter "torch-*+xpu.dist-info" -ErrorAction SilentlyContinue
    if ($Torch -ne "xpu" -and $Xpu) {
        Say "Replacing the Intel GPU build of PyTorch that an earlier install chose"
        try { uv tool uninstall photo-embed *> $null } catch { }
    }
    Say "Installing photo-embed$Extra ($Source, PyTorch: $Torch); the first install downloads about 1 GB"
    uv tool install --python 3.12 --torch-backend $Torch --force --reinstall-package photo-embed --reinstall-package torch "photo-embed$Extra @ $Spec"
    if ($LASTEXITCODE -ne 0) { Write-Error "installing photo-embed failed"; return }
    $Bin = uv tool dir --bin
    $Pe = Join-Path $Bin "photo-embed.exe"
    if (-not (Test-Path $Pe)) { Write-Error "photo-embed was not installed"; return }
    $NewWindow = $null
    if (($OrigPath -split ";") -notcontains $Bin) {
        try { uv tool update-shell *> $null } catch { }   # on PATH in new windows (the user PATH)...
        $env:Path = "$Bin;$env:Path"   # ...and here, when run as .\install.ps1 (the one-liner is its own PowerShell)
        $NewWindow = "To use the photo-embed command, open a new PowerShell window (this one doesn't know it yet)."
    }
    if ($env:PHOTO_EMBED_NO_SERVICE -eq "1") { Say "Installed. Start it with: & `"$Pe`" serve"; if ($NewWindow) { Say $NewWindow }; return }

    # 5. the background task (Task Scheduler, at logon), then the browser
    Say "Starting photo-embed in the background"
    & $Pe service install --port $Port
    if ($LASTEXITCODE -ne 0) {
        Say "The background task could not be set up. Start photo-embed yourself with: & `"$Pe`" serve"
        return
    }
    $ok = $false
    for ($i = 0; $i -lt 90 -and -not $ok; $i++) {
        try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "$Url/" | Out-Null; $ok = $true } catch { Start-Sleep 1 }
    }
    if (-not $ok) { Write-Error "the server did not answer at $Url; see: photo-embed service status"; return }
    Say "photo-embed is running at $Url"
    Say "Add your photo folders on that page. Later: photo-embed service status | uninstall"
    if ($NewWindow) { Say $NewWindow }
    if ($env:PHOTO_EMBED_NO_BROWSER -ne "1") { Start-Process $Url }
}

Install-PhotoEmbed
