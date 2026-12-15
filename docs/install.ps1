# Installs the geoai command-line tool from its GitHub release, on Windows:
#
#     powershell -ExecutionPolicy ByPass -c "irm https://rust.opengeoai.org/install.ps1 | iex"
#
# Settings, from the environment:
#   GEOAI_VERSION         the release to install (0.3.1 or v0.3.1); the latest by default
#   GEOAI_INSTALL_DIR     where to put the binary; %USERPROFILE%\.local\bin by default
#   GEOAI_DOWNLOAD_URL    the directory the archives are downloaded from, for a mirror; the
#                         GitHub release by default
#   GEOAI_NO_MODIFY_PATH  set to leave the user's PATH as it is
#
# On Linux and macOS, use install.sh.

function Install-GeoAi {
    $ErrorActionPreference = "Stop"
    # Invoke-WebRequest's progress bar slows downloads down many times in Windows PowerShell.
    $ProgressPreference = "SilentlyContinue"
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $repo = "opengeos/geoai-rs"
    $arch = $env:PROCESSOR_ARCHITECTURE
    try { $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString() } catch {}
    switch ($arch) {
        { $_ -in "X64", "AMD64" } { $target = "x86_64-pc-windows-msvc" }
        default { throw "No prebuilt geoai binary for Windows $arch; install it with cargo install geoai-cli" }
    }

    $version = $env:GEOAI_VERSION
    if (-not $version) {
        try {
            $headers = @{ "User-Agent" = "geoai-installer" }
            $version = (Invoke-RestMethod "https://api.github.com/repos/$repo/releases/latest" -Headers $headers).tag_name
        } catch {
            throw "Could not find the latest release of $repo; set GEOAI_VERSION to the version to install"
        }
    }
    $version = "v" + $version.TrimStart("v")
    if ($version -notmatch '^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$' -or $version.Contains('..')) {
        throw "Invalid GEOAI_VERSION '$version'; expected semver like v0.3.1"
    }

    $installDir = $env:GEOAI_INSTALL_DIR
    if (-not $installDir) { $installDir = Join-Path $env:USERPROFILE ".local\bin" }
    $base = $env:GEOAI_DOWNLOAD_URL
    if (-not $base) { $base = "https://github.com/$repo/releases/download/$version" }
    $base = $base.TrimEnd("/")
    if ($base -notmatch '^https://') {
        throw "Refusing non-HTTPS GEOAI_DOWNLOAD_URL: $base"
    }
    $name = "geoai-cli-$version-$target"

    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ([System.IO.Path]::GetRandomFileName())
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        Write-Host "geoai-installer: downloading geoai $version for $target"
        $zip = Join-Path $tmp "$name.zip"
        try {
            Invoke-WebRequest "$base/$name.zip" -OutFile $zip -UseBasicParsing
            Invoke-WebRequest "$base/$name.zip.sha256" -OutFile "$zip.sha256" -UseBasicParsing
        } catch {
            throw "Could not download geoai $version for $target ($($_.Exception.Message)); install it with cargo install geoai-cli"
        }
        $checksumRaw = Get-Content "$zip.sha256" -Raw
        if ([string]::IsNullOrWhiteSpace($checksumRaw)) {
            throw "Empty checksum file for $name.zip"
        }
        $expected = ($checksumRaw.Trim() -split "\s+")[0]
        if ($expected -notmatch '^[0-9a-fA-F]{64}$') {
            throw "Invalid SHA-256 checksum format in $name.zip.sha256"
        }
        if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $expected.ToUpper()) {
            throw "Checksum mismatch for $name.zip"
        }

        Expand-Archive $zip -DestinationPath $tmp
        New-Item -ItemType Directory -Path $installDir -Force | Out-Null
        Copy-Item (Join-Path $tmp "$name\geoai.exe") (Join-Path $installDir "geoai.exe") -Force
        Write-Host "geoai-installer: installed $(Join-Path $installDir 'geoai.exe')"
    } finally {
        Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }

    $normInstallDir = $installDir.TrimEnd("\")
    $hasInstallDir = {
        param([string]$pathValue)
        ($pathValue -split ";") | Where-Object { $_.TrimEnd("\") -ieq $normInstallDir }
    }

    if ($env:GEOAI_NO_MODIFY_PATH) {
        if (-not (& $hasInstallDir $env:Path)) {
            Write-Host "geoai-installer: $installDir is not on your PATH"
        }
    } else {
        $regKey = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey("Environment", $true)
        $pathUpdated = $false
        try {
            $userPath = $regKey.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
            if (-not (& $hasInstallDir $userPath)) {
                $entries = @($installDir) + @($userPath -split ";" | Where-Object { $_ })
                $newPath = $entries -join ";"
                $regKey.SetValue("Path", $newPath, [Microsoft.Win32.RegistryValueKind]::ExpandString)
                $pathUpdated = $true
                Write-Host "geoai-installer: added $installDir to your PATH"
            }
        } finally {
            $regKey.Close()
        }
        if ($pathUpdated) {
            try {
                if (-not ("GeoAi.NativeMethods" -as [type])) {
                    Add-Type -Namespace "GeoAi" -Name "NativeMethods" -MemberDefinition @'
[DllImport("user32.dll", SetLastError = true, CharSet = CharSet.Auto)]
public static extern IntPtr SendMessageTimeout(
    IntPtr hWnd, uint Msg, UIntPtr wParam, string lParam,
    uint fuFlags, uint uTimeout, out UIntPtr lpdwResult);
'@
                }
                $result = [UIntPtr]::Zero
                [void][GeoAi.NativeMethods]::SendMessageTimeout(
                    [IntPtr]0xffff, 0x001A, [UIntPtr]::Zero, "Environment", 2, 5000, [ref]$result
                )
            } catch {
                # Best-effort broadcast; new logon sessions still read the registry value.
            }
        }
        # This session too (the script runs in the caller's, with irm | iex), which may predate
        # the user PATH having it.
        if (-not (& $hasInstallDir $env:Path)) { $env:Path = "$installDir;$env:Path" }
    }
    & (Join-Path $installDir "geoai.exe") --version
}

Install-GeoAi
