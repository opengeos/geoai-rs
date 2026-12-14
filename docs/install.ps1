# Installs the geoai command-line tool from its GitHub release, on Windows:
#
#     powershell -ExecutionPolicy ByPass -c "irm https://rust.opengeoai.org/install.ps1 | iex"
#
# Settings, from the environment:
#   GEOAI_VERSION         the release to install (0.2.0 or v0.2.0); the latest by default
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
            $version = (Invoke-RestMethod "https://api.github.com/repos/$repo/releases/latest").tag_name
        } catch {
            throw "Could not find the latest release of $repo; set GEOAI_VERSION to the version to install"
        }
    }
    $version = "v" + $version.TrimStart("v")

    $installDir = $env:GEOAI_INSTALL_DIR
    if (-not $installDir) { $installDir = Join-Path $env:USERPROFILE ".local\bin" }
    $base = $env:GEOAI_DOWNLOAD_URL
    if (-not $base) { $base = "https://github.com/$repo/releases/download/$version" }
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
        $expected = ((Get-Content "$zip.sha256" -Raw).Trim() -split "\s+")[0]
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

    if ($env:GEOAI_NO_MODIFY_PATH) {
        if (-not (($env:Path -split ";") -contains $installDir)) {
            Write-Host "geoai-installer: $installDir is not on your PATH"
        }
    } else {
        $regKey = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey("Environment", $true)
        try {
            $userPath = $regKey.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
            if (-not (($userPath -split ";") -contains $installDir)) {
                $newPath = (@($installDir) + ($userPath -split ";" | Where-Object { $_ })) -join ";"
                $regKey.SetValue("Path", $newPath, [Microsoft.Win32.RegistryValueKind]::ExpandString)
                Write-Host "geoai-installer: added $installDir to your PATH"
            }
        } finally {
            $regKey.Close()
        }
        # This session too (the script runs in the caller's, with irm | iex), which may predate
        # the user PATH having it.
        if (-not (($env:Path -split ";") -contains $installDir)) { $env:Path = "$installDir;$env:Path" }
    }
    & (Join-Path $installDir "geoai.exe") --version
}

Install-GeoAi
