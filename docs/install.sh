#!/bin/sh
# Installs the geoai command-line tool from its GitHub release, on Linux and macOS:
#
#     curl -LsSf https://rust.opengeoai.org/install.sh | sh
#
# Settings, from the environment:
#   GEOAI_VERSION        the release to install (0.3.1 or v0.3.1); the latest by default
#   GEOAI_INSTALL_DIR    where to put the binary; $XDG_BIN_HOME or ~/.local/bin by default
#   GEOAI_DOWNLOAD_URL   the directory the archives are downloaded from, for a mirror; the
#                        GitHub release by default
#
# On Windows, use install.ps1. Elsewhere: pip install geoai-rs, or cargo install geoai-cli.

set -eu

REPO="opengeos/geoai-rs"

say() {
    printf 'geoai-installer: %s\n' "$1"
}

err() {
    say "error: $1" >&2
    exit 1
}

has() {
    command -v "$1" > /dev/null 2>&1
}

# download URL FILE: FILE "-" writes to standard output.
download() {
    case "$1" in
        https://*) ;;
        *) err "refusing non-HTTPS URL: $1" ;;
    esac
    if has curl; then
        curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL "$1" -o "$2"
    elif has wget; then
        wget --secure-protocol=TLSv1_2 --https-only -q "$1" -O "$2"
    else
        err "neither curl nor wget is installed"
    fi
}

# The Rust target triple of the release binary for this machine.
target() {
    os=$(uname -s)
    arch=$(uname -m)
    case "$arch" in
        x86_64 | amd64) arch=x86_64 ;;
        aarch64 | arm64) arch=aarch64 ;;
        *) err "no geoai binary for $arch; install it with cargo install geoai-cli" ;;
    esac
    case "$os" in
        Linux) echo "$arch-unknown-linux-gnu" ;;
        Darwin)
            # An x86_64 shell under Rosetta on Apple silicon: install the native binary.
            if [ "$arch" = x86_64 ] && [ "$(sysctl -n hw.optional.arm64 2> /dev/null || true)" = 1 ]; then
                arch=aarch64
            fi
            echo "$arch-apple-darwin"
            ;;
        MINGW* | MSYS* | CYGWIN*)
            err "on Windows, run in PowerShell: irm https://rust.opengeoai.org/install.ps1 | iex"
            ;;
        *) err "no geoai binary for $os; install it with cargo install geoai-cli" ;;
    esac
}

# The tag of the latest release: from where github.com/$REPO/releases/latest redirects with curl
# (not rate-limited as the GitHub API is), from the API with wget.
latest() {
    if has curl; then
        url=$(curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest") || return 1
        tag="${url##*/}"
    else
        json=$(download "https://api.github.com/repos/$REPO/releases/latest" -) || return 1
        tag=$(printf '%s\n' "$json" | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1)
    fi
    case "$tag" in
        v[0-9]*) echo "$tag" ;;
        *) return 1 ;;
    esac
}

validate_version() {
    case "$1" in
        "" | *[!0-9A-Za-z.+-]*)
            err "invalid GEOAI_VERSION '$1'; expected semver like v0.3.1"
            ;;
        *..*)
            err "invalid GEOAI_VERSION '$1'; path traversal is not allowed"
            ;;
    esac
    if ! printf '%s\n' "$1" | grep -Eq '^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$'; then
        err "invalid GEOAI_VERSION '$1'; expected semver like v0.3.1"
    fi
}

validate_sha256_hex() {
    digest=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
    if [ "${#digest}" -ne 64 ]; then
        return 1
    fi
    case "$digest" in
        *[!0-9a-f]*) return 1 ;;
    esac
    printf '%s\n' "$digest"
}

sha256() {
    if has sha256sum; then
        out=$(sha256sum "$1") || return 1
    elif has shasum; then
        out=$(shasum -a 256 "$1") || return 1
    else
        err "neither sha256sum nor shasum is installed, to verify the download"
    fi
    printf '%s\n' "${out%% *}"
}

main() {
    target=$(target)

    version="${GEOAI_VERSION:-}"
    if [ -z "$version" ]; then
        version=$(latest) ||
            err "could not find the latest release of $REPO; set GEOAI_VERSION to the version to install"
    fi
    version="v${version#v}"
    validate_version "$version"

    install_dir="${GEOAI_INSTALL_DIR:-${XDG_BIN_HOME:-$HOME/.local/bin}}"
    base="${GEOAI_DOWNLOAD_URL:-https://github.com/$REPO/releases/download/$version}"
    base="${base%/}"
    name="geoai-cli-$version-$target"

    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    trap 'rm -rf "$tmp"; exit 130' INT
    trap 'rm -rf "$tmp"; exit 143' TERM
    trap 'rm -rf "$tmp"; exit 129' HUP

    say "downloading geoai $version for $target"
    # curl and wget print the cause (a 404 when the release has no binary for this target).
    download "$base/$name.tar.gz" "$tmp/$name.tar.gz" ||
        err "could not download geoai $version for $target; install it with cargo install geoai-cli"
    download "$base/$name.tar.gz.sha256" "$tmp/$name.tar.gz.sha256" ||
        err "could not download the checksum of $name.tar.gz"

    expected_raw=$(awk 'NR==1 { print $1 }' "$tmp/$name.tar.gz.sha256")
    expected=$(validate_sha256_hex "$expected_raw") ||
        err "invalid checksum file for $name.tar.gz"
    actual_raw=$(sha256 "$tmp/$name.tar.gz") ||
        err "failed to compute SHA-256 checksum for $name.tar.gz"
    actual=$(validate_sha256_hex "$actual_raw") ||
        err "failed to parse computed SHA-256 checksum for $name.tar.gz"
    [ "$actual" = "$expected" ] || err "checksum mismatch for $name.tar.gz"

    tar -xzf "$tmp/$name.tar.gz" -C "$tmp" "$name/geoai"
    mkdir -p "$install_dir"
    staged=$(mktemp "$install_dir/geoai.XXXXXX")
    trap 'rm -rf "$tmp" "$staged"' EXIT
    cp "$tmp/$name/geoai" "$staged"
    chmod 755 "$staged"
    mv -f "$staged" "$install_dir/geoai"

    "$install_dir/geoai" --version > /dev/null || err "the installed $install_dir/geoai does not run"
    say "installed $("$install_dir/geoai" --version) in $install_dir"

    case ":$PATH:" in
        *":$install_dir:"*) ;;
        *)
            say "$install_dir is not on your PATH; add it in your shell's startup file:"
            # $PATH is for the startup file to expand, not this script.
            # shellcheck disable=SC2016
            printf '\n    export PATH="%s:$PATH"\n\n' "$install_dir"
            ;;
    esac
}

main "$@"
