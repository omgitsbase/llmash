#!/bin/sh
# llmash installer for Linux.
#
#   curl -fsSL https://raw.githubusercontent.com/omgitsbase/llmash/main/install.sh | sh
#
# Run as yourself it installs for you alone, into ~/.local, as a user service.
# Run as root (sudo sh) it installs for the machine, into /usr/local, as a
# system service under its own unprivileged account, llmash.
#
#   --dir <path>    install somewhere other than ~/.local or /usr/local
#   --user          install for this user only, even as root
#   --system        install for the machine (asks for sudo when not root)
#   --no-service    skip the systemd unit (--service puts it back)
#   --no-ollama     do not take over the `ollama` command (--ollama takes it)
#   --runtime <k>   llama.cpp build to fetch: auto, cuda, vulkan, rocm, cpu, none
#   --dry-run       say what it would do, download nothing
#   --uninstall     remove what this installed (models are kept)
#   --yes           answer yes to every prompt
#
# A later run, such as `llmash update`, keeps what an earlier one was told
# about the service, the ollama command and the runtime.

set -eu

REPO=${LLMASH_REPO:-omgitsbase/llmash}
PREFIX=
SERVICE=
SYSTEM=
SHADOW_OLLAMA=
RUNTIME=
UNINSTALL=0
DOWNLOAD=1
TAG=

while [ $# -gt 0 ]; do
    case $1 in
        --dir) PREFIX=$2; shift 2 ;;
        --user) SYSTEM=0; shift ;;
        --system) SYSTEM=1; shift ;;
        --service) SERVICE=1; shift ;;
        --no-service) SERVICE=0; shift ;;
        --ollama) SHADOW_OLLAMA=1; shift ;;
        --no-ollama) SHADOW_OLLAMA=0; shift ;;
        --runtime) RUNTIME=$2; shift 2 ;;
        --tag) TAG=$2; shift 2 ;;
        --dry-run) DOWNLOAD=0; shift ;;
        --uninstall) UNINSTALL=1; shift ;;
        --yes|-y) shift ;;
        *) echo "unknown option: $1" >&2; exit 1 ;;
    esac
done

# `llmash update` up to 0.4.33 passed the program's own folder, <prefix>/lib/llmash
case ${PREFIX%/} in
    */lib/llmash)
        if [ -f "${PREFIX%/}/llmash" ]; then
            PREFIX=$(dirname "$(dirname "${PREFIX%/}")")
        fi ;;
esac

# root installs for the machine and anyone else for themselves; a folder in the home is a user install, and an
# install already serving the machine is upgraded where it is rather than doubled in the home
if [ -z "$SYSTEM" ]; then
    if [ -n "$PREFIX" ]; then
        case ${PREFIX%/}/ in "$HOME"/*) SYSTEM=0 ;; *) SYSTEM=1 ;; esac
    elif [ "$(id -u)" -eq 0 ] || [ -x /usr/local/lib/llmash/llmash ]; then
        SYSTEM=1
    else
        SYSTEM=0
    fi
fi
if [ -z "$PREFIX" ]; then
    if [ "$SYSTEM" = 1 ]; then PREFIX=/usr/local; else PREFIX=$HOME/.local; fi
fi

say()  { printf '  %s\n' "$1"; }
step() { printf '\n\033[36m> %s\033[0m\n' "$1"; }
warn() { printf '\033[33m  %s\033[0m\n' "$1"; }
die()  { printf '\n\033[31m  %s\033[0m\n' "$1" >&2; exit 1; }

SUDO=
if [ "$SYSTEM" = 1 ] && [ "$(id -u)" -ne 0 ]; then
    command -v sudo >/dev/null 2>&1 || die "this needs root; install sudo or re-run with --user"
    SUDO=sudo
fi
SVC_USER=llmash
SVC_HOME=/var/lib/llmash

BIN=$PREFIX/bin
LIB=$PREFIX/lib/llmash
UNIT=/etc/systemd/system/llmash.service
USER_UNIT=$HOME/.config/systemd/user/llmash.service
ROOT=$LIB
OPTS=$LIB/install.opts

if [ -f "$OPTS" ]; then
    while IFS='=' read -r k v; do
        case $k in
            service) [ -n "$SERVICE" ] || SERVICE=$v ;;
            ollama)  [ -n "$SHADOW_OLLAMA" ] || SHADOW_OLLAMA=$v ;;
            runtime) [ -n "$RUNTIME" ] || RUNTIME=$v ;;
        esac
    done < "$OPTS"
fi
case $SERVICE in 0|1) ;; *) SERVICE=1 ;; esac
case $SHADOW_OLLAMA in 0|1) ;; *) SHADOW_OLLAMA=1 ;; esac
[ -n "$RUNTIME" ] || RUNTIME=auto
case $RUNTIME in
    auto|cuda|vulkan|rocm|cpu|none) ;;
    *) echo "--runtime takes auto, cuda, vulkan, rocm, cpu or none" >&2; exit 1 ;;
esac

if [ "$UNINSTALL" = 1 ]; then
    step 'Removing llmash'
    if [ "$SYSTEM" = 1 ]; then
        $SUDO systemctl disable --now llmash 2>/dev/null || true
        $SUDO rm -f "$UNIT"
        $SUDO systemctl daemon-reload 2>/dev/null || true
    else
        systemctl --user disable --now llmash 2>/dev/null || true
        rm -f "$USER_UNIT"
    fi
    $SUDO rm -f "$BIN/llmash"
    [ -L "$BIN/ollama" ] && $SUDO rm -f "$BIN/ollama"
    $SUDO rm -rf "$LIB"
    if [ "$SYSTEM" = 1 ] && id -u "$SVC_USER" >/dev/null 2>&1; then
        $SUDO userdel "$SVC_USER" 2>/dev/null || $SUDO deluser "$SVC_USER" 2>/dev/null || true
        say "removed the $SVC_USER account; models in $SVC_HOME were left alone"
    fi
    say 'removed; your models were left alone'
    exit 0
fi

step 'Checking this machine'
case $(uname -s) in
    Linux) ;;
    *) die "this installer is for Linux; on Windows use install.ps1" ;;
esac
case $(uname -m) in
    x86_64|amd64) ARCH=x64 ;;
    aarch64|arm64) ARCH=arm64 ;;
    *) die "no llmash build for $(uname -m)" ;;
esac
say "linux $ARCH"
command -v curl >/dev/null 2>&1 || die 'curl is needed to download llmash'

# A private channel (LLMASH_REPO other than the public repo) needs a GitHub login to read its releases: the token from
# LLMASH_GITHUB_TOKEN, GH_TOKEN or GITHUB_TOKEN, else the GitHub CLI's own (gh auth login). The public repo never gets one
TOKEN=
if [ "$REPO" != omgitsbase/llmash ]; then
    TOKEN=${LLMASH_GITHUB_TOKEN:-${GH_TOKEN:-${GITHUB_TOKEN:-}}}
    [ -n "$TOKEN" ] || TOKEN=$(gh auth token 2>/dev/null || :)
    [ -n "$TOKEN" ] || die "$REPO is private: sign in with 'gh auth login' (an account that can see it), or set LLMASH_GITHUB_TOKEN"
fi
# curl with the login when there is one (curl leaves it off the redirect to the file's host)
gh_curl() {
    if [ -n "$TOKEN" ]; then curl -H "Authorization: Bearer $TOKEN" "$@"; else curl "$@"; fi
}
# a private release's asset by name in its JSON ($1, $2): its API address, fetched with fetch_asset
asset_api() {
    awk -v n="$2" '
        /"url": *"https:\/\/api\.github\.com\/repos\/.*\/releases\/assets\/[0-9]+"/ { s = $0; sub(/.*"url": *"/, "", s); sub(/".*/, "", s); u = s }
        /"name": *"/ { s = $0; sub(/.*"name": *"/, "", s); sub(/".*/, "", s); if (u != "" && s == n) { print u; exit } }' "$1"
}
# a release asset ($1) with curl's other arguments: an API address takes the login and asks for the file itself
fetch_asset() {
    fa_url=$1
    shift
    case "$fa_url" in
        https://api.github.com/*) gh_curl -H 'Accept: application/octet-stream' "$@" "$fa_url" ;;
        *) curl "$@" "$fa_url" ;;
    esac
}
command -v tar  >/dev/null 2>&1 || die 'tar is needed to unpack llmash'

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

step 'Fetching llmash'
ASSET=llmash-linux-$ARCH.tar.gz
# the release is kept: its own llama.cpp runtime comes from it further down
API=${LLMASH_API:-https://api.github.com/repos/$REPO}
gh_curl -fsSL "$API/releases/latest" -o "$TMP/release.json" 2>/dev/null || : > "$TMP/release.json"
# --tag edge: the program from that build (every push to main is one), the runtime still from the release
PROGRAM_JSON=$TMP/release.json
if [ -n "$TAG" ]; then
    gh_curl -fsSL "$API/releases/tags/$TAG" -o "$TMP/tag.json" 2>/dev/null || die "could not read the $TAG build of $REPO"
    PROGRAM_JSON=$TMP/tag.json
fi
if [ "$DOWNLOAD" = 0 ]; then
    say "would install $ASSET into $LIB"
else
if [ -n "$TOKEN" ]; then
    URL=$(asset_api "$PROGRAM_JSON" "$ASSET")
else
    URL=$(sed -n 's/.*"browser_download_url": *"\([^"]*'"$ASSET"'\)".*/\1/p' "$PROGRAM_JSON" | head -1)
fi
if [ -z "$URL" ] && [ -z "$TOKEN" ]; then
    # A release may ship the Windows build alone. Sorted by the tag in the
    # download path, because /releases is ordered by when a release was
    # created and these are drafted well before they are published.
    URL=$(curl -fsSL "$API/releases?per_page=100" \
          | sed -n 's/.*"browser_download_url": *"\(https:[^"]*'"$ASSET"'\)".*/\1/p' \
          | sort -t/ -k8,8 -V | tail -1)
    [ -n "$URL" ] && warn "the latest release has no $ASSET; taking the newest that has one"
fi
[ -n "$URL" ] || die "no release of $REPO has $ASSET"

fetch_asset "$URL" -fsSL --progress-bar -o "$TMP/$ASSET" || die 'download failed'
$SUDO mkdir -p "$BIN" "$LIB" "$ROOT"
$SUDO tar -xzf "$TMP/$ASSET" -C "$LIB"
# a private channel is remembered, so `llmash update` reads the same repo
if [ -n "$TOKEN" ]; then
    printf '{"repo": "%s"}\n' "$REPO" | $SUDO tee "$LIB/install.json" >/dev/null
fi
$SUDO ln -sf "$LIB/llmash" "$BIN/llmash"
say "unpacked into $LIB"
# and the copy those updates put inside the install
if [ -f "$LIB/lib/llmash/llmash" ]; then
    $SUDO rm -rf "$LIB/lib/llmash" "$LIB/bin/llmash" "$LIB/bin/ollama"
    $SUDO rmdir "$LIB/lib" "$LIB/bin" 2>/dev/null || true
fi

miss=$(ldd "$LIB/llmash" 2>/dev/null | awk '/not found/{print $1}')
if [ -n "$miss" ]; then
    warn "llmash needs shared libraries this machine does not have:"
    for m in $miss; do say "    $m"; done
    say 'try one of:  apt install libcurl4   |   dnf install libcurl   |   pacman -S curl'
    die 'install stopped'
fi
"$LIB/llmash" --version >/dev/null 2>&1 || die "the downloaded llmash does not run here"
fi

if [ "$SHADOW_OLLAMA" = 1 ]; then
    if [ -e "$BIN/ollama" ] && [ ! -L "$BIN/ollama" ]; then
        warn "$BIN/ollama is a real Ollama; leaving it alone"
    elif [ "$DOWNLOAD" = 0 ]; then
        say "would also answer to \`ollama\`"
    else
        $SUDO ln -sf "$LIB/llmash" "$BIN/ollama"
        say 'also answers to `ollama`'
    fi
fi

# ------------------------------------------------------------ ollama's models
# OLLAMA_MODELS (LLMASH_MODELS is the same setting under llmash's name) points
# at either an Ollama store, which llmash reads and pulls into, or a folder of
# GGUFs, which it reads where they are. A shell's variables say nothing about a
# service's, so an installed ollama.service is read for its own.
is_store()  { [ -n "${1:-}" ] && [ -d "$1/manifests" ]; }
is_ggufs()  { [ -n "${1:-}" ] && [ -d "$1" ] && ! is_store "$1" \
              && [ -n "$(find "$1" -name '*.gguf' -print -quit 2>/dev/null)" ]; }

unit_models() {
    for f in /etc/systemd/system/ollama.service \
             /etc/systemd/system/ollama.service.d/*.conf \
             "$HOME/.config/systemd/user/ollama.service"; do
        [ -f "$f" ] || continue
        v=$(sed -n 's/^[[:space:]]*Environment=.*"\?OLLAMA_MODELS=\([^"]*\)"\?.*/\1/p' "$f" | tail -1)
        [ -n "$v" ] && { printf '%s' "$v"; return; }
    done
}

step 'Models'
OLLAMA_HOME_STORE=$HOME/.ollama/models
OLLAMA_SVC_STORE=/usr/share/ollama/.ollama/models

MODELS_VAR=${OLLAMA_MODELS:-${LLMASH_MODELS:-}}
[ -z "$MODELS_VAR" ] && MODELS_VAR=$(unit_models || true)
[ -n "$MODELS_VAR" ] && say "OLLAMA_MODELS points at $MODELS_VAR"

# what an earlier install settled on stands, and the rest of local.json with it; a fresh install in the other
# scope starts from that install's settings
if [ ! -f "$ROOT/local.json" ]; then
    for other in /usr/local/lib/llmash/local.json "${SUDO_USER:+$(getent passwd "$SUDO_USER" | cut -d: -f6)}/.local/lib/llmash/local.json" "$HOME/.local/lib/llmash/local.json"; do
        case "$other" in /.local/*|"$ROOT/local.json") continue ;; esac
        if [ -f "$other" ]; then
            $SUDO mkdir -p "$ROOT"
            $SUDO cp "$other" "$ROOT/local.json"
            say "settings carried over from $(dirname "$other")"
            break
        fi
    done
fi
SAVED=$(sed -n 's/^[[:space:]]*"models_root":[[:space:]]*"\([^"]*\)".*/\1/p' "$ROOT/local.json" 2>/dev/null | head -1)

# the machine's service runs as its own account, which has no business in root's home
OWN_STORE=$OLLAMA_HOME_STORE
[ "$SYSTEM" = 1 ] && OWN_STORE=$SVC_HOME/models

MODELS_ROOT=$OWN_STORE
if [ -n "$MODELS_VAR" ]; then
    MODELS_ROOT=$MODELS_VAR
elif [ -n "$SAVED" ]; then
    MODELS_ROOT=$SAVED
elif is_store "$OLLAMA_SVC_STORE"; then
    MODELS_ROOT=$OLLAMA_SVC_STORE
    say "found Ollama's service store"
fi

EXTRAS=
for cand in "$OLLAMA_HOME_STORE" "$OLLAMA_SVC_STORE"; do
    [ "$cand" = "$MODELS_ROOT" ] && continue
    [ "$SYSTEM" = 1 ] && [ "$cand" = "$OLLAMA_HOME_STORE" ] && continue
    is_store "$cand" && EXTRAS="$EXTRAS\"$cand\","
done
EXTRAS=${EXTRAS%,}

$SUDO mkdir -p "$ROOT"
if [ ! -f "$ROOT/local.json" ]; then
    $SUDO sh -c "cat > $ROOT/local.json" <<JSON
{
  "models_root": "$MODELS_ROOT"$([ -n "$EXTRAS" ] && printf ',\n  "extra_roots": [%s]' "$EXTRAS")
}
JSON
elif [ -n "$MODELS_VAR" ] && [ "$MODELS_VAR" != "$SAVED" ]; then
    $SUDO sed -i 's|^\([[:space:]]*"models_root":[[:space:]]*\)"[^"]*"|\1"'"$MODELS_ROOT"'"|' "$ROOT/local.json"
fi
if [ "$SYSTEM" = 1 ] && [ -z "$SAVED$MODELS_VAR" ] && is_store "$OLLAMA_HOME_STORE" && [ "$MODELS_ROOT" != "$OLLAMA_HOME_STORE" ]; then
    warn "$OLLAMA_HOME_STORE has models the service account cannot read; to serve them, move them:"
    say  "  sudo mv $OLLAMA_HOME_STORE $SVC_HOME/models && sudo chown -R $SVC_USER: $SVC_HOME/models"
fi

COUNT=$(find "$MODELS_ROOT/manifests" -type f 2>/dev/null | wc -l | tr -d ' ')
if [ "${COUNT:-0}" -gt 0 ]; then
    say "$COUNT model(s) already in $MODELS_ROOT; llmash serves them from there"
elif is_ggufs "$MODELS_ROOT"; then
    say "reading the GGUFs in $MODELS_ROOT where they are"
else
    say "models go in $MODELS_ROOT"
fi
[ -n "$EXTRAS" ] && say "also reading $(printf '%s' "$EXTRAS" | tr -d '\"')"

# --------------------------------------------------------------- llama.cpp
# llmash runs models through llama-server. An NVIDIA card from Turing on, with a
# driver for CUDA 13 (580 or later), gets the CUDA build llmash's release
# carries; otherwise upstream's Vulkan build covers an NVIDIA or AMD card, and
# everything else gets the CPU build.
has_gpu() {
    [ -e /proc/driver/nvidia/version ] && return 0
    [ -d /sys/module/amdgpu ] && return 0
    { command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; } && return 0
    return 1
}
has_vulkan() { ldconfig -p 2>/dev/null | grep -q 'libvulkan\.so\.1'; }
driver() { nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1; }
cuda13() {
    [ "$ARCH" = x64 ] || return 1
    command -v nvidia-smi >/dev/null 2>&1 || return 1
    d=$(driver)
    [ "${d%%.*}" -ge 580 ] 2>/dev/null || return 1
    # CUDA 13 has no code for cards before Turing
    nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
        | awk '$1 + 0 < 7.5 { old = 1 } END { exit old }'
}
OWN_ASSET=llmash-runtime-linux-cuda-13-x64.tar.gz
OWN_URL=$(sed -n 's/.*"browser_download_url": *"\([^"]*'"$OWN_ASSET"'\)".*/\1/p' "$TMP/release.json" 2>/dev/null | head -1)
# the Linux runtime's own stamp when the release carries one, since the two runtimes need not be the same build
STAMP_URL=$(sed -n 's/.*"browser_download_url": *"\([^"]*\/RUNTIME-linux\.txt\)".*/\1/p' "$TMP/release.json" 2>/dev/null | head -1)
[ -n "$STAMP_URL" ] || STAMP_URL=$(sed -n 's/.*"browser_download_url": *"\([^"]*\/RUNTIME\.txt\)".*/\1/p' "$TMP/release.json" 2>/dev/null | head -1)
if [ -n "$TOKEN" ]; then
    OWN_URL=$(asset_api "$TMP/release.json" "$OWN_ASSET")
    STAMP_URL=$(asset_api "$TMP/release.json" RUNTIME-linux.txt)
    [ -n "$STAMP_URL" ] || STAMP_URL=$(asset_api "$TMP/release.json" RUNTIME.txt)
fi

# The runtime is llama.cpp, whose licence has to travel with the binaries.
runtime_notice() {
    [ -d "$1" ] || return 0
    $SUDO tee "$1/LICENSE.llama.cpp.txt" >/dev/null <<'NOTICE'
The llama-server binary and the ggml libraries in this directory are llama.cpp,
used by llmash under the licence below. llmash itself is Apache-2.0; see the LICENSE
file in its install root.

Upstream: https://github.com/ggml-org/llama.cpp

MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
NOTICE
}

runtime_asset() {
    if [ "$ARCH" = arm64 ]; then cpu=ubuntu-arm64; vk=ubuntu-vulkan-arm64
    else                         cpu=ubuntu-x64;   vk=ubuntu-vulkan-x64; fi
    case $RUNTIME in
        cuda)   printf '%s' cuda ;;
        cpu)    printf '%s' "$cpu" ;;
        vulkan) printf '%s' "$vk" ;;
        rocm)   printf '%s' 'ubuntu-rocm-10.0-x64' ;;
        auto)
            if [ -n "$OWN_URL" ] && cuda13; then printf '%s' cuda
            elif has_gpu && has_vulkan; then printf '%s' "$vk"
            else printf '%s' "$cpu"; fi ;;
    esac
}

# The runtime is replaced only by a whole one, staged in runtime.new.
swap_runtime() {
    # every tool the runtime ships is run directly, so each needs the bit, not just the server
    for b in llama-server llama-quantize llama-ablate; do
        [ -f "$LIB/runtime.new/$b" ] && $SUDO chmod +x "$LIB/runtime.new/$b"
    done
    runtime_notice "$LIB/runtime.new"
    $SUDO rm -rf "$LIB/runtime"
    $SUDO mv "$LIB/runtime.new" "$LIB/runtime"
}

# llmash's CUDA runtime, unless the one here is already that build; fails when
# it cannot be fetched or does not run on this machine
own_runtime() {
    mine=$(sed -n 1p "$LIB/runtime/RUNTIME.txt" 2>/dev/null | tr -d '\r')
    theirs=
    [ -n "$STAMP_URL" ] && theirs=$(fetch_asset "$STAMP_URL" -fsSL 2>/dev/null | sed -n 1p | tr -d '\r')
    if [ -n "$mine" ] && [ "$mine" = "$theirs" ] && "$LIB/runtime/llama-server" --version >/dev/null 2>&1; then
        say "the llmash runtime here is current ($mine)"
        return 0
    fi
    say "llmash's CUDA runtime, for driver $(driver)"
    new=$LIB/runtime.new
    $SUDO rm -rf "$new"
    $SUDO mkdir -p "$new"
    # unpacked as it arrives, beside the runtime rather than in a /tmp that may be small
    if ! fetch_asset "$OWN_URL" -fL --progress-bar | $SUDO tar -xzf - -C "$new"; then
        $SUDO rm -rf "$new"
        warn 'its download failed'
        return 1
    fi
    if ! "$new/llama-server" --version >/dev/null 2>&1; then
        warn 'it does not run on this machine:'
        ldd "$new/llama-server" 2>&1 | grep -E 'not found|GLIBC' | sed 's/^/    /' || true
        $SUDO rm -rf "$new"
        return 1
    fi
    swap_runtime
    say "$(sed -n 1p "$LIB/runtime/RUNTIME.txt")"
}

step 'llama.cpp'
if [ "$RUNTIME" = none ]; then
    say 'skipped; point LLAMA_BIN at your own build'
elif [ "$DOWNLOAD" = 0 ]; then
    say "would fetch the $(runtime_asset) build"
else
    asset=$(runtime_asset)
    if [ "$asset" = cuda ]; then
        if [ -z "$OWN_URL" ]; then
            warn "this release carries no $OWN_ASSET"
        elif [ "$ARCH" != x64 ]; then
            warn "llmash's CUDA runtime is for x64 only"
        elif own_runtime; then
            asset=
        fi
        # an upstream build this time; a --runtime cuda choice still stands for the next run
        if [ -n "$asset" ]; then
            OWN_URL=
            chose=$RUNTIME
            RUNTIME=auto
            asset=$(runtime_asset)
            RUNTIME=$chose
            say 'taking an upstream build instead'
        fi
    fi
    case $asset in
        '') ;;
        *vulkan*) say 'a GPU is present, taking the Vulkan build' ;;
        *rocm*)   say 'taking the ROCm build' ;;
        *) has_gpu && say 'a GPU is present but libvulkan is not installed, taking the CPU build'                    || say 'no GPU found, taking the CPU build' ;;
    esac
    url=
    [ -n "$asset" ] && url=$(curl -fsSL "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"           | grep -o "https://[^\"]*bin-${asset}\.tar\.gz" | head -1)
    if [ -z "$asset" ]; then
        :
    elif [ -z "$url" ]; then
        warn "llama.cpp publishes no $asset build; llmash cannot run a model until"
        say  "you put llama-server in $LIB/runtime or set LLAMA_BIN"
    else
        curl -fsSL --progress-bar "$url" -o "$TMP/llama.tar.gz" || die 'llama.cpp download failed'
        mkdir -p "$TMP/lc"
        tar -xzf "$TMP/llama.tar.gz" -C "$TMP/lc"
        src=$(find "$TMP/lc" -name llama-server -type f | head -1)
        [ -n "$src" ] || die 'that llama.cpp build has no llama-server in it'
        $SUDO rm -rf "$LIB/runtime.new"
        $SUDO mkdir -p "$LIB/runtime.new"
        $SUDO cp -a "$(dirname "$src")/." "$LIB/runtime.new/"
        swap_runtime
        say "$(basename "$url")"

        lmiss=$(ldd "$LIB/runtime/llama-server" 2>/dev/null | awk '/not found/{print $1}')
        if [ -n "$lmiss" ]; then
            warn 'llama-server needs shared libraries this machine does not have:'
            for m in $lmiss; do say "    $m"; done
            case $lmiss in
                *libgomp*) say 'try one of:  apt install libgomp1  |  dnf install libgomp  |  pacman -S gcc-libs' ;;
                *libvulkan*) say 'try one of:  apt install libvulkan1  |  dnf install vulkan-loader  |  pacman -S vulkan-icd-loader' ;;
            esac
            say 'llmash will install, but cannot run a model until those are there'
        elif "$LIB/runtime/llama-server" --version >/dev/null 2>&1; then
            say 'it runs'
        fi
    fi
fi

if [ "$DOWNLOAD" = 1 ]; then
    printf 'service=%s\nollama=%s\nruntime=%s\n' "$SERVICE" "$SHADOW_OLLAMA" "$RUNTIME" \
        | $SUDO tee "$OPTS" >/dev/null
fi

# ------------------------------------------------------------ permissions
as_service() { $SUDO su -s /bin/sh "$SVC_USER" -c "$1" 2>/dev/null; }

ensure_account() {
    id -u "$SVC_USER" >/dev/null 2>&1 && return 0
    nologin=$(command -v nologin 2>/dev/null || echo /bin/false)
    if command -v useradd >/dev/null 2>&1; then
        $SUDO useradd --system --user-group --home-dir "$SVC_HOME" --shell "$nologin" "$SVC_USER"
    else
        $SUDO addgroup -S "$SVC_USER" 2>/dev/null || true
        $SUDO adduser -S -D -H -h "$SVC_HOME" -s "$nologin" -G "$SVC_USER" "$SVC_USER"
    fi
    say "created the $SVC_USER account the service runs as"
}

# The program stays root's, so the service cannot change what other users run; the sticky, group-writable folder
# lets the service add its own files there and nothing else. What it writes is private to it.
lock_system_root() {
    $SUDO mkdir -p "$SVC_HOME"
    $SUDO chown "$SVC_USER:$SVC_USER" "$SVC_HOME"
    $SUDO chmod 750 "$SVC_HOME"
    $SUDO chown root:"$SVC_USER" "$LIB"
    $SUDO chmod 1775 "$LIB"
    for f in "$LIB"/* "$LIB"/.[!.]*; do
        [ -e "$f" ] || continue
        case ${f##*/} in
            llmash|runtime|runtime.new|install.opts)
                $SUDO chown -R root:root "$f"; $SUDO chmod -R go-w "$f" ;;
            local.json)
                $SUDO chown "$SVC_USER:$SVC_USER" "$f"; $SUDO chmod 644 "$f" ;;
            *)
                $SUDO chown -R "$SVC_USER:$SVC_USER" "$f"; $SUDO chmod -R o-rwx "$f" ;;
        esac
    done
}

# the service account reads the store and pulls into it
grant_store() {
    d=$1
    case $d in
        "$SVC_HOME"|"$SVC_HOME"/*)
            $SUDO mkdir -p "$d"
            $SUDO chown -R "$SVC_USER:$SVC_USER" "$d"
            return ;;
    esac
    [ -d "$d" ] || $SUDO mkdir -p "$d"
    if [ "$d" = "$OLLAMA_SVC_STORE" ] && getent group ollama >/dev/null 2>&1; then
        $SUDO usermod -aG ollama "$SVC_USER" 2>/dev/null || $SUDO addgroup "$SVC_USER" ollama 2>/dev/null || true
    fi
    as_service "test -r '$d' && test -w '$d' && test -x '$d'" && return 0
    if command -v setfacl >/dev/null 2>&1; then
        p=$(dirname "$d")
        while [ "$p" != / ]; do
            $SUDO setfacl -m "u:$SVC_USER:x" "$p"
            p=$(dirname "$p")
        done
        $SUDO setfacl -R -m "u:$SVC_USER:rwX" -m "d:u:$SVC_USER:rwX" "$d"
        say "gave the $SVC_USER account access to $d"
    else
        warn "the $SVC_USER account cannot use $d; run  setfacl -R -m u:$SVC_USER:rwX $d"
        say  "or move the models to $SVC_HOME/models"
    fi
}

if [ "$DOWNLOAD" = 1 ]; then
    step 'Permissions'
    if [ "$SYSTEM" = 1 ]; then
        ensure_account
        lock_system_root
        grant_store "$MODELS_ROOT"
        say "the program is root's; the service runs as $SVC_USER and its files are private to it"
    else
        chmod 700 "$LIB"
        say "$LIB is readable by you alone"
    fi
fi

# systemctl is often installed where systemd is not running: a container, or WSL without it
systemd_up() {
    command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ] || return 1
    [ "$SYSTEM" = 1 ] || systemctl --user show-environment >/dev/null 2>&1
}

if [ "$SERVICE" = 1 ] && [ "$DOWNLOAD" = 1 ] && systemd_up; then
    step 'Starting at boot'
    if [ "$SYSTEM" = 1 ]; then
        $SUDO sh -c "cat > $UNIT" <<UNIT
[Unit]
Description=llmash
After=network-online.target

[Service]
ExecStart=$BIN/llmash serve
WorkingDirectory=$ROOT
Environment="OLLAMA_MODELS=$MODELS_ROOT"
User=$SVC_USER
Group=$SVC_USER
UMask=0027
NoNewPrivileges=true
PrivateTmp=true
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
UNIT
        $SUDO systemctl daemon-reload
        $SUDO systemctl enable llmash
        # restarted, so an update runs the new program and not the old one
        $SUDO systemctl restart llmash
        say 'running as a system service'
        say 'logs:  journalctl -u llmash -f'
    else
        mkdir -p "$(dirname "$USER_UNIT")"
        cat > "$USER_UNIT" <<UNIT
[Unit]
Description=llmash

[Service]
ExecStart=$BIN/llmash serve
WorkingDirectory=$ROOT
Environment="OLLAMA_MODELS=$MODELS_ROOT"
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
UNIT
        systemctl --user daemon-reload
        systemctl --user enable llmash
        systemctl --user restart llmash
        say 'running as a user service'
        say 'logs:  journalctl --user -u llmash -f'
    fi
    if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet ollama 2>/dev/null; then
        warn 'ollama.service is running and holds port 11434; stop it or llmash cannot listen'
        say  '  sudo systemctl disable --now ollama'
    fi
else
    step 'Starting llmash'
    if [ "$SERVICE" = 1 ] && command -v systemctl >/dev/null 2>&1; then
        say 'systemd is not running here, so no service was installed'
    else
        say 'no service installed'
    fi
    say 'start it yourself with:  llmash serve'
fi

step 'Done'
say "$BIN/llmash"
case ":$PATH:" in
    *":$BIN:"*) ;;
    *) say "$BIN is not on your PATH; add it to your shell profile" ;;
esac
say 'try:  llmash list'
