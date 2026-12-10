#!/usr/bin/env bash
# Install a private SDK and Apple MAUI workloads for TensorAgent solution builds.
set -euo pipefail

if [[ "$(uname -s)" != Darwin ]]; then
    echo "This setup script is for macOS." >&2
    exit 1
fi

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
sdk_version="$(/usr/bin/plutil -extract sdk.version raw -o - "$repo/global.json")"
# Match the Apple workload set in .github/workflows/release-binaries.yml.
workload_set=11.0.101.1
root="$HOME/.dotnet/tensoragent"

if [[ ! -x "$root/dotnet" || ! -f "$root/sdk/$sdk_version/MSBuild.dll" ]]; then
    installer="$(mktemp "${TMPDIR:-/tmp}/tensoragent-dotnet-install.XXXXXX")"
    trap 'rm -f "$installer"' EXIT
    curl -fsSL https://dot.net/v1/dotnet-install.sh -o "$installer"
    bash "$installer" --version "$sdk_version" --install-dir "$root"
fi

cd "$repo"
export DOTNET_ROOT="$root"
if [[ "$("$root/dotnet" --version)" != "$sdk_version" ]]; then
    echo "Expected .NET SDK $sdk_version in $root." >&2
    exit 1
fi

installed="$("$root/dotnet" workload list)"
if ! grep -Eq '^maui-ios[[:space:]]' <<<"$installed" ||
   ! grep -Eq '^maui-maccatalyst[[:space:]]' <<<"$installed" ||
   [[ "$("$root/dotnet" workload --version)" != "$workload_set" ]]; then
    "$root/dotnet" workload install maui-maccatalyst maui-ios --version "$workload_set"
fi
printf 'TensorAgent SDK ready: %s/dotnet\n' "$root"
