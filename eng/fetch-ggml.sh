#!/usr/bin/env bash
# Clone (or update) the upstream ggml-org/ggml repository into ExternalProjects/ggml.
#
# TensorSharp builds ggml from source: the GGML native ops library
# (TensorSharp.GGML.Native/CMakeLists.txt) consumes the sources at
# ExternalProjects/ggml. The directory is not committed; it is fetched here at
# build time. By default every build takes ggml's newest stable release (the
# highest vX.Y.Z tag at the URL), so a new upstream release can change a build's
# results: TensorSharp adapts its own code to it and never patches ggml. The
# native build records the release and commit it compiled
# (TensorSharp.GGML.Native/CMakeLists.txt) and refuses a checkout older than the
# minimum release TensorSharp's native code is written for.
#
# Environment overrides:
#   TENSORSHARP_GGML_GIT_URL   git URL                (default: ggml-org/ggml)
#   TENSORSHARP_GGML_GIT_REF   branch/tag/commit to pin, e.g. v1.3.0 to reproduce
#                              a build (default: latest-release, the highest
#                              stable vX.Y.Z tag at the URL)
#   TENSORSHARP_GGML_NO_UPDATE if set to 1/ON/true and a checkout or complete
#                              source copy exists, use what is on disk.
#
# Fetching and building leave upstream sources unchanged. Model-specific
# behavior and precision kernels live in TensorSharp.GGML.Native.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EXTERNAL_PROJECTS_DIR="${REPO_ROOT}/ExternalProjects"
GGML_DIR="${REPO_ROOT}/ExternalProjects/ggml"
LOCK_FILE="${EXTERNAL_PROJECTS_DIR}/.ggml-fetch.lock"

GIT_URL="${TENSORSHARP_GGML_GIT_URL:-https://github.com/ggml-org/ggml.git}"
GIT_REF="${TENSORSHARP_GGML_GIT_REF:-latest-release}"
NO_UPDATE_RAW="${TENSORSHARP_GGML_NO_UPDATE:-}"

mkdir -p "${EXTERNAL_PROJECTS_DIR}"

# Solution builds can invoke this from multiple projects at once.
if command -v flock >/dev/null 2>&1; then
    exec 9>"${LOCK_FILE}"
    flock 9
else
    LOCK_DIR="${LOCK_FILE}.d"
    until mkdir "${LOCK_DIR}" 2>/dev/null; do
        sleep 1
    done
    trap 'rmdir "${LOCK_DIR}" 2>/dev/null || true' EXIT
fi

is_truthy() {
    case "${1:-}" in
        1|ON|on|On|TRUE|true|True|YES|yes|Yes) return 0 ;;
        *) return 1 ;;
    esac
}

# A pinned source archive or rsync copy need not contain Git metadata. Honor
# the explicit offline/no-update choice before partial-clone cleanup can remove
# those sources (and invalidate another build using them).
if is_truthy "${NO_UPDATE_RAW}" &&
   [[ -f "${GGML_DIR}/CMakeLists.txt" &&
      -f "${GGML_DIR}/src/CMakeLists.txt" &&
      -f "${GGML_DIR}/include/ggml.h" ]]; then
    echo "ggml: TENSORSHARP_GGML_NO_UPDATE set; using existing sources at ${GGML_DIR}"
    exit 0
fi

if [[ -d "${GGML_DIR}/.git" ]] && is_truthy "${NO_UPDATE_RAW}"; then
    echo "ggml: TENSORSHARP_GGML_NO_UPDATE set; using existing checkout at ${GGML_DIR} ($(git -C "${GGML_DIR}" rev-parse HEAD 2>/dev/null || echo 'unknown commit'))"
    exit 0
fi

# The newest stable release tag (vMAJOR.MINOR.PATCH, no pre-release suffix) at the
# URL, compared numerically (v1.10.0 after v1.9.0); empty when the remote cannot
# be listed (offline) or has none.
latest_release() {
    git ls-remote --tags --refs "${GIT_URL}" 'refs/tags/v*' 2>/dev/null \
        | awk '{ sub("^refs/tags/", "", $2); print $2 }' \
        | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' \
        | sed 's/^v//' | sort -t . -k 1,1n -k 2,2n -k 3,3n | tail -n 1 | sed 's/^/v/' || true
}

if [[ "${GIT_REF}" == latest-release ]]; then
    RELEASE="$(latest_release)"
    if [[ -n "${RELEASE}" && "${RELEASE}" != v ]]; then
        echo "ggml: latest release at ${GIT_URL} is ${RELEASE}"
        GIT_REF="${RELEASE}"
    elif [[ -d "${GGML_DIR}/.git" ]]; then
        echo "ggml: WARNING - could not list the releases at ${GIT_URL} (offline?); using existing checkout ($(git -C "${GGML_DIR}" rev-parse HEAD 2>/dev/null || echo 'unknown commit'))" >&2
        exit 0
    else
        echo "ggml: could not list the releases at ${GIT_URL} (offline?); set TENSORSHARP_GGML_GIT_REF to a tag, branch or commit" >&2
        exit 1
    fi
fi

if [[ -d "${GGML_DIR}/.git" ]]; then
    echo "ggml: updating existing checkout to ${GIT_REF} (${GIT_URL})"
    git -C "${GGML_DIR}" remote set-url origin "${GIT_URL}" 2>/dev/null || true
    if git -C "${GGML_DIR}" fetch --depth 1 origin "${GIT_REF}" 2>/dev/null; then
        git -C "${GGML_DIR}" reset --hard FETCH_HEAD
        echo "ggml: now at ${GIT_REF} ($(git -C "${GGML_DIR}" rev-parse HEAD))"
    else
        echo "ggml: WARNING - could not fetch ${GIT_REF} (offline?); using existing checkout ($(git -C "${GGML_DIR}" rev-parse HEAD 2>/dev/null || echo 'unknown commit'))" >&2
    fi
    exit 0
fi

# No checkout yet: a partial/empty directory left by a failed clone would make
# 'git clone' fail, so clear it first.
if [[ -e "${GGML_DIR}" ]]; then
    rm -rf "${GGML_DIR}"
fi

echo "ggml: cloning ${GIT_URL} (${GIT_REF}) into ${GGML_DIR}"
if git clone --depth 1 --branch "${GIT_REF}" "${GIT_URL}" "${GGML_DIR}" 2>/dev/null; then
    :
else
    # --branch only accepts a branch or tag; fall back to fetching an explicit
    # commit ref shallowly.
    rm -rf "${GGML_DIR}"
    git init -q "${GGML_DIR}"
    git -C "${GGML_DIR}" remote add origin "${GIT_URL}"
    git -C "${GGML_DIR}" fetch --depth 1 origin "${GIT_REF}"
    git -C "${GGML_DIR}" checkout -q FETCH_HEAD
fi
echo "ggml: cloned ${GIT_REF} ($(git -C "${GGML_DIR}" rev-parse HEAD))"
