#!/usr/bin/env bash
# Notes of a cafe-llama.cpp release: links to the assets that are in the release, then the ones that are not.
# usage: release-notes.sh <owner/repo> <tag> < asset-names

set -euo pipefail

repo=$1
tag=$2
url="https://github.com/$repo/releases/download/$tag"

mapfile -t present

has() {
    local name
    for name in "${present[@]}"; do
        if [[ "$name" == "$1" ]]; then
            return 0
        fi
    done
    return 1
}

# section|label|asset|CUDA runtime asset
targets="
macOS|macOS Apple Silicon (arm64, Metal)|llama-$tag-bin-macos-arm64.tar.gz|
macOS|macOS Apple Silicon (arm64, Metal + KleidiAI)|llama-$tag-bin-macos-arm64-kleidiai.tar.gz|
Linux (CPU)|Ubuntu x64 (CPU)|llama-$tag-bin-ubuntu-x64.tar.gz|
Linux (CPU)|Ubuntu arm64 (CPU)|llama-$tag-bin-ubuntu-arm64.tar.gz|
Linux (CUDA)|Linux x64 (CUDA 12.4)|llama-$tag-bin-linux-cuda-12.4-x64.tar.gz|
Linux (CUDA)|Linux x64 (CUDA 12.8)|llama-$tag-bin-linux-cuda-12.8-x64.tar.gz|
Linux (CUDA)|Linux x64 (CUDA 13.3)|llama-$tag-bin-linux-cuda-13.3-x64.tar.gz|
Linux (CUDA)|Linux arm64 (CUDA 13.3)|llama-$tag-bin-linux-cuda-13.3-arm64.tar.gz|
Linux (Vulkan)|Ubuntu x64 (Vulkan)|llama-$tag-bin-ubuntu-vulkan-x64.tar.gz|
Linux (Vulkan)|Ubuntu arm64 (Vulkan)|llama-$tag-bin-ubuntu-vulkan-arm64.tar.gz|
Windows (CPU)|Windows x64 (CPU)|llama-$tag-bin-win-cpu-x64.zip|
Windows (CPU)|Windows arm64 (CPU)|llama-$tag-bin-win-cpu-arm64.zip|
Windows (CUDA)|Windows x64 (CUDA 12.4)|llama-$tag-bin-win-cuda-12.4-x64.zip|cudart-llama-bin-win-cuda-12.4-x64.zip
Windows (CUDA)|Windows x64 (CUDA 13.5)|llama-$tag-bin-win-cuda-13.5-x64.zip|cudart-llama-bin-win-cuda-13.5-x64.zip
Windows (CUDA)|Windows arm64 (CUDA 13.5)|llama-$tag-bin-win-cuda-13.5-arm64.zip|cudart-llama-bin-win-cuda-13.5-arm64.zip
Linux (ROCm)|Ubuntu x64 (ROCm 10.0)|llama-$tag-bin-ubuntu-rocm-10.0-x64.tar.gz|
Windows (ROCm)|Windows x64 (ROCm 10.0, extract over the Windows x64 CPU zip)|llama-$tag-bin-win-rocm-10.0-x64.zip|
Windows (Vulkan)|Windows x64 (Vulkan)|llama-$tag-bin-win-vulkan-x64.zip|
"

echo "Pre-built binaries (cafe-llama.cpp). CUDA 12.4 builds cover Maxwell to Hopper (sm50-sm90); CUDA 13 builds cover Turing to Blackwell (sm75-sm121), incl. Jetson Orin/Thor on arm64."

missing=()
last_section=
while IFS='|' read -r section label asset runtime; do
    if [[ -z "$section" ]]; then
        continue
    fi
    if [[ -n "$runtime" ]] && ! has "$runtime"; then
        missing+=("$runtime")
        runtime=
    fi
    if ! has "$asset"; then
        missing+=("$asset")
        continue
    fi
    if [[ "$section" != "$last_section" ]]; then
        printf '\n**%s:**\n' "$section"
        last_section=$section
    fi
    line="- [$label]($url/$asset)"
    if [[ -n "$runtime" ]]; then
        line+=" - [CUDA runtime DLLs]($url/$runtime)"
    fi
    echo "$line"
done <<< "$targets"

if (( ${#missing[@]} > 0 )); then
    printf '\n**Not in this release (still building, or the build failed):**\n'
    printf -- '- %s\n' "${missing[@]}"
fi
