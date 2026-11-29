#!/bin/sh
# Install the part of ROCm that numba-hip needs to compile, without a GPU:
# HIP runtime and headers, HIPRTC, COMGR and AMD's LLVM. Ubuntu 24.04, as root.
#
#     ci/install-rocm.sh 10.0
#
# Since ROCm 10, AMD distributes it from stable.repo.amd.com (packages
# amdrocm-*<major.minor>, installed in /opt/rocm/core-<major.minor>). As AMD's
# own Docker images do, the directories are then linked into /opt/rocm, where
# numba-hip and the HIP Python bindings look for them.
set -eu

VERSION="${1:?usage: install-rocm.sh <ROCm major.minor, e.g. 10.0>}"
REPOSITORY="https://stable.repo.amd.com/rocm/core/packages/ubuntu2404"
KEY="https://stable.repo.amd.com/rocm/gpg/packages.gpg"

# Seconds that one attempt to download may take.
LIMIT=180

# Run a download: 3 attempts, each stopped after LIMIT seconds (the timeouts of
# apt only stop a connection that receives nothing, not one that is too slow).
download() {
    for attempt in 1 2 3; do
        if timeout -k 10 "$LIMIT" "$@"; then
            return 0
        fi
        echo "attempt $attempt failed, or longer than $LIMIT s: $*" >&2
    done
    return 1
}

# Install packages: only their download is limited, never their installation,
# which would leave them half configured (apt resumes a partial download).
install_packages() {
    download apt-get install -y -qq --no-install-recommends --download-only "$@"
    apt-get install -y -qq --no-install-recommends --no-download "$@"
}

download apt-get update -qq
install_packages ca-certificates curl gpg
mkdir -p /etc/apt/keyrings
download curl -fsSL -o /tmp/amdrocm.key "$KEY"
gpg --dearmor -o /etc/apt/keyrings/amdrocm.gpg < /tmp/amdrocm.key
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/amdrocm.gpg] $REPOSITORY stable main" \
    > /etc/apt/sources.list.d/rocm.list
download apt-get update -qq
install_packages "amdrocm-runtime-dev$VERSION"

CORE="/opt/rocm/core-$VERSION"
for directory in bin lib include libexec share; do
    if [ -d "$CORE/$directory" ] && [ ! -e "/opt/rocm/$directory" ]; then
        ln -s "$CORE/$directory" "/opt/rocm/$directory"
    fi
done
# AMD's LLVM is in <core>/lib/llvm; the ROCm bindings look for libclang (which
# numba-hip uses to read the HIP headers) in /opt/rocm/llvm/lib.
if [ ! -e /opt/rocm/llvm ]; then
    ln -s "$CORE/lib/llvm" /opt/rocm/llvm
fi
ls /opt/rocm/lib/libamdhip64.so /opt/rocm/lib/libhiprtc.so /opt/rocm/lib/libamd_comgr.so \
    /opt/rocm/include/hip/hip_runtime.h /opt/rocm/llvm/lib/libclang.so
