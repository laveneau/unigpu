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

apt-get update -qq
apt-get install -y -qq --no-install-recommends ca-certificates curl gpg
mkdir -p /etc/apt/keyrings
curl -fsSL --retry 3 "$KEY" | gpg --dearmor -o /etc/apt/keyrings/amdrocm.gpg
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/amdrocm.gpg] $REPOSITORY stable main" \
    > /etc/apt/sources.list.d/rocm.list
apt-get update -qq
apt-get install -y -qq --no-install-recommends "amdrocm-runtime-dev$VERSION"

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
