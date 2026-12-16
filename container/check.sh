#!/usr/bin/env bash
# What the image can be checked for on a machine with no GPU: the interpreter
# Isaac Sim is built for, with 'venv', and the libraries Kit loads.
set -euo pipefail
image="$1"
docker run --rm --entrypoint bash "$image" -c '
  set -euo pipefail
  python3 -c "import sys; assert sys.version_info[:2] == (3, 12), sys.version"
  python3 -m venv /tmp/v && /tmp/v/bin/python -c "import ensurepip"
  for lib in libvulkan.so.1 libEGL.so.1 libGL.so.1 libGLU.so.1 libX11.so.6 libgomp.so.1 libxkbcommon.so.0; do
    ldconfig -p | grep -q "$lib" || { echo "missing $lib"; exit 1; }
  done
  test -f /usr/share/vulkan/icd.d/nvidia_icd.json
  echo "the image has what Isaac Sim needs of a machine"
'
