#!/usr/bin/env bash

unset DISPLAY

export XDG_RUNTIME_DIR=/tmp/xdg-runtime
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"

export VK_ICD_FILENAMES=/etc/vulkan/icd.d/my_nvidia_icd.json
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}

echo "[OK] CloudRendering environment configured"
echo "VK_ICD_FILENAMES=$VK_ICD_FILENAMES"
echo "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR"
