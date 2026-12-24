#!/usr/bin/env bash
# clone the public code that PoseLoop-Zero builds on, at the versions we used. Read the licence of every project before use.
set -euo pipefail; ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); mkdir -p "$ROOT/third_party"; cd "$ROOT/third_party"
get() { [ -d "$2" ] || git clone "https://github.com/$1.git" "$2"; git -C "$2" checkout -q "$3"; }
get WangYuLin-SEU/WAPR WAPR 2150b17
get gaoxiang12/Metric6D Metric6D 361f71b
get thodan/bop_toolkit bop_toolkit de5451f
cd Metric6D/weights; [ -s Metric6D.pt ] || curl -L -o Metric6D.pt https://github.com/gaoxiang12/Metric6D/releases/download/v1.0.0/Metric6D.pt; sha256sum -c Metric6D.pt.sha256
echo "WAPR weights, SAM 3 and DINOv3 need an accepted licence on Hugging Face: SEU-WYL/WAPR, facebook/sam3, facebook/dinov3-vitl16-pretrain-lvd1689m; then run: hf auth login"
