#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

check_only=false
model_source=
installer=
while (($#)); do
    case "$1" in
        --check) check_only=true; shift ;;
        --model) model_source="${2:?Pass a dynamic YOLOv8 ONNX file}"; shift 2 ;;
        --sdk-installer) installer="${2:?Pass a matching ZED SDK .run file}"; shift 2 ;;
        -h|--help)
            echo 'Usage: bash setup_jetson.sh [--check] [--model FILE.onnx] [--sdk-installer FILE.run]'
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

fail() { echo "$*" >&2; exit 1; }
model=$(tr -d '\0' 2>/dev/null </proc/device-tree/model || true)
[[ $(uname -m) == aarch64 && "$model" == *Xavier* ]] ||
    fail "Expected an NVIDIA Jetson AGX Xavier or Xavier NX (aarch64), got: ${model:-unknown}."
source /etc/os-release
release=$(head -n 1 /etc/nv_tegra_release 2>/dev/null || true)
l4t=$(sed -nE 's/^# R([0-9]+).*REVISION: ([0-9]+\.[0-9]+).*/\1.\2/p' <<< "$release")
echo "Board: $model | Ubuntu ${VERSION_ID:-unknown} | L4T ${l4t:-unknown}"
[[ ${ID:-} == ubuntu && ${VERSION_ID:-} == 20.04 && "$l4t" == 35.* ]] ||
    fail 'Xavier requires Ubuntu 20.04 with NVIDIA JetPack 5 / L4T R35. See the README for target images.'

state="$PWD/runs/jetson"
sdk_root=/usr/local/zed
sdk_version=
case "$l4t" in
    35.4.*) sdk_version=5.2.3 ;;
    35.3.*) sdk_version=5.0.7 ;;
    35.2.*|35.1.*) sdk_version=4.2.5 ;;
esac
if [[ -z "$sdk_version" && -z "$installer" && ! -f "$sdk_root/get_python_api.py" ]]; then
    fail "No matching installer pinned for L4T $l4t. Use the documented JetPack 5.1.2 / L4T 35.4.1 image or supply a matching installer with --sdk-installer."
fi
echo "ZED SDK installer: ${sdk_version:-use a locally installed SDK or a matching vendor installer}"
if $check_only; then
    if [[ -f "$sdk_root/get_python_api.py" ]]; then echo 'ZED SDK Python installer found.'; fi
    command -v lsusb >/dev/null && lsusb | awk '/2b03:/{print}' || true
    exit 0
fi
(( EUID != 0 )) || fail 'Run as your normal user. The script invokes sudo for system packages and the SDK.'
[[ -z "$model_source" || -s "$model_source" ]] || fail "Missing ONNX file: $model_source"
[[ -z "$installer" || -s "$installer" ]] || fail "Missing SDK installer: $installer"
python3 -c 'import sys; assert sys.version_info[:2] == (3, 8), "Use Ubuntu 20.04 system Python 3.8"'

mkdir -p "$state"
exec 9>"$state/setup.lock"
flock 9
sudo apt-get update
sudo apt-get install -y --no-install-recommends ca-certificates curl lsb-release zstd usbutils \
    python3-venv python3-pip libgl1 libglib2.0-0 libgomp1 libxcb-xinerama0 libxkbcommon-x11-0

if [[ ! -f "$sdk_root/get_python_api.py" || -n "$installer" ]]; then
    if [[ -z "$installer" ]]; then
        minor="${l4t%.*}"
        installer="$state/ZED_SDK-${sdk_version}-l4t${minor}.run"
        if [[ ! -s "$installer" ]]; then
            curl --fail --location --retry 3 \
                "https://download.stereolabs.com/zedsdk/${sdk_version}/l4t${minor}/jetsons" \
                --output "$installer.part"
            mv -f -- "$installer.part" "$installer"
        fi
    fi
    sudo bash "$installer" -- silent skip_python skip_drivers
    [[ -f "$sdk_root/get_python_api.py" ]] || fail "The SDK installer did not populate $sdk_root."
fi

venv="$state/venv"
[[ -x "$venv/bin/python" ]] || python3 -m venv "$venv"
python="$venv/bin/python"
"$python" -m pip install --upgrade 'pip==25.0.1'
"$python" -m pip install --only-binary=:all: 'numpy==1.24.4' 'opencv-python==4.10.0.84' \
    'onnxruntime==1.19.2' 'Cython==3.0.12' 'requests<3'
if ! "$python" -c 'import pyzed.sl as sl; print("ZED SDK", sl.Camera.get_sdk_version())'; then
    (
        cd "$state"
        source "$venv/bin/activate"
        export PIP_CONSTRAINT="$state/zed-pip-constraints.txt"
        printf 'numpy==1.24.4\nCython==3.0.12\n' >"$PIP_CONSTRAINT"
        python "$sdk_root/get_python_api.py"
    )
fi
"$python" -c 'import pyzed.sl as sl; print("ZED SDK", sl.Camera.get_sdk_version())'

weights="$state/zawar_fsoco_yolov8m.onnx"
if [[ -n "$model_source" ]]; then
    if [[ ! "$model_source" -ef "$weights" ]]; then
        cp -- "$model_source" "$weights.part"
        "$python" scripts/zed2i_field_test.py --check-model --model "$weights.part"
        mv -f -- "$weights.part" "$weights"
    fi
elif [[ ! -s "$weights" ]]; then
    export_env="$state/export-venv"
    [[ -x "$export_env/bin/python" ]] || python3 -m venv "$export_env"
    exporter="$export_env/bin/python"
    "$exporter" -m pip install --upgrade 'pip==25.0.1'
    "$exporter" -m pip install --only-binary=:all: \
        'numpy==1.24.4' 'opencv-python==4.10.0.84' 'torch==2.4.1' 'torchvision==0.19.1' \
        'onnx==1.17.0' 'ultralytics==8.3.221'
    "$exporter" - <<'PY'
from scripts.fetch_assets import ASSETS, ROOT, fetch
from pathlib import Path
import os

path = ROOT / "runs/jetson/checkpoint.pt"
fetch(path, ASSETS["weights"])
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".cache/ultralytics")
os.environ["YOLO_AUTOINSTALL"] = "false"
from ultralytics import YOLO

result = YOLO(str(path)).export(
    format="onnx", imgsz=640, opset=17, dynamic=True, simplify=False, half=False, device="cpu",
)
Path(result).replace(path.with_name("zawar_fsoco_yolov8m.onnx"))
PY
fi
"$python" -m pip check
"$python" scripts/zed2i_field_test.py --check-model
echo 'Setup complete. Connect the ZED 2i by USB 3 and run bash run_jetson.sh --seconds 30.'
