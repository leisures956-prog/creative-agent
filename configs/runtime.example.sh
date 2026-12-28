ASSET_ROOT="/path/to/project"
WAN_PYTHON="/path/to/creative-gen-v1/bin/python"
export WAN_PYTHON
# Source from repository root with Bash. GPU choice stays with the caller.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export QWEN3VL_MODEL_PATH="$ASSET_ROOT/models/Qwen3-VL-8B-Instruct"
export WAN_REPO_DIR="$ASSET_ROOT/upstream/generation/Wan2.1"
export WAN_MODEL_DIR="$ASSET_ROOT/models/generation/Wan2.1-I2V-14B-480P"
export WAN_T2I_MODEL_DIR="$ASSET_ROOT/models/generation/Wan2.1-T2V-14B"
export WAN_T2I_PYTHON="$WAN_PYTHON"
export WAN_OUTPUT_DIR="$PWD/results/local/videos"
export WAN_T2I_OUTPUT_DIR="$PWD/results/local/images"
export WAN_LOG_PATH="$PWD/results/local/i2v.log"
export WAN_T2I_LOG_PATH="$PWD/results/local/t2i.log"
