#!/bin/bash

# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# DTO (Dual Thinking Optimization) Training Script

set -e  # Exit on any error

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "=== DTO Training Setup ==="
echo "Script directory: ${SCRIPT_DIR}"
echo "VERL root: ${VERL_ROOT}"

# Default configuration
CONFIG_FILE="${SCRIPT_DIR}/config/dto_trainer.yaml"
RAY_ADDRESS=""
LOG_LEVEL="INFO"
NUM_CPUS=""
NUM_GPUS=""

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --ray-address)
            RAY_ADDRESS="$2"
            shift 2
            ;;
        --log-level)
            LOG_LEVEL="$2"
            shift 2
            ;;
        --num-cpus)
            NUM_CPUS="$2"
            shift 2
            ;;
        --num-gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --config CONFIG_FILE        Path to configuration file (default: config/dto_trainer.yaml)"
            echo "  --ray-address RAY_ADDRESS    Ray cluster address (optional)"
            echo "  --log-level LOG_LEVEL        Logging level (default: INFO)"
            echo "  --num-cpus NUM_CPUS          Number of CPUs for local Ray (optional)"
            echo "  --num-gpus NUM_GPUS          Number of GPUs for local Ray (optional)"
            echo "  --help                       Show this help message"
            echo ""
            echo "Examples:"
            echo "  # Run locally with default config"
            echo "  $0"
            echo ""
            echo "  # Run with custom config"
            echo "  $0 --config my_config.yaml"
            echo ""
            echo "  # Connect to existing Ray cluster"
            echo "  $0 --ray-address ray://head_node:10001"
            echo ""
            echo "  # Run locally with specific resources"
            echo "  $0 --num-gpus 4 --num-cpus 16"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

echo "Configuration file: ${CONFIG_FILE}"

# Check if config file exists
if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "Error: Configuration file not found: ${CONFIG_FILE}"
    exit 1
fi

# Set up Python environment
echo "=== Environment Setup ==="
export PYTHONPATH="${VERL_ROOT}:${SCRIPT_DIR}:${PYTHONPATH}"
echo "PYTHONPATH: ${PYTHONPATH}"

# Check if we're in a virtual environment
if [[ -n "${VIRTUAL_ENV}" ]]; then
    echo "Using virtual environment: ${VIRTUAL_ENV}"
elif [[ -n "${CONDA_DEFAULT_ENV}" ]]; then
    echo "Using conda environment: ${CONDA_DEFAULT_ENV}"
else
    echo "Warning: No virtual environment detected"
fi

# Check for required packages
echo "=== Dependency Check ==="
python -c "import ray; print(f'Ray version: {ray.__version__}')" || {
    echo "Error: Ray not installed. Please install with: pip install ray"
    exit 1
}

python -c "import torch; print(f'PyTorch version: {torch.__version__}')" || {
    echo "Error: PyTorch not installed. Please install PyTorch"
    exit 1
}

python -c "import verl; print('VERL imported successfully')" || {
    echo "Error: VERL not installed. Please install VERL"
    exit 1
}

# Build command
CMD="python ${SCRIPT_DIR}/main_dto.py --config ${CONFIG_FILE} --log-level ${LOG_LEVEL}"

if [[ -n "${RAY_ADDRESS}" ]]; then
    CMD="${CMD} --ray-address ${RAY_ADDRESS}"
fi

if [[ -n "${NUM_CPUS}" ]]; then
    CMD="${CMD} --num-cpus ${NUM_CPUS}"
fi

if [[ -n "${NUM_GPUS}" ]]; then
    CMD="${CMD} --num-gpus ${NUM_GPUS}"
fi

echo "=== Starting DTO Training ==="
echo "Command: ${CMD}"
echo ""

# Create checkpoint directory if it doesn't exist
CHECKPOINT_DIR="./checkpoints/dto"
mkdir -p "${CHECKPOINT_DIR}"
echo "Checkpoint directory: ${CHECKPOINT_DIR}"

# Create logs directory
LOG_DIR="./logs"
mkdir -p "${LOG_DIR}"
echo "Log directory: ${LOG_DIR}"

# Run training
cd "${VERL_ROOT}"
exec ${CMD}