#!/usr/bin/env python3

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

"""
Main script for DTO (Dual Thinking Optimization) training.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import ray
from omegaconf import DictConfig, OmegaConf

# Add the recipe directory to Python path
sys.path.insert(0, str(Path(__file__).parent))

from dto_ray_trainer import dto_main_task


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('dto_training.log')
        ]
    )


def load_config(config_path: str) -> DictConfig:
    """Load configuration from YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    config = OmegaConf.load(config_path)
    
    # Validate required configuration sections
    required_sections = ['model', 'data', 'training', 'dto']
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required configuration section: {section}")
    
    return config


def main():
    """Main function for DTO training."""
    parser = argparse.ArgumentParser(description="DTO (Dual Thinking Optimization) Training")
    parser.add_argument(
        "--config", 
        type=str, 
        required=True,
        help="Path to configuration file"
    )
    parser.add_argument(
        "--ray-address", 
        type=str, 
        default=None,
        help="Ray cluster address (e.g., ray://head_node_ip:10001)"
    )
    parser.add_argument(
        "--log-level", 
        type=str, 
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    parser.add_argument(
        "--num-cpus", 
        type=int, 
        default=None,
        help="Number of CPUs for Ray (local mode only)"
    )
    parser.add_argument(
        "--num-gpus", 
        type=int, 
        default=None,
        help="Number of GPUs for Ray (local mode only)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting DTO training...")
    logger.info(f"Configuration file: {args.config}")
    
    # Load configuration
    try:
        config = load_config(args.config)
        logger.info("Configuration loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        sys.exit(1)
    
    # Initialize Ray
    try:
        if args.ray_address:
            # Connect to existing Ray cluster
            ray.init(address=args.ray_address)
            logger.info(f"Connected to Ray cluster at {args.ray_address}")
        else:
            # Start local Ray cluster
            ray_kwargs = {}
            if args.num_cpus is not None:
                ray_kwargs['num_cpus'] = args.num_cpus
            if args.num_gpus is not None:
                ray_kwargs['num_gpus'] = args.num_gpus
                
            ray.init(**ray_kwargs)
            logger.info("Started local Ray cluster")
            
        logger.info(f"Ray cluster resources: {ray.cluster_resources()}")
        
    except Exception as e:
        logger.error(f"Failed to initialize Ray: {e}")
        sys.exit(1)
    
    # Submit training job to Ray
    try:
        logger.info("Submitting DTO training job to Ray cluster...")
        
        # Create remote task
        task = dto_main_task.remote(config)
        
        # Wait for completion
        result = ray.get(task)
        
        logger.info(f"Training completed successfully: {result}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)
    
    finally:
        # Shutdown Ray
        ray.shutdown()
        logger.info("Ray cluster shutdown complete")


if __name__ == "__main__":
    main()