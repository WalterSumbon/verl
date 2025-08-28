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
DTO (Dual Thinking Optimization) Recipe

A contrastive learning algorithm for reasoning models with thinking tags.
"""

__version__ = "0.1.0"
__author__ = "VERL Community"
__email__ = "verl@example.com"

from .dto_core_algos import (
    ThinkingParser,
    compute_dto_loss,
    dto_policy_loss,
    DTOAdvantageEstimator,
    create_dto_data_pairs
)

from .dto_worker import DTOWorker, DTORewardModel
from .dto_ray_trainer import DTORayTrainer, dto_main_task

__all__ = [
    # Core algorithms
    "ThinkingParser",
    "compute_dto_loss", 
    "dto_policy_loss",
    "DTOAdvantageEstimator",
    "create_dto_data_pairs",
    
    # Workers
    "DTOWorker",
    "DTORewardModel",
    
    # Trainer
    "DTORayTrainer",
    "dto_main_task"
]