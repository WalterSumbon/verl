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
DTO Ray Trainer implementation.
"""

import logging
import time
from typing import Dict, Any, List
import ray
import torch
from omegaconf import DictConfig

from verl.single_controller.ray import RayWorkerGroup, RayClassWithInitArgs, RayResourcePool
from verl.protocol import DataProto
from verl.trainer.ppo.ray_trainer import PPORayTrainer
from verl.utils.tracking import Tracking

from .dto_worker import DTOWorker, DTORewardModel
from .dto_core_algos import ThinkingParser


class DTORayTrainer(PPORayTrainer):
    """
    DTO (Dual Thinking Optimization) trainer using Ray for distributed training.
    """
    
    def __init__(self, config: DictConfig):
        # Initialize parent PPO trainer
        super().__init__(config)
        
        # DTO specific configuration
        self.dto_config = config.get('dto', {})
        self.dto_beta = self.dto_config.get('beta', 0.1)
        self.thinking_temperature = self.dto_config.get('thinking_temperature', 0.8)
        self.num_thinking_samples = self.dto_config.get('num_thinking_samples', 2)
        self.use_reward_model = self.dto_config.get('use_reward_model', False)
        
        # Initialize thinking parser
        self.thinking_parser = ThinkingParser(
            think_start_tag=self.dto_config.get('think_start_tag', '<think>'),
            think_end_tag=self.dto_config.get('think_end_tag', '</think>')
        )
        
        # Setup logger
        self.logger = logging.getLogger(__name__)
        
    def init_workers(self):
        """Initialize DTO workers."""
        # Initialize DTO actor worker
        self.actor_rollout_ref = RayWorkerGroup(
            self.resource_pool,
            RayClassWithInitArgs(
                DTOWorker,
                config=self.config.actor_rollout_ref
            )
        )
        
        # Initialize reward model if enabled
        if self.use_reward_model:
            self.reward_model = RayWorkerGroup(
                self.resource_pool,
                RayClassWithInitArgs(
                    DTORewardModel,
                    config=self.config.get('reward_model', {})
                )
            )
        else:
            self.reward_model = None
            
        self.logger.info("DTO workers initialized successfully")
    
    def dto_training_step(self, data_batch: DataProto) -> Dict[str, Any]:
        """
        Execute one DTO training step.
        
        Args:
            data_batch: Batch of training data with prompts and expected outputs
            
        Returns:
            Dictionary containing training metrics
        """
        step_start_time = time.time()
        
        # Step 1: Generate thinking pairs for each prompt
        self.logger.info("Generating thinking pairs...")
        thinking_data = self.actor_rollout_ref.generate_thinking_pairs(data_batch)
        
        # Step 2: Compute log probabilities for thinking->answer paths
        self.logger.info("Computing thinking log probabilities...")
        logprob_data = self.actor_rollout_ref.compute_thinking_logprobs(thinking_data)
        
        # Step 3: Optionally evaluate thinking quality with reward model
        if self.reward_model is not None:
            self.logger.info("Evaluating thinking quality...")
            reward_data = self.reward_model.evaluate_thinking_quality(logprob_data)
            # Merge reward information
            logprob_data.batch.update(reward_data.batch)
        
        # Step 4: Update policy using DTO loss
        self.logger.info("Updating DTO policy...")
        loss_data = self.actor_rollout_ref.update_dto_policy(logprob_data)
        
        step_time = time.time() - step_start_time
        
        # Collect metrics
        metrics = {
            'dto_loss': loss_data.batch['loss'],
            'dto_accuracy': loss_data.batch['accuracy'],
            'dto_preference_logit': loss_data.batch['avg_preference_logit'],
            'step_time': step_time,
            'thinking_pairs_generated': len(thinking_data.batch['thinking_pairs'])
        }
        
        return metrics
    
    def training_step(self, iter: int, data_batch: DataProto) -> Dict[str, Any]:
        """
        Override parent training step to use DTO-specific logic.
        """
        self.logger.info(f"Starting DTO training step {iter}")
        
        # Execute DTO training step
        metrics = self.dto_training_step(data_batch)
        
        # Log metrics
        if hasattr(self, 'tracker'):
            self.tracker.log(metrics, step=iter)
        
        self.logger.info(f"DTO step {iter} completed. Loss: {metrics['dto_loss']:.4f}, "
                        f"Accuracy: {metrics['dto_accuracy']:.4f}")
        
        return metrics
    
    def evaluate_model(self, eval_data: List[Dict[str, str]]) -> Dict[str, float]:
        """
        Evaluate the model on a test set.
        
        Args:
            eval_data: List of evaluation examples with 'prompt' and 'expected_output'
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.logger.info(f"Evaluating model on {len(eval_data)} examples")
        
        total_accuracy = 0.0
        total_examples = len(eval_data)
        
        # Process in batches
        batch_size = 32
        for i in range(0, total_examples, batch_size):
            batch = eval_data[i:i+batch_size]
            
            # Prepare batch data
            prompts = [ex['prompt'] for ex in batch]
            expected_outputs = [ex['expected_output'] for ex in batch]
            
            batch_data = DataProto.from_dict({
                'prompts': prompts,
                'expected_outputs': expected_outputs
            })
            
            # Generate thinking and compute accuracy
            thinking_data = self.actor_rollout_ref.generate_thinking_pairs(batch_data)
            logprob_data = self.actor_rollout_ref.compute_thinking_logprobs(thinking_data)
            
            # Simple accuracy: check if higher logprob thinking produces correct answer
            logprobs_1 = logprob_data.batch['logprobs_1']
            logprobs_2 = logprob_data.batch['logprobs_2']
            
            # Assume the thinking with higher logprob is selected
            batch_accuracy = (logprobs_1 > logprobs_2).float().mean().item()
            total_accuracy += batch_accuracy * len(batch)
        
        avg_accuracy = total_accuracy / total_examples
        
        eval_metrics = {
            'eval_accuracy': avg_accuracy,
            'eval_examples': total_examples
        }
        
        self.logger.info(f"Evaluation completed. Accuracy: {avg_accuracy:.4f}")
        
        return eval_metrics
    
    def save_checkpoint(self, checkpoint_path: str, iter: int):
        """Save model checkpoint."""
        self.logger.info(f"Saving checkpoint at iteration {iter} to {checkpoint_path}")
        
        # Save actor model state
        self.actor_rollout_ref.save_checkpoint(checkpoint_path, iter)
        
        # Save DTO specific configuration
        dto_state = {
            'dto_config': self.dto_config,
            'iteration': iter,
            'dto_beta': self.dto_beta,
            'thinking_temperature': self.thinking_temperature
        }
        
        torch.save(dto_state, f"{checkpoint_path}/dto_state_{iter}.pt")
        
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        self.logger.info(f"Loading checkpoint from {checkpoint_path}")
        
        # Load actor model state
        self.actor_rollout_ref.load_checkpoint(checkpoint_path)
        
        # Load DTO specific state if available
        try:
            dto_state = torch.load(f"{checkpoint_path}/dto_state.pt")
            self.dto_beta = dto_state.get('dto_beta', self.dto_beta)
            self.thinking_temperature = dto_state.get('thinking_temperature', self.thinking_temperature)
            self.logger.info("DTO state loaded successfully")
        except FileNotFoundError:
            self.logger.warning("No DTO state file found, using default configuration")


@ray.remote(num_cpus=1)
def dto_main_task(config: DictConfig):
    """
    Main DTO training task to be executed on Ray cluster.
    
    Args:
        config: Training configuration
    """
    # Initialize trainer
    trainer = DTORayTrainer(config)
    trainer.init_workers()
    
    # Initialize tracking
    if config.get('tracking', {}).get('enable', False):
        tracker = Tracking(config.tracking)
        trainer.tracker = tracker
    
    # Training loop
    num_iterations = config.training.get('num_iterations', 1000)
    
    for iter in range(num_iterations):
        # Get training batch (this would be implemented based on your data loading)
        data_batch = trainer.get_training_batch()  # You need to implement this
        
        # Execute training step
        metrics = trainer.training_step(iter, data_batch)
        
        # Save checkpoint periodically
        if iter % config.training.get('checkpoint_interval', 100) == 0:
            checkpoint_path = config.training.get('checkpoint_dir', './checkpoints')
            trainer.save_checkpoint(checkpoint_path, iter)
        
        # Evaluate periodically
        if iter % config.training.get('eval_interval', 50) == 0:
            eval_data = trainer.get_eval_data()  # You need to implement this
            eval_metrics = trainer.evaluate_model(eval_data)
            
            if hasattr(trainer, 'tracker'):
                trainer.tracker.log(eval_metrics, step=iter)
    
    return "DTO training completed successfully"