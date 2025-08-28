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
DTO Worker implementation for distributed training.
"""

import torch
import ray
from typing import Dict, List, Tuple, Optional
import copy

from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import register, Dispatch
from verl.protocol import DataProto
from verl.workers.fsdp_workers import FSDPActorRolloutRefWorker
from verl.workers.config import ActorConfig

from .dto_core_algos import ThinkingParser, compute_dto_loss, create_dto_data_pairs


@ray.remote
class DTOWorker(FSDPActorRolloutRefWorker):
    """
    DTO Worker that extends FSDP actor to implement Dual Thinking Optimization.
    """
    
    def __init__(self, config: ActorConfig):
        super().__init__(config)
        
        # Initialize thinking parser
        self.thinking_parser = ThinkingParser(
            think_start_tag=getattr(config, 'think_start_tag', '<think>'),
            think_end_tag=getattr(config, 'think_end_tag', '</think>')
        )
        
        # DTO specific config
        self.dto_beta = getattr(config, 'dto_beta', 0.1)
        self.thinking_temperature = getattr(config, 'thinking_temperature', 0.8)
        self.num_thinking_samples = getattr(config, 'num_thinking_samples', 2)
        
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_thinking_pairs(self, data: DataProto) -> DataProto:
        """
        Generate pairs of thinking processes for each input prompt.
        
        Args:
            data: Input data containing prompts and expected outputs
            
        Returns:
            DataProto with generated thinking pairs
        """
        prompts = data.batch['prompts']
        expected_outputs = data.batch.get('expected_outputs', [])
        
        thinking_pairs = []
        
        for prompt in prompts:
            # Generate multiple thinking processes with different temperatures/seeds
            thinking_processes = []
            
            for i in range(self.num_thinking_samples):
                # Use different random seeds for diversity
                with torch.random.fork_rng():
                    torch.manual_seed(torch.randint(0, 10000, (1,)).item() + i)
                    
                    # Generate thinking process
                    thinking_input = f"{prompt}\n\nLet me think about this step by step."
                    
                    # Use the actor model to generate thinking
                    with torch.no_grad():
                        thinking_response = self._generate_with_temperature(
                            thinking_input, 
                            temperature=self.thinking_temperature,
                            max_new_tokens=512
                        )
                    
                    # Parse thinking from response
                    thinking, _ = self.thinking_parser.parse_response(thinking_response)
                    thinking_processes.append(thinking)
            
            # Create pairs from the generated thinking processes
            thinking_pair = (thinking_processes[0], thinking_processes[1])
            thinking_pairs.append(thinking_pair)
        
        return DataProto.from_dict({
            'prompts': prompts,
            'thinking_pairs': thinking_pairs,
            'expected_outputs': expected_outputs
        })
    
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_thinking_logprobs(self, data: DataProto) -> DataProto:
        """
        Compute log probabilities for thinking->answer paths.
        
        Args:
            data: Data containing thinking pairs and expected outputs
            
        Returns:
            DataProto with computed log probabilities
        """
        prompts = data.batch['prompts']
        thinking_pairs = data.batch['thinking_pairs']
        expected_outputs = data.batch['expected_outputs']
        
        logprobs_1, logprobs_2 = [], []
        
        for prompt, (thinking1, thinking2), expected_output in zip(
            prompts, thinking_pairs, expected_outputs
        ):
            # Create complete responses
            response1 = self.thinking_parser.format_with_thinking(thinking1, expected_output)
            response2 = self.thinking_parser.format_with_thinking(thinking2, expected_output)
            
            # Compute log probabilities
            logprob1 = self._compute_sequence_logprob(prompt, response1)
            logprob2 = self._compute_sequence_logprob(prompt, response2)
            
            logprobs_1.append(logprob1)
            logprobs_2.append(logprob2)
        
        return DataProto.from_dict({
            'prompts': prompts,
            'thinking_pairs': thinking_pairs,
            'expected_outputs': expected_outputs,
            'logprobs_1': torch.stack(logprobs_1),
            'logprobs_2': torch.stack(logprobs_2)
        })
    
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_dto_policy(self, data: DataProto) -> DataProto:
        """
        Update policy using DTO loss.
        
        Args:
            data: Data containing log probabilities for thinking pairs
            
        Returns:
            DataProto with loss information
        """
        logprobs_1 = data.batch['logprobs_1']
        logprobs_2 = data.batch['logprobs_2']
        
        # Determine which thinking process is "chosen" based on quality
        # For now, use the one with higher log probability as chosen
        chosen_mask = logprobs_1 > logprobs_2
        
        chosen_logprobs = torch.where(chosen_mask, logprobs_1, logprobs_2)
        rejected_logprobs = torch.where(chosen_mask, logprobs_2, logprobs_1)
        
        # Compute DTO loss
        dto_results = compute_dto_loss(
            chosen_logprobs, 
            rejected_logprobs, 
            beta=self.dto_beta
        )
        
        # Backward pass
        loss = dto_results["loss"]
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return DataProto.from_dict({
            'loss': loss.item(),
            'accuracy': dto_results['accuracy'].item(),
            'avg_preference_logit': dto_results['avg_preference_logit'].item()
        })
    
    def _generate_with_temperature(self, prompt: str, temperature: float, max_new_tokens: int = 512) -> str:
        """Helper method to generate text with specified temperature."""
        # This would use your model's generation method
        # Implementation depends on your specific model setup
        inputs = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Remove the input prompt from the generated text
        response = generated_text[len(prompt):].strip()
        
        return response
    
    def _compute_sequence_logprob(self, prompt: str, response: str) -> torch.Tensor:
        """Helper method to compute log probability of a sequence."""
        full_text = prompt + response
        inputs = self.tokenizer.encode(full_text, return_tensors='pt').to(self.device)
        
        with torch.no_grad():
            outputs = self.model(inputs, labels=inputs)
            # Get log probabilities for the response tokens only
            prompt_len = len(self.tokenizer.encode(prompt))
            response_logprobs = outputs.logits[0, prompt_len-1:-1, :]  # Shift by 1 for next token prediction
            response_tokens = inputs[0, prompt_len:]
            
            # Compute log probability of the response
            log_probs = torch.nn.functional.log_softmax(response_logprobs, dim=-1)
            token_log_probs = log_probs.gather(1, response_tokens.unsqueeze(1)).squeeze(1)
            
            return token_log_probs.mean()  # Average log probability per token


@ray.remote  
class DTORewardModel(Worker):
    """
    Simple reward model for evaluating thinking quality in DTO.
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def evaluate_thinking_quality(self, data: DataProto) -> DataProto:
        """
        Evaluate the quality of thinking processes.
        This is a placeholder - you can implement more sophisticated reward models.
        """
        thinking_pairs = data.batch['thinking_pairs']
        expected_outputs = data.batch['expected_outputs']
        
        rewards_1, rewards_2 = [], []
        
        for (thinking1, thinking2), expected in zip(thinking_pairs, expected_outputs):
            # Simple heuristic: longer, more detailed thinking gets higher reward
            # In practice, you might use a trained reward model
            reward1 = self._simple_thinking_reward(thinking1, expected)
            reward2 = self._simple_thinking_reward(thinking2, expected)
            
            rewards_1.append(reward1)
            rewards_2.append(reward2)
        
        return DataProto.from_dict({
            'rewards_1': torch.tensor(rewards_1),
            'rewards_2': torch.tensor(rewards_2),
            'thinking_pairs': thinking_pairs,
            'expected_outputs': expected_outputs
        })
    
    def _simple_thinking_reward(self, thinking: str, expected_output: str) -> float:
        """Simple reward function based on thinking length and keyword matching."""
        base_reward = len(thinking.split()) / 100.0  # Length-based reward
        
        # Bonus for mentioning key concepts
        key_words = ['step', 'because', 'therefore', 'analyze', 'consider']
        keyword_bonus = sum(1 for word in key_words if word.lower() in thinking.lower()) * 0.1
        
        return base_reward + keyword_bonus