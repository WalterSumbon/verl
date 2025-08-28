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
Core DTO (Dual Thinking Optimization) algorithm implementation.
This implements contrastive learning for reasoning models with thinking tags.
"""

import re
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np

from verl.protocol import DataProto
from verl.trainer.ppo.core_algos import register_policy_loss
import verl.utils.torch_functional as verl_F


class ThinkingParser:
    """Parser for handling thinking tags in model responses."""
    
    def __init__(self, think_start_tag="<think>", think_end_tag="</think>"):
        self.think_start_tag = think_start_tag
        self.think_end_tag = think_end_tag
        
    def parse_response(self, response: str) -> Tuple[str, str]:
        """
        Parse response to extract thinking and answer parts.
        
        Returns:
            thinking: The content within thinking tags
            answer: The content after thinking tags
        """
        if self.think_start_tag in response and self.think_end_tag in response:
            # Find thinking content
            start_idx = response.find(self.think_start_tag) + len(self.think_start_tag)
            end_idx = response.find(self.think_end_tag)
            
            thinking_part = response[start_idx:end_idx].strip()
            answer_part = response[end_idx + len(self.think_end_tag):].strip()
            
            return thinking_part, answer_part
        else:
            # No thinking tags found
            return "", response.strip()
    
    def format_with_thinking(self, thinking: str, answer: str) -> str:
        """Format thinking and answer into a complete response."""
        return f"{self.think_start_tag}{thinking}{self.think_end_tag}{answer}"


def compute_dto_loss(
    logprobs_chosen: torch.Tensor,
    logprobs_rejected: torch.Tensor, 
    beta: float = 0.1,
    reduction: str = "mean"
) -> Dict[str, torch.Tensor]:
    """
    Compute DTO (Dual Thinking Optimization) loss using DPO-style contrastive learning.
    
    Args:
        logprobs_chosen: Log probabilities for the preferred thinking->answer path
        logprobs_rejected: Log probabilities for the rejected thinking->answer path
        beta: Temperature parameter for the loss
        reduction: How to reduce the loss ('mean', 'sum', 'none')
    
    Returns:
        Dictionary containing loss and metrics
    """
    # Compute preference logits (higher means more preferred)
    preference_logits = beta * (logprobs_chosen - logprobs_rejected)
    
    # DPO-style loss: -log(sigmoid(preference_logits))
    loss = -F.logsigmoid(preference_logits)
    
    if reduction == "mean":
        loss = loss.mean()
    elif reduction == "sum":
        loss = loss.sum()
    
    # Compute metrics
    with torch.no_grad():
        accuracy = (logprobs_chosen > logprobs_rejected).float().mean()
        avg_preference_logit = preference_logits.mean()
        
    return {
        "loss": loss,
        "accuracy": accuracy,
        "avg_preference_logit": avg_preference_logit,
        "avg_chosen_logprob": logprobs_chosen.mean(),
        "avg_rejected_logprob": logprobs_rejected.mean()
    }


@register_policy_loss("dto")
def dto_policy_loss(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str,
    config: Optional[object] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    DTO policy loss function compatible with verl's policy loss interface.
    
    This assumes the advantages contain the preference signals for contrastive learning.
    """
    # For DTO, we use the log probabilities directly in contrastive learning
    # The advantages should contain the preference information (chosen vs rejected)
    
    # Get DTO config
    beta = getattr(config, 'dto_beta', 0.1) if config else 0.1
    
    # Separate chosen and rejected based on advantages sign
    # Positive advantages indicate chosen, negative indicate rejected
    chosen_mask = advantages > 0
    rejected_mask = advantages < 0
    
    if chosen_mask.sum() == 0 or rejected_mask.sum() == 0:
        # Fallback to simple policy gradient if we don't have pairs
        ratio = torch.exp(log_prob - old_log_prob)
        pg_loss = -torch.abs(advantages) * ratio
        loss = verl_F.masked_mean(pg_loss, response_mask)
        
        return loss, torch.zeros_like(loss), torch.zeros_like(loss), response_mask
    
    # Compute DTO loss for chosen/rejected pairs
    chosen_logprobs = verl_F.masked_mean(log_prob, response_mask & chosen_mask.unsqueeze(-1))
    rejected_logprobs = verl_F.masked_mean(log_prob, response_mask & rejected_mask.unsqueeze(-1))
    
    dto_results = compute_dto_loss(chosen_logprobs, rejected_logprobs, beta)
    loss = dto_results["loss"]
    
    # Return format expected by verl
    loss_info = dto_results["accuracy"]  # Use accuracy as loss info
    loss_dict = torch.tensor(dto_results["avg_preference_logit"])  # Use preference logit as additional metric
    
    return loss, loss_info, loss_dict, response_mask


class DTOAdvantageEstimator:
    """Advantage estimator specifically for DTO algorithm."""
    
    def __init__(self, thinking_parser: ThinkingParser):
        self.thinking_parser = thinking_parser
        
    def compute_advantages(
        self,
        thinking_pairs: List[Tuple[str, str]], 
        expected_outputs: List[str],
        logprob_fn: callable
    ) -> torch.Tensor:
        """
        Compute advantages for DTO by comparing two thinking processes.
        
        Args:
            thinking_pairs: List of (thinking1, thinking2) pairs
            expected_outputs: List of expected answer outputs
            logprob_fn: Function to compute log probabilities
            
        Returns:
            Advantages tensor where positive values indicate preference for first thinking
        """
        advantages = []
        
        for (thinking1, thinking2), expected_output in zip(thinking_pairs, expected_outputs):
            # Format complete responses with thinking
            response1 = self.thinking_parser.format_with_thinking(thinking1, expected_output)
            response2 = self.thinking_parser.format_with_thinking(thinking2, expected_output)
            
            # Compute log probabilities for each path
            logprob1 = logprob_fn(response1)
            logprob2 = logprob_fn(response2)
            
            # Advantage is the difference (higher logprob gets positive advantage)
            advantage = logprob1 - logprob2
            advantages.append(advantage)
            
        return torch.tensor(advantages)


def create_dto_data_pairs(
    prompts: List[str],
    thinking_pairs: List[Tuple[str, str]],
    expected_outputs: List[str],
    thinking_parser: ThinkingParser
) -> DataProto:
    """
    Create data pairs for DTO training.
    
    Args:
        prompts: Input prompts
        thinking_pairs: Pairs of thinking processes
        expected_outputs: Expected answer outputs
        thinking_parser: Parser for thinking tags
        
    Returns:
        DataProto with formatted data for training
    """
    chosen_responses = []
    rejected_responses = []
    
    for prompt, (thinking1, thinking2), expected_output in zip(prompts, thinking_pairs, expected_outputs):
        # Create full responses with thinking
        response1 = thinking_parser.format_with_thinking(thinking1, expected_output)
        response2 = thinking_parser.format_with_thinking(thinking2, expected_output)
        
        # For now, randomly assign which is "chosen" vs "rejected"
        # In practice, you might use a reward model or other criteria
        if np.random.random() > 0.5:
            chosen_responses.append(response1)
            rejected_responses.append(response2)
        else:
            chosen_responses.append(response2)
            rejected_responses.append(response1)
    
    return DataProto.from_dict({
        'prompts': prompts,
        'chosen_responses': chosen_responses,
        'rejected_responses': rejected_responses,
        'expected_outputs': expected_outputs
    })