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
Example script showing the expected data format for DTO training.
"""

import json
import os
from typing import List, Dict, Any


def create_sample_dataset(output_path: str, num_examples: int = 100):
    """
    Create a sample dataset for DTO training.
    
    Args:
        output_path: Path to save the dataset
        num_examples: Number of examples to generate
    """
    
    # Sample math reasoning problems
    math_problems = [
        {
            "prompt": "What is the area of a rectangle with length 8 meters and width 5 meters?",
            "expected_output": "The area of a rectangle is length × width = 8 × 5 = 40 square meters."
        },
        {
            "prompt": "If a train travels 120 km in 2 hours, what is its average speed?",
            "expected_output": "Average speed = distance ÷ time = 120 km ÷ 2 hours = 60 km/h."
        },
        {
            "prompt": "Solve for x: 2x + 5 = 13",
            "expected_output": "2x + 5 = 13\n2x = 13 - 5\n2x = 8\nx = 4"
        },
        {
            "prompt": "What is 15% of 200?",
            "expected_output": "15% of 200 = 0.15 × 200 = 30"
        },
        {
            "prompt": "A circle has a radius of 6 cm. What is its circumference?",
            "expected_output": "Circumference = 2πr = 2 × π × 6 = 12π ≈ 37.7 cm"
        }
    ]
    
    # Logical reasoning problems
    logic_problems = [
        {
            "prompt": "All birds can fly. Penguins are birds. Can penguins fly?",
            "expected_output": "Based on the given premises, penguins should be able to fly. However, this contradicts real-world knowledge that penguins cannot fly, indicating a flaw in the initial premise."
        },
        {
            "prompt": "If it rains, the ground gets wet. The ground is wet. Did it rain?",
            "expected_output": "We cannot conclude that it rained. While rain causes wet ground, there could be other causes (sprinklers, floods, etc.). This is the logical fallacy of affirming the consequent."
        },
        {
            "prompt": "Every student in the class likes math or science. Alice doesn't like math. What can we conclude?",
            "expected_output": "Since Alice doesn't like math, and every student likes math or science, Alice must like science."
        }
    ]
    
    # Code problems
    code_problems = [
        {
            "prompt": "Write a Python function to check if a number is even.",
            "expected_output": "```python\ndef is_even(n):\n    return n % 2 == 0\n```\nThis function returns True if the number is divisible by 2 (even), False otherwise."
        },
        {
            "prompt": "What is the time complexity of binary search?",
            "expected_output": "The time complexity of binary search is O(log n), where n is the number of elements in the sorted array. This is because we eliminate half of the search space in each iteration."
        }
    ]
    
    # Combine all problems
    all_problems = math_problems + logic_problems + code_problems
    
    # Generate dataset
    dataset = []
    for i in range(num_examples):
        problem = all_problems[i % len(all_problems)]
        
        # Add some variation to prompts
        prompt = problem["prompt"]
        if i > 0 and i % len(all_problems) != 0:
            prompt = f"Problem {i+1}: " + prompt
        
        example = {
            "id": f"example_{i+1}",
            "prompt": prompt,
            "expected_output": problem["expected_output"],
            "domain": "math" if i % len(all_problems) < len(math_problems) 
                     else ("logic" if i % len(all_problems) < len(math_problems) + len(logic_problems) 
                          else "code")
        }
        
        dataset.append(example)
    
    # Save dataset
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for example in dataset:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    
    print(f"Created dataset with {len(dataset)} examples at {output_path}")


def create_sample_thinking_examples():
    """
    Show examples of what thinking processes might look like.
    """
    
    examples = [
        {
            "prompt": "What is the area of a rectangle with length 8 meters and width 5 meters?",
            "thinking_1": "I need to calculate the area of a rectangle. The formula for the area of a rectangle is length multiplied by width. So I need to multiply 8 meters by 5 meters.",
            "thinking_2": "To find the area, I should use the rectangle area formula. Area = length × width. The length is 8m and width is 5m, so I'll multiply these values together.",
            "expected_output": "The area of a rectangle is length × width = 8 × 5 = 40 square meters."
        },
        {
            "prompt": "Solve for x: 2x + 5 = 13",
            "thinking_1": "This is a linear equation. I need to isolate x. First, I'll subtract 5 from both sides to get 2x = 8, then divide by 2 to get x = 4.",
            "thinking_2": "I have the equation 2x + 5 = 13. To solve for x, I need to get x by itself. I'll move the constant term to the right side by subtracting 5, then divide by the coefficient of x.",
            "expected_output": "2x + 5 = 13\n2x = 13 - 5\n2x = 8\nx = 4"
        }
    ]
    
    print("\n=== Sample Thinking Examples ===")
    for i, example in enumerate(examples, 1):
        print(f"\nExample {i}:")
        print(f"Prompt: {example['prompt']}")
        print(f"Thinking Process 1: {example['thinking_1']}")
        print(f"Thinking Process 2: {example['thinking_2']}")
        print(f"Expected Output: {example['expected_output']}")
        print("-" * 80)


def load_dataset(file_path: str) -> List[Dict[str, Any]]:
    """
    Load dataset from JSONL file.
    
    Args:
        file_path: Path to the dataset file
        
    Returns:
        List of dataset examples
    """
    dataset = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            example = json.loads(line.strip())
            dataset.append(example)
    
    return dataset


def main():
    """Main function to demonstrate dataset creation."""
    
    print("=== DTO Dataset Format Example ===")
    
    # Create sample datasets
    train_path = "data/reasoning_dataset.jsonl"
    eval_path = "data/reasoning_eval.jsonl"
    
    print(f"\nCreating training dataset: {train_path}")
    create_sample_dataset(train_path, num_examples=1000)
    
    print(f"Creating evaluation dataset: {eval_path}")
    create_sample_dataset(eval_path, num_examples=200)
    
    # Show format examples
    print(f"\nLoading sample from {train_path}")
    dataset = load_dataset(train_path)
    
    print(f"\nDataset size: {len(dataset)}")
    print(f"First example:")
    print(json.dumps(dataset[0], indent=2, ensure_ascii=False))
    
    # Show thinking examples
    create_sample_thinking_examples()
    
    print("\n=== Expected Data Format ===")
    print("Each line in the JSONL file should contain:")
    print("{")
    print('  "id": "unique_identifier",')
    print('  "prompt": "The input question/problem",')
    print('  "expected_output": "The correct answer/solution",')
    print('  "domain": "problem_category (optional)"')
    print("}")
    
    print("\n=== DTO Training Process ===")
    print("1. For each prompt, DTO generates 2 different thinking processes")
    print("2. Each thinking process is combined with the expected output")
    print("3. The model computes log probabilities for both thinking->answer paths")
    print("4. DTO uses contrastive learning to prefer better thinking processes")


if __name__ == "__main__":
    main()