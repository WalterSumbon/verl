# DTO: Dual Thinking Optimization

**DTO (Dual Thinking Optimization)** is a contrastive learning algorithm designed for reasoning models that use thinking tags. The algorithm generates multiple thinking processes for each input and uses DPO-style contrastive learning to optimize the model based on which thinking process leads to better outcomes.

## Algorithm Overview

DTO addresses the challenge of training reasoning models by:

1. **Dual Thinking Generation**: For each input prompt, the model generates two different thinking processes using different temperatures or sampling strategies.

2. **Contrastive Learning**: The algorithm computes the log probability of reaching the expected output from each thinking process, then uses a DPO-style contrastive loss to prefer the better thinking process.

3. **Thinking Tag Structure**: The model uses `<think>` and `</think>` tags to separate reasoning from the final answer:
   ```
   <think>Step-by-step reasoning process...</think>Final answer
   ```

## Key Features

- **No separate reward model required**: Uses the target output probability as the quality signal
- **Contrastive learning**: Learns to prefer better thinking processes over worse ones  
- **Flexible thinking formats**: Supports customizable thinking tags
- **Distributed training**: Built on verl's Ray-based distributed framework
- **Memory efficient**: Reuses existing model infrastructure

## Installation

DTO is implemented as a recipe in the verl framework. Ensure you have verl installed:

```bash
# Install verl (refer to main verl installation guide)
pip install verl

# No additional dependencies required for DTO
```

## Quick Start

### 1. Prepare Your Dataset

Create a JSONL file where each line contains:

```json
{
  "id": "example_1",
  "prompt": "What is 2 + 2?",
  "expected_output": "2 + 2 = 4",
  "domain": "math"
}
```

You can use the provided data format example:

```bash
cd recipe/dto
python data_format_example.py
```

This will create sample datasets in `data/reasoning_dataset.jsonl` and `data/reasoning_eval.jsonl`.

### 2. Configure Training

Edit the configuration file `config/dto_trainer.yaml`:

```yaml
model:
  path: "Qwen/Qwen2.5-7B-Instruct"  # Your reasoning model

dto:
  beta: 0.1                         # Contrastive loss temperature
  thinking_temperature: 0.8         # Temperature for diverse thinking
  num_thinking_samples: 2           # Number of thinking processes per prompt

data:
  train_batch_size: 32
  dataset_path: "data/reasoning_dataset.jsonl"
  eval_dataset_path: "data/reasoning_eval.jsonl"

training:
  num_iterations: 1000
  learning_rate: 1e-5
```

### 3. Run Training

#### Local Training

```bash
cd recipe/dto
./run_dto.sh
```

#### Distributed Training

```bash
# Start Ray cluster first
ray start --head --port=8265

# Run training
./run_dto.sh --ray-address ray://localhost:8265
```

#### Custom Configuration

```bash
./run_dto.sh --config my_custom_config.yaml --log-level DEBUG
```

## Configuration Reference

### DTO-Specific Settings

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dto.beta` | Temperature parameter for contrastive loss | 0.1 |
| `dto.thinking_temperature` | Temperature for generating diverse thinking | 0.8 |
| `dto.num_thinking_samples` | Number of thinking processes per prompt | 2 |
| `dto.use_reward_model` | Whether to use external reward model | false |
| `dto.think_start_tag` | Start tag for thinking content | `<think>` |
| `dto.think_end_tag` | End tag for thinking content | `</think>` |

### Training Settings

| Parameter | Description | Default |
|-----------|-------------|---------|
| `training.num_iterations` | Total training iterations | 1000 |
| `training.checkpoint_interval` | Checkpoint saving frequency | 100 |
| `training.eval_interval` | Evaluation frequency | 50 |
| `training.learning_rate` | Learning rate | 1e-5 |
| `training.max_grad_norm` | Gradient clipping threshold | 1.0 |

### Data Settings

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.train_batch_size` | Training batch size | 32 |
| `data.max_prompt_length` | Maximum prompt length | 512 |
| `data.max_response_length` | Maximum response length | 1024 |
| `data.dataset_path` | Path to training data | - |
| `data.eval_dataset_path` | Path to evaluation data | - |

## Data Format

### Input Format

Each training example should be a JSON object with:

- `prompt`: The input question or problem
- `expected_output`: The correct answer or solution
- `id` (optional): Unique identifier
- `domain` (optional): Problem category

### Example Training Process

Given a prompt: "What is the area of a rectangle with length 8m and width 5m?"

1. **Thinking Process 1**:
   ```
   <think>I need to use the area formula for rectangles. Area = length × width. So 8 × 5.</think>40 square meters
   ```

2. **Thinking Process 2**:
   ```
   <think>For rectangle area, I multiply the dimensions. Length is 8m, width is 5m.</think>The area is 40 square meters
   ```

3. **Expected Output**: "The area is length × width = 8 × 5 = 40 square meters"

4. **DTO Training**: Computes log P(expected_output | thinking_1 + prompt) and log P(expected_output | thinking_2 + prompt), then uses contrastive loss to prefer the better thinking process.

## Architecture

DTO extends verl's distributed training framework with:

- **DTOWorker**: Handles thinking generation and probability computation
- **DTORewardModel**: Optional external evaluation of thinking quality  
- **DTORayTrainer**: Orchestrates the distributed training process
- **ThinkingParser**: Handles parsing and formatting of thinking tags

## Advanced Usage

### Custom Reward Models

Enable external reward model evaluation:

```yaml
dto:
  use_reward_model: true
  
reward_model:
  enable: true
  model:
    path: "path/to/reward/model"
```

### Custom Thinking Tags

Modify thinking tag format:

```yaml
dto:
  think_start_tag: "[REASONING]"
  think_end_tag: "[/REASONING]"
```

### Multi-GPU Training

Configure resource allocation:

```yaml
resources:
  actor_rollout_ref:
    num_gpus: 4
    num_cpus: 16
```

### Tracking and Monitoring

Enable experiment tracking:

```yaml
tracking:
  enable: true
  backend: "wandb"
  project_name: "dto-reasoning"
  experiment_name: "my-experiment"
```

## Performance Tips

1. **Batch Size**: Start with smaller batch sizes (16-32) and increase based on memory
2. **Thinking Temperature**: Higher values (0.8-1.0) create more diverse thinking processes
3. **Beta Parameter**: Lower values (0.05-0.1) for more conservative updates
4. **Gradient Clipping**: Use `max_grad_norm: 1.0` to stabilize training

## Troubleshooting

### Common Issues

1. **Out of Memory**: Reduce batch size or enable gradient checkpointing
   ```yaml
   memory:
     gradient_checkpointing: true
   ```

2. **Ray Connection Issues**: Check Ray cluster status and address
   ```bash
   ray status
   ```

3. **Data Loading Errors**: Verify JSONL format and file paths
   ```bash
   python data_format_example.py  # Validate format
   ```

### Debug Mode

Run with debug logging:

```bash
./run_dto.sh --log-level DEBUG
```

## Examples

### Math Reasoning

```json
{
  "prompt": "If a car travels 300 km in 4 hours, what is its average speed?",
  "expected_output": "Average speed = distance ÷ time = 300 km ÷ 4 hours = 75 km/h"
}
```

### Code Generation

```json
{
  "prompt": "Write a Python function to find the maximum element in a list",
  "expected_output": "```python\ndef find_max(lst):\n    return max(lst)\n```"
}
```

### Logical Reasoning

```json
{
  "prompt": "All cats are animals. Fluffy is a cat. Is Fluffy an animal?",
  "expected_output": "Yes, Fluffy is an animal because all cats are animals and Fluffy is a cat."
}
```

## Citation

If you use DTO in your research, please cite:

```bibtex
@misc{dto2024,
  title={DTO: Dual Thinking Optimization for Reasoning Models},
  author={Your Name},
  year={2024},
  howpublished={https://github.com/volcengine/verl/tree/main/recipe/dto}
}
```

## Contributing

Contributions are welcome! Please:

1. Follow the existing code style
2. Add tests for new functionality
3. Update documentation as needed
4. Submit pull requests to the main verl repository

## License

This project is licensed under the Apache License 2.0 - see the LICENSE file for details.