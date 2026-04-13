# Complete Usage Guide: Data Generation Parameters

This guide provides exhaustive documentation of every parameter, configuration option, and usage pattern for the FHE CoT dataset generator.

---

## Table of Contents

1. [Command-Line Parameters Reference](#command-line-parameters-reference)
2. [Environment Variables Reference](#environment-variables-reference)
3. [Configuration File Options](#configuration-file-options)
4. [Complete Usage Examples](#complete-usage-examples)
5. [Parameter Combinations & Best Practices](#parameter-combinations--best-practices)
6. [Provider-Specific Settings](#provider-specific-settings)
7. [Performance Tuning Guide](#performance-tuning-guide)

---

## 1. Command-Line Parameters Reference

### Core Parameters

#### `--input` (Required)
- **Type**: `str`
- **Required**: Yes
- **Description**: Path to input JSON file containing optimization traces
- **Format**: File path (relative or absolute)
- **Example**:
  ```bash
  --input ../egraphs/traces.json
  --input /absolute/path/to/traces.json
  --input ./local_traces.json
  ```
- **Notes**: File must exist and be valid JSON

#### `--output`
- **Type**: `str`
- **Default**: `cot_dataset.jsonl`
- **Required**: No
- **Description**: Path to output JSONL file where training examples will be saved
- **Format**: File path (will be created if doesn't exist)
- **Example**:
  ```bash
  --output my_dataset.jsonl
  --output /path/to/output/dataset.jsonl
  --output results/experiment_001.jsonl
  ```
- **Notes**: 
  - Appends to existing file if `--resume` is enabled
  - Creates new file if `--no-resume` is used
  - Directory must exist

---

### LLM Provider Parameters

#### `--provider`
- **Type**: `str` (choice)
- **Default**: `openai`
- **Choices**: `openai`, `anthropic`, `groq`, `openrouter`, `vllm`
- **Required**: No
- **Description**: Select which LLM provider to use for reasoning generation
- **Example**:
  ```bash
  --provider openai      # Use OpenAI API
  --provider anthropic   # Use Anthropic Claude
  --provider groq        # Use Groq (fast & cheap)
  --provider openrouter  # Use OpenRouter (multi-model)
  --provider vllm        # Use local vLLM server
  ```
- **Notes**: Requires corresponding API key in environment

#### `--model`
- **Type**: `str`
- **Default**: Provider-specific default (see table below)
- **Required**: No
- **Description**: Specific model name/identifier to use
- **Format**: Provider-dependent string

**Default Models by Provider**:
| Provider | Default Model | Other Options |
|----------|--------------|---------------|
| `openai` | `gpt-4-turbo-preview` | `gpt-4o`, `gpt-4-0125-preview`, `gpt-3.5-turbo` |
| `anthropic` | `claude-3-sonnet-20240229` | `claude-3-opus-20240229`, `claude-3-haiku-20240307` |
| `groq` | `mixtral-8x7b-32768` | `llama3-70b-8192`, `gemma-7b-it` |
| `openrouter` | `openai/gpt-4-turbo-preview` | `anthropic/claude-3-opus`, `meta-llama/llama-3-70b` |
| `vllm` | `local-model` | Any model loaded in your vLLM server |

- **Example**:
  ```bash
  --provider openai --model gpt-4o
  --provider anthropic --model claude-3-opus-20240229
  --provider groq --model llama3-70b-8192
  --provider openrouter --model anthropic/claude-3-opus
  --provider vllm --model meta-llama/Llama-3.1-70B-Instruct
  ```

---

### Processing Control Parameters

#### `--max-traces`
- **Type**: `int`
- **Default**: `None` (process all traces)
- **Required**: No
- **Range**: 1 to ∞
- **Description**: Limit the number of traces to process from input file
- **Example**:
  ```bash
  --max-traces 10        # Process only first 10 traces
  --max-traces 100       # Process first 100 traces
  --max-traces 1         # Process only 1 trace (testing)
  ```
- **Use Cases**:
  - Testing/debugging: `--max-traces 1`
  - Small experiments: `--max-traces 10`
  - Cost control: `--max-traces 50`
  - Full dataset: omit parameter

#### `--concurrency`
- **Type**: `int`
- **Default**: `5`
- **Required**: No
- **Range**: 1 to 100 (practical limit)
- **Description**: Maximum number of traces to process concurrently
- **Example**:
  ```bash
  --concurrency 1        # Sequential processing (debugging)
  --concurrency 5        # Moderate concurrency (default)
  --concurrency 10       # High concurrency (fast providers)
  --concurrency 20       # Very high (Groq, vLLM)
  ```
- **Recommendations by Provider**:
  | Provider | Recommended Concurrency | Max Safe |
  |----------|------------------------|----------|
  | OpenAI | 3-5 | 10 |
  | Anthropic | 3-5 | 10 |
  | Groq | 10-20 | 50 |
  | OpenRouter | 5-10 | 20 |
  | vLLM | 5-20 | Depends on GPU |

- **Notes**: Higher values = faster but more API load and potential rate limits

---

### Checkpoint & Resume Parameters

#### `--checkpoint`
- **Type**: `str`
- **Default**: `.checkpoint.json`
- **Required**: No
- **Description**: Path to checkpoint file for tracking processed traces
- **Example**:
  ```bash
  --checkpoint .checkpoint.json              # Default
  --checkpoint /path/to/my_checkpoint.json   # Custom path
  --checkpoint checkpoints/exp_001.json      # Organized checkpoints
  ```
- **Checkpoint File Format**:
  ```json
  {
    "processed_trace_ids": [
      "a3f2e1d9c8b7a6f5e4d3c2b1a0",
      "b4g3f2e1d0c9b8a7f6e5d4c3b2"
    ],
    "last_updated": "2024-01-21T10:30:45"
  }
  ```

#### `--resume` / `--no-resume`
- **Type**: `bool` (flag)
- **Default**: `True` (resume enabled)
- **Required**: No
- **Description**: Whether to resume from checkpoint or start fresh
- **Example**:
  ```bash
  # Resume from previous run (default)
  python main.py --input traces.json --output dataset.jsonl
  python main.py --input traces.json --output dataset.jsonl --resume
  
  # Force fresh start (ignore checkpoint)
  python main.py --input traces.json --output dataset.jsonl --no-resume
  ```
- **Use Cases**:
  - `--resume` (default): Continue interrupted generation
  - `--no-resume`: Start new dataset from scratch

---

### LLM Generation Parameters

#### `--temperature`
- **Type**: `float`
- **Default**: `0.7`
- **Required**: No
- **Range**: 0.0 to 2.0
- **Description**: Sampling temperature controlling randomness
- **Example**:
  ```bash
  --temperature 0.0      # Deterministic (greedy)
  --temperature 0.5      # Low randomness (focused)
  --temperature 0.7      # Balanced (default)
  --temperature 1.0      # High randomness (creative)
  --temperature 1.5      # Very high randomness
  ```
- **Guidelines**:
  | Temperature | Behavior | Use Case |
  |-------------|----------|----------|
  | 0.0 - 0.3 | Deterministic, repetitive | Testing, consistency |
  | 0.4 - 0.7 | Balanced creativity | Production datasets |
  | 0.8 - 1.2 | Creative, diverse | Diverse reasoning styles |
  | 1.3 - 2.0 | Very random, risky | Experimental only |

#### `--max-tokens`
- **Type**: `int`
- **Default**: `8192`
- **Required**: No
- **Range**: 100 to 128000 (model-dependent)
- **Description**: Maximum tokens to generate per LLM request
- **Example**:
  ```bash
  --max-tokens 512       # Short responses
  --max-tokens 1024      # Medium responses
  --max-tokens 2048      # Long responses
  --max-tokens 4096      # Very long responses
  --max-tokens 8192      # Default / maximum for complex traces
  ```
- **Recommendations**:
  | Use Case | Recommended Value |
  |----------|------------------|
  | Simple rules | 512 - 1024 |
  | Standard traces | 2048 |
  | Complex nested rules | 4096 |
  | Very deep expressions | 8192 (default) |

- **Notes**: 
  - Higher values = more cost per request
  - Model limits vary (GPT-4: 128k, Claude-3: 200k)

---

### Output & Statistics Parameters

#### `--stats-file`
- **Type**: `str`
- **Default**: `None` (no stats saved)
- **Required**: No
- **Description**: Path to save generation statistics in JSON format
- **Example**:
  ```bash
  --stats-file stats.json
  --stats-file results/statistics_exp001.json
  --stats-file /path/to/stats/run_$(date +%Y%m%d).json
  ```
- **Output Format**:
  ```json
  {
    "total_examples": 127,
    "unique_rules": 18,
    "rules": {
      "add-vectorize-4": 42,
      "mul-vectorize-8": 31,
      "assoc-balan-add-1": 15
    },
    "providers": {
      "openai": 127
    },
    "avg_reasoning_length": 287.3
  }
  ```

---

### Observability Parameters

#### `--use-langfuse` / `--no-langfuse`
- **Type**: `bool` (flag)
- **Default**: `True` (enabled)
- **Required**: No
- **Description**: Enable/disable Langfuse observability tracing
- **Example**:
  ```bash
  # Enable Langfuse (default)
  python main.py --input traces.json --use-langfuse
  
  # Disable Langfuse
  python main.py --input traces.json --no-langfuse
  ```
- **Benefits of Langfuse**:
  - Real-time monitoring of LLM calls
  - Cost tracking per trace/step
  - Latency analysis
  - Error debugging
  - Quality metrics visualization
- **Requirements**: 
  - `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in environment
  - Network access to Langfuse host

---

## 2. Environment Variables Reference

### LLM Provider API Keys

#### `OPENAI_API_KEY`
- **Required for**: OpenAI provider
- **Format**: `sk-...` (starts with sk-)
- **How to get**: https://platform.openai.com/api-keys
- **Example**:
  ```bash
  export OPENAI_API_KEY=sk-proj-abc123...
  ```
- **In .env file**:
  ```
  OPENAI_API_KEY=sk-proj-abc123...
  ```

#### `ANTHROPIC_API_KEY`
- **Required for**: Anthropic provider
- **Format**: `sk-ant-...` (starts with sk-ant-)
- **How to get**: https://console.anthropic.com/settings/keys
- **Example**:
  ```bash
  export ANTHROPIC_API_KEY=sk-ant-api03-xyz789...
  ```

#### `GROQ_API_KEY`
- **Required for**: Groq provider
- **Format**: `gsk_...` (starts with gsk_)
- **How to get**: https://console.groq.com/keys
- **Example**:
  ```bash
  export GROQ_API_KEY=gsk_abc123xyz789...
  ```

#### `OPENROUTER_API_KEY`
- **Required for**: OpenRouter provider
- **Format**: `sk-or-...` (starts with sk-or-)
- **How to get**: https://openrouter.ai/keys
- **Example**:
  ```bash
  export OPENROUTER_API_KEY=sk-or-v1-abc123...
  ```

#### `VLLM_BASE_URL`
- **Required for**: vLLM provider
- **Format**: URL string
- **Default**: `http://localhost:8000/v1`
- **Example**:
  ```bash
  export VLLM_BASE_URL=http://localhost:8000/v1
  export VLLM_BASE_URL=http://192.168.1.100:8000/v1
  ```

---

### Langfuse Observability

#### `LANGFUSE_PUBLIC_KEY`
- **Required for**: Langfuse tracing
- **Format**: `pk-lf-...`
- **How to get**: https://cloud.langfuse.com/settings
- **Example**:
  ```bash
  export LANGFUSE_PUBLIC_KEY=pk-lf-abc123...
  ```

#### `LANGFUSE_SECRET_KEY`
- **Required for**: Langfuse tracing
- **Format**: `sk-lf-...`
- **Example**:
  ```bash
  export LANGFUSE_SECRET_KEY=sk-lf-xyz789...
  ```

#### `LANGFUSE_HOST`
- **Required for**: Custom Langfuse host (optional)
- **Default**: `https://cloud.langfuse.com`
- **Format**: URL string
- **Example**:
  ```bash
  export LANGFUSE_HOST=https://cloud.langfuse.com
  export LANGFUSE_HOST=https://langfuse.yourdomain.com
  ```

---

### Complete .env File Template

```bash
# =============================================================================
# LLM Provider API Keys (configure at least one)
# =============================================================================

# OpenAI (GPT-4, GPT-3.5)
OPENAI_API_KEY=sk-proj-your-key-here

# Anthropic (Claude 3)
ANTHROPIC_API_KEY=sk-ant-your-key-here

# Groq (Fast inference)
GROQ_API_KEY=gsk_your-key-here

# OpenRouter (Multi-model access)
OPENROUTER_API_KEY=sk-or-your-key-here

# vLLM (Self-hosted)
VLLM_BASE_URL=http://localhost:8000/v1

# =============================================================================
# Langfuse Observability (optional but recommended)
# =============================================================================

LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key
LANGFUSE_SECRET_KEY=sk-lf-your-secret-key
LANGFUSE_HOST=https://cloud.langfuse.com

# =============================================================================
# Optional: Logging Configuration
# =============================================================================

# LOG_LEVEL=DEBUG    # Uncomment for detailed logs
# LOG_LEVEL=INFO     # Default
# LOG_LEVEL=WARNING  # Minimal logs
```

---

## 3. Configuration File Options

Currently, all configuration is done via command-line arguments and environment variables. For programmatic usage, you can also configure via Python:

### Python API Configuration

```python
from dataset_builder import DatasetBuilder
from llm_providers import ProviderConfig

# Create builder with all options
builder = DatasetBuilder(
    # Provider settings
    provider="openai",
    model="gpt-4-turbo-preview",
    api_key="sk-...",  # Optional, reads from env if not provided
    base_url=None,      # Optional, for custom endpoints
    
    # Generation settings
    temperature=0.7,
    max_tokens=2048,
    
    # Processing settings
    max_concurrency=5,
    
    # Checkpoint settings
    checkpoint_path=".checkpoint.json",
    
    # Observability
    use_langfuse=True,
    
    # Additional LLM kwargs
    top_p=0.9,
    frequency_penalty=0.0,
    presence_penalty=0.0,
)

# Build dataset
await builder.build_dataset(
    input_file="traces.json",
    output_file="dataset.jsonl",
    max_traces=None,
    resume=True
)
```

---

## 4. Complete Usage Examples

### Example 1: Quick Test Run (1 trace, debugging)

```bash
python main.py \
  --input ../egraphs/traces.json \
  --output test_output.jsonl \
  --provider openai \
  --model gpt-3.5-turbo \
  --max-traces 1 \
  --concurrency 1 \
  --temperature 0.5 \
  --max-tokens 1024 \
  --no-resume \
  --no-langfuse \
  --stats-file test_stats.json
```

**Purpose**: Test the system with minimal cost and time

---

### Example 2: Small Experiment (10 traces, OpenAI GPT-4)

```bash
python main.py \
  --input ../egraphs/traces.json \
  --output experiment_gpt4.jsonl \
  --provider openai \
  --model gpt-4-turbo-preview \
  --max-traces 10 \
  --concurrency 3 \
  --temperature 0.7 \
  --max-tokens 2048 \
  --checkpoint exp_gpt4.checkpoint.json \
  --stats-file exp_gpt4_stats.json \
  --use-langfuse
```

**Purpose**: Generate high-quality examples with GPT-4

---

### Example 3: High-Throughput Production (Groq, 100 traces)

```bash
python main.py \
  --input ../egraphs/large_traces.json \
  --output production_groq.jsonl \
  --provider groq \
  --model mixtral-8x7b-32768 \
  --max-traces 100 \
  --concurrency 20 \
  --temperature 0.7 \
  --max-tokens 2048 \
  --checkpoint production.checkpoint.json \
  --resume \
  --stats-file production_stats.json \
  --use-langfuse
```

**Purpose**: Fast, cost-effective production dataset

---

### Example 4: Diverse Dataset (Multiple temperatures)

```bash
# Run 1: Conservative
python main.py \
  --input traces.json \
  --output diverse_dataset.jsonl \
  --provider openai \
  --temperature 0.3 \
  --max-traces 30 \
  --checkpoint diverse.checkpoint.json

# Run 2: Balanced (continue same file)
python main.py \
  --input traces.json \
  --output diverse_dataset.jsonl \
  --provider openai \
  --temperature 0.7 \
  --max-traces 60 \
  --checkpoint diverse.checkpoint.json \
  --resume

# Run 3: Creative (continue same file)
python main.py \
  --input traces.json \
  --output diverse_dataset.jsonl \
  --provider openai \
  --temperature 1.0 \
  --max-traces 90 \
  --checkpoint diverse.checkpoint.json \
  --resume
```

**Purpose**: Create dataset with diverse reasoning styles

---

### Example 5: Multi-Provider Comparison

```bash
# OpenAI
python main.py \
  --input traces.json \
  --output comparison_openai.jsonl \
  --provider openai \
  --model gpt-4-turbo-preview \
  --max-traces 20 \
  --stats-file stats_openai.json

# Anthropic
python main.py \
  --input traces.json \
  --output comparison_anthropic.jsonl \
  --provider anthropic \
  --model claude-3-sonnet-20240229 \
  --max-traces 20 \
  --stats-file stats_anthropic.json

# Groq
python main.py \
  --input traces.json \
  --output comparison_groq.jsonl \
  --provider groq \
  --model mixtral-8x7b-32768 \
  --max-traces 20 \
  --stats-file stats_groq.json
```

**Purpose**: Compare quality across providers

---

### Example 6: Resume After Interruption

```bash
# Start long run
python main.py \
  --input large_traces.json \
  --output big_dataset.jsonl \
  --provider groq \
  --max-traces 500 \
  --concurrency 15 \
  --checkpoint big_run.checkpoint.json

# ... process interrupted at trace 237 ...

# Resume automatically
python main.py \
  --input large_traces.json \
  --output big_dataset.jsonl \
  --provider groq \
  --max-traces 500 \
  --concurrency 15 \
  --checkpoint big_run.checkpoint.json \
  --resume

# Continues from trace 238
```

**Purpose**: Recover from crashes or interruptions

---

### Example 7: Local vLLM Server

```bash
# Terminal 1: Start vLLM server
vllm serve meta-llama/Llama-3.1-70B-Instruct \
  --port 8000 \
  --tensor-parallel-size 4

# Terminal 2: Run generation
python main.py \
  --input traces.json \
  --output vllm_dataset.jsonl \
  --provider vllm \
  --model meta-llama/Llama-3.1-70B-Instruct \
  --max-traces 50 \
  --concurrency 10 \
  --temperature 0.7 \
  --max-tokens 3072 \
  --no-langfuse
```

**Purpose**: Use self-hosted model for privacy/control

---

### Example 8: Batch Processing Script

```bash
#!/bin/bash
# process_batches.sh

INPUT_FILE="../egraphs/all_traces.json"
OUTPUT_DIR="./batches"
BATCH_SIZE=50

for i in {0..10}; do
  START=$((i * BATCH_SIZE))
  END=$(((i + 1) * BATCH_SIZE))
  
  echo "Processing batch $i (traces $START-$END)"
  
  python main.py \
    --input "$INPUT_FILE" \
    --output "$OUTPUT_DIR/batch_${i}.jsonl" \
    --provider groq \
    --max-traces $END \
    --concurrency 20 \
    --checkpoint "$OUTPUT_DIR/batch_${i}.checkpoint.json" \
    --stats-file "$OUTPUT_DIR/batch_${i}_stats.json"
    
  echo "Batch $i complete"
done

# Combine all batches
cat $OUTPUT_DIR/batch_*.jsonl > $OUTPUT_DIR/combined_dataset.jsonl
echo "All batches combined!"
```

**Purpose**: Process very large datasets in manageable chunks

---

## 5. Parameter Combinations & Best Practices

### For Different Use Cases

#### Testing & Debugging
```bash
--max-traces 1
--concurrency 1
--temperature 0.5
--no-resume
--no-langfuse
```

#### Small Experiments (10-50 traces)
```bash
--max-traces 50
--concurrency 3-5
--temperature 0.7
--use-langfuse
--stats-file experiment_stats.json
```

#### Production Datasets (100-1000 traces)
```bash
--concurrency 10-20
--temperature 0.7
--checkpoint production.checkpoint.json
--resume
--use-langfuse
--stats-file production_stats.json
```

#### High Quality (GPT-4 / Claude Opus)
```bash
--provider openai --model gpt-4-turbo-preview
--concurrency 3
--temperature 0.6
--max-tokens 4096
```

#### High Speed (Groq)
```bash
--provider groq --model mixtral-8x7b-32768
--concurrency 20
--temperature 0.7
--max-tokens 2048
```

#### Cost Optimization
```bash
--provider groq  # Cheapest
--max-tokens 1024  # Limit token usage
--temperature 0.5  # More focused outputs
```

---

## 6. Provider-Specific Settings

### OpenAI Best Practices

```bash
python main.py \
  --provider openai \
  --model gpt-4-turbo-preview \
  --concurrency 5 \
  --temperature 0.7 \
  --max-tokens 2048
```

**Cost**: $0.01/1K input tokens, $0.03/1K output tokens
**Speed**: ~5-10 seconds per trace step
**Quality**: Excellent

### Anthropic Claude Best Practices

```bash
python main.py \
  --provider anthropic \
  --model claude-3-sonnet-20240229 \
  --concurrency 5 \
  --temperature 0.7 \
  --max-tokens 2048
```

**Cost**: $0.003/1K input tokens, $0.015/1K output tokens
**Speed**: ~5-10 seconds per trace step
**Quality**: Excellent, good reasoning

### Groq Best Practices

```bash
python main.py \
  --provider groq \
  --model mixtral-8x7b-32768 \
  --concurrency 20 \
  --temperature 0.7 \
  --max-tokens 2048
```

**Cost**: Free (or very cheap)
**Speed**: <1 second per trace step
**Quality**: Good for structured tasks

### vLLM Best Practices

```bash
python main.py \
  --provider vllm \
  --model meta-llama/Llama-3.1-70B-Instruct \
  --concurrency 10 \
  --temperature 0.8 \
  --max-tokens 3072
```

**Cost**: Infrastructure only
**Speed**: Depends on GPU
**Quality**: Depends on model

---

## 7. Performance Tuning Guide

### Maximizing Throughput

1. **Use Groq** for fastest generation
2. **Increase concurrency**: `--concurrency 20`
3. **Reduce token limit**: `--max-tokens 1024`
4. **Disable Langfuse**: `--no-langfuse` (if not needed)

### Maximizing Quality

1. **Use GPT-4 or Claude Opus**
2. **Lower temperature**: `--temperature 0.5-0.7`
3. **Increase tokens**: `--max-tokens 4096`
4. **Lower concurrency**: `--concurrency 3` (more stable)

### Balancing Cost & Quality

1. **Use Groq or Claude Sonnet**
2. **Moderate concurrency**: `--concurrency 10`
3. **Standard tokens**: `--max-tokens 2048`
4. **Enable checkpointing**: `--checkpoint` + `--resume`

### Monitoring & Debugging

1. **Enable Langfuse**: `--use-langfuse`
2. **Save statistics**: `--stats-file stats.json`
3. **Test small first**: `--max-traces 5`
4. **Check quality scores** in output JSONL

---

## Quick Reference Card

```bash
# Minimal command
python main.py --input traces.json

# Production command
python main.py \
  --input traces.json \
  --output dataset.jsonl \
  --provider groq \
  --concurrency 20 \
  --checkpoint prod.checkpoint.json \
  --stats-file stats.json

# All parameters
python main.py \
  --input <path> \
  --output <path> \
  --max-traces <int> \
  --provider <openai|anthropic|groq|openrouter|vllm> \
  --model <string> \
  --concurrency <int> \
  --checkpoint <path> \
  --resume | --no-resume \
  --temperature <float> \
  --max-tokens <int> \
  --stats-file <path> \
  --use-langfuse | --no-langfuse
```

---

**End of Usage Guide**
