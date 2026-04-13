# FHE Optimization Chain-of-Thought Dataset Generator

Enterprise-grade asynchronous dataset builder for generating Chain-of-Thought (CoT) reasoning traces that explain FHE (Fully Homomorphic Encryption) expression optimization decisions.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Command-Line Arguments](#command-line-arguments)
  - [Environment Variables](#environment-variables)
  - [Examples](#examples)
- [LLM Providers](#llm-providers)
- [Input Format](#input-format)
- [Output Format](#output-format)
- [Quality Metrics](#quality-metrics)
- [Advanced Features](#advanced-features)
- [Troubleshooting](#troubleshooting)
- [Architecture](#architecture)

---

## 🎯 Overview

This tool processes optimization traces from the FHE egraph optimizer and generates high-quality training data with step-by-step reasoning explanations. It uses Large Language Models (LLMs) to simulate the decision-making process of the optimization engine, creating datasets suitable for training reasoning models.

**What it does:**
1. Reads optimization traces (JSON format with transformation steps)
2. For each optimization step, generates detailed CoT reasoning explaining:
   - Node identification and structure analysis
   - Pattern matching against optimization rules
   - Condition evaluation (preconditions, type checks)
   - Rule application and transformation logic
   - Final decision (target node, rule name, direction)
3. Validates generated reasoning for quality and correctness
4. Outputs structured training examples in JSONL format

---

## ✨ Features

- **🚀 Async Processing**: High-performance concurrent trace processing
- **🔄 Checkpointing**: Resume from interruptions without data loss
- **📊 Quality Validation**: Automatic assessment of reasoning quality
- **🔍 Multiple LLM Providers**: OpenAI, Anthropic, Groq, OpenRouter, vLLM
- **📈 Langfuse Integration**: Optional observability and tracing
- **⚡ Rate Limiting**: Automatic retry with exponential backoff
- **🎯 Rule Registry**: Dynamic rule detection based on expression structure
- **✅ Schema Validation**: Pydantic-based input/output validation

---

## 📦 Installation

### Prerequisites

- Python 3.8+
- pip or conda

### Install Dependencies

```bash
cd data_generation
pip install -r requirements.txt
```

### Requirements

```
langchain>=0.1.0
langchain-core>=0.1.0
langchain-openai>=0.0.5
langchain-anthropic>=0.1.0
langchain-groq>=0.0.1
tqdm>=4.65.0
pydantic>=2.0.0
aiofiles>=23.0.0
backoff>=2.2.0
python-dotenv>=1.0.0
langfuse>=2.0.0
```

---

## 🚀 Quick Start

### 1. Set Up Environment Variables

Create a `.env` file in the `data_generation` directory:

```bash
# LLM Provider API Keys (choose at least one)
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GROQ_API_KEY=gsk_...
OPENROUTER_API_KEY=sk-or-...

# Optional: Langfuse Observability
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com

# Optional: vLLM Local Server
VLLM_BASE_URL=http://localhost:8000/v1
```

### 2. Run Basic Generation

```bash
python main.py \
  --input ../egraphs/optimization_traces.json \
  --output cot_dataset.jsonl \
  --provider openai \
  --max-traces 10
```

### 3. Check Output

```bash
# View generated examples
head -n 1 cot_dataset.jsonl | jq .

# Count total examples
wc -l cot_dataset.jsonl
```

---

## ⚙️ Configuration

### Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--input` | `str` | **Required** | Path to input JSON file with optimization traces |
| `--output` | `str` | `cot_dataset.jsonl` | Path to output JSONL file |
| `--max-traces` | `int` | `None` | Maximum number of traces to process (useful for testing) |
| `--provider` | `str` | `openai` | LLM provider: `openai`, `anthropic`, `groq`, `openrouter`, `vllm` |
| `--model` | `str` | Provider default | Model name (provider-specific) |
| `--concurrency` | `int` | `5` | Maximum concurrent trace processing tasks |
| `--checkpoint` | `str` | `.checkpoint.json` | Path to checkpoint file for resume capability |
| `--resume` / `--no-resume` | `bool` | `True` | Resume from checkpoint (enabled by default) |
| `--temperature` | `float` | `0.7` | Sampling temperature (0.0-2.0) |
| `--max-tokens` | `int` | `8192` | Maximum tokens to generate per request |
| `--stats-file` | `str` | `None` | Path to save generation statistics (JSON) |
| `--use-langfuse` / `--no-langfuse` | `bool` | `True` | Enable/disable Langfuse tracing |

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | For OpenAI | OpenAI API key |
| `ANTHROPIC_API_KEY` | For Anthropic | Anthropic API key |
| `GROQ_API_KEY` | For Groq | Groq API key |
| `OPENROUTER_API_KEY` | For OpenRouter | OpenRouter API key |
| `VLLM_BASE_URL` | For vLLM | Base URL for local vLLM server |
| `LANGFUSE_PUBLIC_KEY` | Optional | Langfuse public key for observability |
| `LANGFUSE_SECRET_KEY` | Optional | Langfuse secret key |
| `LANGFUSE_HOST` | Optional | Langfuse host URL (default: cloud.langfuse.com) |

---

## 📖 Usage

### Basic Examples

#### Example 1: Process 5 traces with OpenAI

```bash
python main.py \
  --input ../egraphs/traces.json \
  --output openai_dataset.jsonl \
  --provider openai \
  --model gpt-4-turbo-preview \
  --max-traces 5 \
  --temperature 0.7
```

#### Example 2: Use Groq for fast generation

```bash
python main.py \
  --input ../egraphs/traces.json \
  --output groq_dataset.jsonl \
  --provider groq \
  --model mixtral-8x7b-32768 \
  --concurrency 10 \
  --max-traces 20
```

#### Example 3: Use Anthropic Claude with custom settings

```bash
python main.py \
  --input ../egraphs/traces.json \
  --output claude_dataset.jsonl \
  --provider anthropic \
  --model claude-3-sonnet-20240229 \
  --temperature 0.5 \
  --max-tokens 4096 \
  --concurrency 3
```

#### Example 4: Local vLLM server

```bash
# First, start vLLM server:
# vllm serve meta-llama/Llama-3.1-70B-Instruct --port 8000

python main.py \
  --input ../egraphs/traces.json \
  --output vllm_dataset.jsonl \
  --provider vllm \
  --model meta-llama/Llama-3.1-70B-Instruct \
  --concurrency 2
```

#### Example 5: Resume interrupted generation

```bash
# Start generation
python main.py --input traces.json --output dataset.jsonl --max-traces 100

# If interrupted, resume automatically:
python main.py --input traces.json --output dataset.jsonl --max-traces 100 --resume

# Force fresh start (ignore checkpoint):
python main.py --input traces.json --output dataset.jsonl --max-traces 100 --no-resume
```

#### Example 6: Save statistics

```bash
python main.py \
  --input ../egraphs/traces.json \
  --output dataset.jsonl \
  --stats-file stats.json \
  --max-traces 50

# View statistics
cat stats.json | jq .
```

#### Example 7: Disable Langfuse tracing

```bash
python main.py \
  --input ../egraphs/traces.json \
  --output dataset.jsonl \
  --no-langfuse
```

### Advanced Examples

#### Example 8: High-throughput production run

```bash
python main.py \
  --input ../egraphs/large_traces.json \
  --output production_dataset.jsonl \
  --provider groq \
  --model mixtral-8x7b-32768 \
  --concurrency 20 \
  --checkpoint production.checkpoint.json \
  --stats-file production_stats.json \
  --temperature 0.7 \
  --max-tokens 2048 \
  --use-langfuse
```

#### Example 9: Testing with small sample

```bash
python main.py \
  --input ../egraphs/traces.json \
  --output test_dataset.jsonl \
  --provider openai \
  --max-traces 3 \
  --concurrency 1 \
  --temperature 0.5 \
  --no-langfuse
```

#### Example 10: Using OpenRouter with specific model

```bash
python main.py \
  --input ../egraphs/traces.json \
  --output openrouter_dataset.jsonl \
  --provider openrouter \
  --model anthropic/claude-3-opus \
  --concurrency 5
```

---

## 🤖 LLM Providers

### Supported Providers

#### 1. **OpenAI** (Default)

```bash
# Set environment variable
export OPENAI_API_KEY=sk-...

# Use in command
python main.py --provider openai --model gpt-4-turbo-preview ...
```

**Default Model**: `gpt-4-turbo-preview`

**Available Models**:
- `gpt-4-turbo-preview`
- `gpt-4-0125-preview`
- `gpt-3.5-turbo`
- `gpt-4o`

#### 2. **Anthropic**

```bash
export ANTHROPIC_API_KEY=sk-ant-...

python main.py --provider anthropic --model claude-3-sonnet-20240229 ...
```

**Default Model**: `claude-3-sonnet-20240229`

**Available Models**:
- `claude-3-opus-20240229`
- `claude-3-sonnet-20240229`
- `claude-3-haiku-20240307`

#### 3. **Groq** (Fast & Affordable)

```bash
export GROQ_API_KEY=gsk_...

python main.py --provider groq --model mixtral-8x7b-32768 ...
```

**Default Model**: `mixtral-8x7b-32768`

**Available Models**:
- `mixtral-8x7b-32768`
- `llama3-70b-8192`
- `gemma-7b-it`

#### 4. **OpenRouter** (Access to multiple models)

```bash
export OPENROUTER_API_KEY=sk-or-...

python main.py --provider openrouter --model openai/gpt-4-turbo-preview ...
```

**Default Model**: `openai/gpt-4-turbo-preview`

**Model Format**: `provider/model-name` (e.g., `anthropic/claude-3-opus`)

#### 5. **vLLM** (Local/Self-hosted)

```bash
# Start vLLM server first:
vllm serve meta-llama/Llama-3.1-70B-Instruct --port 8000

export VLLM_BASE_URL=http://localhost:8000/v1

python main.py --provider vllm --model meta-llama/Llama-3.1-70B-Instruct ...
```

**Default URL**: `http://localhost:8000/v1`

---

## 📥 Input Format

### Expected JSON Structure

The input file should contain optimization traces in the following format:

```json
[
  {
    "id": "trace_001",
    "original_expression": "(+ x1_0 x2_0)",
    "expression": "(+ x1_0 x2_0)",
    "vector_width": 4,
    "ruleset_start": 0,
    "trace": [
      {
        "rule": "add-vectorize-4",
        "type": "forward",
        "path": [0, 1, 2],
        "target_id": 42,
        "local_before": "(Vec (+ x1_0 x2_0) (+ x1_1 x2_1) (+ x1_2 x2_2) (+ x1_3 x2_3))",
        "local_after": "(VecAdd (Vec x1_0 x1_1 x1_2 x1_3) (Vec x2_0 x2_1 x2_2 x2_3))",
        "whole_before": "... full expression ...",
        "whole_before_ids": "... expression with node IDs ...",
        "whole_after": "... transformed expression ...",
        "whole_after_ids": "... transformed expression with IDs ..."
      }
    ]
  }
]
```

### Field Descriptions

- **`id`** (optional): Unique identifier for the trace
- **`original_expression`**: The original unoptimized expression
- **`expression`**: Starting expression for this trace
- **`vector_width`**: Vector width used in optimization (e.g., 4, 8, 16)
- **`ruleset_start`**: Starting ruleset index
- **`trace`**: Array of optimization steps
  - **`rule`**: Name of the optimization rule applied
  - **`type`**: Direction (`"forward"` or `"backward"`)
  - **`path`**: Path to the target node in the expression tree
  - **`target_id`**: ID of the node being transformed
  - **`local_before`**: Local expression before transformation
  - **`local_after`**: Local expression after transformation
  - **`whole_before`**: Complete expression before transformation
  - **`whole_before_ids`**: Complete expression with node IDs
  - **`whole_after`**: Complete expression after transformation
  - **`whole_after_ids`**: Complete expression with IDs after transformation

---

## 📤 Output Format

### JSONL Structure

Each line in the output file is a JSON object representing one training example:

```json
{
  "input": "(VecAdd:42 (Vec:41 x1_0:1 x1_1:2) (Vec:40 x2_0:3 x2_1:4))",
  "output": {
    "reasoning": "<think>\n1. Node Identification:\n   - Root: VecAdd at ID 42\n   - Children: Vec at 41, Vec at 40\n   ...\n</think>",
    "prediction": {
      "target_id": 42,
      "rule": "add-vectorize-4",
      "direction": "forward"
    }
  },
  "metadata": {
    "vector_width": 4,
    "path": [0, 1, 2],
    "provider": "openai",
    "model": "gpt-4-turbo-preview",
    "rule_type": "vectorization"
  },
  "quality": {
    "overall_score": 0.85,
    "has_think_tags": true,
    "has_node_identification": true,
    "has_pattern_matching": true,
    "has_condition_evaluation": true,
    "has_rule_application": true,
    "has_decision_section": true,
    "reasoning_length": 342,
    "extracted_target_id": 42,
    "extracted_rule": "add-vectorize-4",
    "extracted_direction": "forward",
    "decision_matches_ground_truth": true,
    "rule_name_valid": true,
    "node_ids_valid": true,
    "issues": []
  }
}
```

### Field Descriptions

- **`input`**: The expression with node IDs to be optimized
- **`output.reasoning`**: Generated CoT reasoning in `<think>` tags
- **`output.prediction`**: The optimization decision
- **`metadata`**: Context about the optimization
- **`quality`**: Quality assessment metrics (see below)

---

## 📊 Quality Metrics

The system automatically validates each generated reasoning example and computes a quality score (0.0 - 1.0).

### Quality Score Components

**Overall Score Calculation**:
```
Score = 0.30 × Structural + 0.40 × Decision + 0.20 × Reference + 0.10 × Length
```

### Structural Checks (30%)

- ✅ **has_think_tags**: Contains `<think>` and `</think>` tags
- ✅ **has_node_identification**: Identifies node types and IDs
- ✅ **has_pattern_matching**: Matches against optimization rules
- ✅ **has_condition_evaluation**: Evaluates rule preconditions
- ✅ **has_rule_application**: Describes the transformation
- ✅ **has_decision_section**: States final decision

### Decision Match (40%)

- ✅ **extracted_target_id**: Matches ground truth target
- ✅ **extracted_rule**: Matches ground truth rule name
- ✅ **extracted_direction**: Matches ground truth direction
- ✅ **decision_matches_ground_truth**: All three match

### Reference Validity (20%)

- ✅ **rule_name_valid**: Rule name follows known patterns
- ✅ **node_ids_valid**: Referenced node IDs exist in expression

### Length (10%)

- ✅ **reasoning_length**: Minimum 200 characters for full score

### Issues List

Low-quality examples include an `issues` array with specific problems:
```json
"issues": [
  "Missing condition evaluation section",
  "Target mismatch: extracted=42, expected=43",
  "Invalid node ID references: {99} not in expression IDs: {1,2,3,42}"
]
```

---

## 🔧 Advanced Features

### Checkpointing & Resume

The system automatically saves progress to a checkpoint file (`.checkpoint.json` by default):

```json
{
  "processed_trace_ids": [
    "a3f2e1d9c8b7a6f5e4d3c2b1a0",
    "b4g3f2e1d0c9b8a7f6e5d4c3b2"
  ],
  "last_updated": "2024-01-21T10:30:45"
}
```

**Benefits**:
- Resume after crashes or interruptions
- Avoid reprocessing completed traces
- Track progress across sessions

**Usage**:
```bash
# Automatic resume (default)
python main.py --input traces.json --output dataset.jsonl

# Force fresh start
python main.py --input traces.json --output dataset.jsonl --no-resume

# Custom checkpoint file
python main.py --input traces.json --output dataset.jsonl --checkpoint my_checkpoint.json
```

### Langfuse Observability

Langfuse integration provides:
- 📊 Real-time monitoring of LLM calls
- 🔍 Trace inspection and debugging
- 💰 Cost tracking
- ⚡ Latency analysis

**Setup**:
```bash
# Add to .env
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

**View traces**: https://cloud.langfuse.com

### Statistics Generation

Generate comprehensive statistics about your dataset:

```bash
python main.py \
  --input traces.json \
  --output dataset.jsonl \
  --stats-file stats.json
```

**Example stats.json**:
```json
{
  "total_examples": 127,
  "unique_rules": 18,
  "rules": {
    "add-vectorize-4": 42,
    "mul-vectorize-8": 31,
    "assoc-balan-add-1": 15,
    ...
  },
  "providers": {
    "openai": 127
  },
  "avg_reasoning_length": 287.3
}
```

### Concurrent Processing

Control concurrency for optimal performance:

```bash
# Conservative (3 concurrent traces)
python main.py --concurrency 3 ...

# Aggressive (20 concurrent traces) - for fast providers like Groq
python main.py --concurrency 20 --provider groq ...

# Sequential (1 at a time) - for debugging
python main.py --concurrency 1 ...
```

**Recommendations**:
- OpenAI: 3-5
- Anthropic: 3-5
- Groq: 10-20
- vLLM: Depends on GPU capacity

---

## 🔍 Troubleshooting

### Common Issues

#### 1. **API Key Errors**

```
Error: API key not found
```

**Solution**:
```bash
# Check .env file exists
ls -la .env

# Verify variable name matches provider
cat .env | grep API_KEY

# Load environment manually
export OPENAI_API_KEY=sk-...
```

#### 2. **Rate Limiting**

```
Error: Rate limit exceeded
```

**Solution**:
- Reduce `--concurrency` (e.g., `--concurrency 2`)
- The system has automatic retry with exponential backoff
- Use Groq for higher rate limits

#### 3. **Checkpoint Conflicts**

```
Error: Checkpoint format invalid
```

**Solution**:
```bash
# Delete corrupted checkpoint
rm .checkpoint.json

# Start fresh
python main.py --no-resume ...
```

#### 4. **Memory Issues**

```
Error: Out of memory
```

**Solution**:
- Process in batches using `--max-traces`
- Reduce `--concurrency`
- Use smaller models

#### 5. **Langfuse Connection Issues**

```
Warning: Failed to initialize Langfuse
```

**Solution**:
- Disable if not needed: `--no-langfuse`
- Check credentials in `.env`
- Verify network connectivity to Langfuse host

#### 6. **Invalid Input Format**

```
Error: Invalid trace format
```

**Solution**:
- Validate JSON structure
- Ensure required fields exist (`expression`, `vector_width`, `trace`)
- Check trace step format

---

## 🏗️ Architecture

### System Components

```
┌─────────────────────────────────────────────────────┐
│                     main.py                         │
│         (CLI argument parsing & orchestration)      │
└───────────────────┬─────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────┐
│               DatasetBuilder                        │
│  - Async trace processing with semaphore           │
│  - Checkpointing & resume logic                    │
│  - Langfuse root span management                   │
│  - Statistics generation                           │
└───────────────────┬─────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────┐
│              LLMCoTGenerator                        │
│  - Prompt construction                             │
│  - LLM invocation with retry                       │
└───────────────────┬─────────────────────────────────┘
                    │
        ┌───────────┴──────────┬─────────────┐
        ▼                      ▼             ▼
┌──────────────┐      ┌──────────────┐  ┌─────────────┐
│  Validators  │      │  Schemas    │
│              │      │  (Pydantic) │
│ - Structural │      │             │
│ - Decision   │      │ - Input     │
│ - Reference  │      │ - Output    │
└──────────────┘      └─────────────┘
        │                      │
        └──────────────────────┴─────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │ LLMProviderFactory│
                    │                  │
                    │ - OpenAI         │
                    │ - Anthropic      │
                    │ - Groq           │
                    │ - OpenRouter     │
                    │ - vLLM           │
                    └──────────────────┘
```

### File Structure

```
data_generation/
├── main.py                 # CLI entry point
├── dataset_builder.py      # Async dataset builder with checkpointing
├── cot_generator_rationalization.py  # Rationalization-based reasoning generator
├── cot_generator_rejection.py        # Rejection sampling reasoning generator
├── llm_providers.py        # Multi-provider LLM factory
├── validators.py           # Quality validation logic
├── schemas.py              # Pydantic data models
├── logger.py               # Logging configuration
├── requirements.txt        # Python dependencies
├── .env                    # Environment variables (API keys)
├── example.py              # Usage example
└── README.md               # This file
```

### Data Flow

1. **Input** → JSON traces loaded from file
2. **Validation** → Pydantic schema validation
3. **Prompt Construction** → Prompt based on system context rules
4. **LLM Generation** → Reasoning generated via selected provider
5. **Quality Validation** → Structural, decision, and reference checks
6. **Checkpoint** → Progress saved to checkpoint file
7. **Output** → Training example written to JSONL

---

## 📚 Additional Resources

### Related Files

- **Main Project README**: `../README.md`
- **Egraph Rules**: `../egraphs/src/rules.rs`
- **Example Traces**: `../egraphs/optimization_traces.json`

### Key Concepts

- **FHE Optimization**: Transforming expressions for efficient homomorphic encryption
- **Vectorization**: Converting scalar operations to SIMD vector operations
- **E-graph**: Equality saturation graph for term rewriting
- **Chain-of-Thought**: Step-by-step reasoning for model training

### Example Input Files

Check the `../egraphs/` directory for example trace files:
- `first_197_output_test_new_format.json` - Sample traces with IDs
- `optimization_traces.json` - Production traces

---

## 🤝 Contributing

To extend this system:

1. **Add new providers**: Edit `llm_providers.py`
2. **Add validation rules**: Edit `validators.py`
3. **Modify prompts**: Edit `cot_generator_rationalization.py` or `cot_generator_rejection.py`
4. **Add rules**: Update `prompts/common.py` and keep it aligned with `egraphs/src/rules.rs`

---

## 📝 License

See the main project LICENSE file.

---

## 🆘 Support

For issues or questions:
1. Check this README
2. Review example files
3. Enable debug logging: Set `LOG_LEVEL=DEBUG` in `.env`
4. Check Langfuse traces for debugging

---

**Happy Dataset Generation! 🚀**
