# PyTRS - Python Term Rewriting System

A Python-based term rewriting system with FHE (Fully Homomorphic Encryption) optimization capabilities and AI-powered agent tools.

## Overview

PyTRS is a flexible term rewriting system that enables:
- **Expression parsing and manipulation** using S-expressions
- **Rule-based transformations** for algebraic optimization
- **FHE optimization** to reduce multiplicative depth and enable vectorization
- **AI-powered agents** for automated optimization workflows
- **Validation and testing** of rewrite rules

## Features

### Core Components
- **Expression System** (`expr.py`) - Lightweight algebraic AST with structural validation
- **Parser** (`parser.py`) - S-expression parsing for mathematical expressions
- **Pattern Matching** (`pattern.py`) - Flexible pattern matching for rewrite rules
- **Rewrite Engine** (`engine.py`) - Apply rules iteratively until fixpoint
- **Rule Management** (`rules.py`) - Load and manage transformation rules

### FHE Optimization
- **Multiplicative Depth Reduction** - Critical for FHE performance
- **Vectorization** - Convert scalar operations to vector operations
- **Common Term Factoring** - Algebraic simplifications

### AI Agent Tools
- **LangChain Integration** - AI agents for automated optimization
- **Multiple LLM Support** - OpenAI, Groq, Ollama compatibility
- **Colab Support** - Ready-to-use Google Colab notebooks

## Installation

### Basic Installation
```bash
git clone <repository-url>
cd pytrs
pip install -r requirements.txt
```

### Development Installation
```bash
pip install -e .
```

### For AI Agent Features
```bash
# Install with LangChain dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys
```

## Quick Start

### Basic Expression Rewriting
```python
from parser import parse_sexpr
from rules import create_rules
from engine import rewrite_to_fixpoint

# Parse an expression
expr = parse_sexpr("(+ (* a b) (* a c))")

# Load rewrite rules
rules = create_rules("rules.txt")

# Apply rules until fixpoint
result = rewrite_to_fixpoint(expr, rules)
print(f"Optimized: {result}")
```

### FHE Optimization with AI Agent
```python
from example_react_agent import create_fhe_agent

# Create FHE optimization agent
agent = create_fhe_agent()

# Optimize an FHE expression
expression = "(Vec (+ (* a b) (* c d)) (+ (* e f) (* g h)))"
result = agent.run(f"Optimize this FHE expression for minimal multiplicative depth: {expression}")
```

### Google Colab Usage
```python
# In Google Colab
from example_react_agent_colab import setup_colab_environment, create_fhe_agent

# Setup environment (installs Ollama)
setup_colab_environment()

# Create and use agent
agent = create_fhe_agent()
result = agent.run("Optimize: (+ (* a b) (* a c))")
```

## VecLang Syntax

PyTRS supports VecLang for FHE vectorization:

```
# Scalar operations
(+ a b)           # Addition
(* a b)           # Multiplication  
(- a b)           # Subtraction

# Vector operations
(Vec a b c d)     # Create vector
(VecAdd v1 v2)    # Vector addition
(VecMul v1 v2)    # Vector multiplication
(<< v n)          # Rotate left by n positions
```

## Project Structure

```
pytrs/
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── setup.py                     # Package setup
├── 
├── # Core System
├── expr.py                      # Expression AST classes
├── parser.py                    # S-expression parser
├── pattern.py                   # Pattern matching & rules
├── engine.py                    # Rewrite engine
├── rules.py                     # Rule management
├── serializer.py                # Expression serialization
├── util.py                      # Utility functions
├── 
├── # AI Agent Tools
├── langchain_tools.py           # LangChain tool wrappers
├── example_react_agent.py       # Basic ReAct agent
├── example_react_agent_colab.py # Google Colab version
├── example_react_agent_groq.py  # Groq LLM version
├── example_react_agent_ollama.py # Ollama local LLM
├── 
├── # Configuration & Data
├── rules.txt                    # Rewrite rules database
├── validation.txt               # Test expressions
├── cost.py                      # Cost analysis
├── main.py                      # Main validation script
└── trs_example.py              # Usage examples
```

## Configuration

### Environment Variables
Create a `.env` file:
```bash
# OpenAI
OPENAI_API_KEY=your_openai_key

# Groq (free tier available)
GROQ_API_KEY=your_groq_key

# Optional: SerpAPI for web search
SERPAPI_API_KEY=your_serpapi_key
```

### Rule Files
Rules are defined in `rules.txt` using pattern→replacement format:
```
(+ (* ?a ?b) (* ?a ?c)) → (* ?a (+ ?b ?c))
(Vec (+ ?a ?b) (+ ?c ?d)) → (VecAdd (Vec ?a ?c) (Vec ?b ?d))
```

## Usage Examples

### 1. Validate Rewrite Rules
```bash
python main.py
```

### 2. Interactive Agent Session
```python
from example_react_agent import create_fhe_agent

agent = create_fhe_agent()
while True:
    query = input("Enter FHE expression to optimize: ")
    if query.lower() == 'quit':
        break
    result = agent.run(query)
    print(f"Result: {result}")
```

### 3. Batch Optimization
```python
from engine import rewrite_to_fixpoint
from rules import create_rules

expressions = [
    "(+ (* a b) (* a c))",
    "(Vec (+ a b) (+ c d))",
    "(* (+ a b) (+ a b))"
]

rules = create_rules("rules.txt")
for expr_str in expressions:
    expr = parse_sexpr(expr_str)
    optimized = rewrite_to_fixpoint(expr, rules)
    print(f"{expr_str} → {optimized}")
```

## Development

### Running Tests
```bash
python main.py  # Validates rules against test cases
```

### Adding New Rules
1. Add patterns to `rules.txt`
2. Add test cases to `validation.txt`
3. Run validation: `python main.py`

### Creating Custom Tools
```python
from langchain_tools import create_pytrs_tool

@create_pytrs_tool
def my_optimization_tool(expression: str) -> str:
    """Custom optimization logic"""
    # Your optimization code here
    return optimized_expression
```

## FHE Optimization Strategies

### 1. Multiplicative Depth Reduction
```python
# Bad: Deep multiplication chain
(* a (* b (* c d)))  # Depth = 3

# Good: Balanced tree
(* (* a b) (* c d))  # Depth = 2
```

### 2. Vectorization
```python
# Before: Scalar operations
(+ (* a b) (* c d))

# After: Vector operations  
(VecAdd (Vec (* a b)) (Vec (* c d)))
```

### 3. Common Subexpression Elimination
```python
# Before: Repeated computation
(+ (* a b) (* a c))

# After: Factored form
(* a (+ b c))
```

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make changes and add tests
4. Run validation: `python main.py`
5. Submit a pull request

