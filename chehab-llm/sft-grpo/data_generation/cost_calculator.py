import json
import os
import sys
import argparse

# Import LiteLLM for live pricing data
from litellm import model_cost

# Try to use tiktoken for accurate counting
# If it fails to load (e.g. no internet to download encodings), fallback to character-based
try:
    import tiktoken
    try:
        ENCODER = tiktoken.get_encoding("cl100k_base")
        def count_tokens(text: str) -> int:
            return len(ENCODER.encode(text))
    except Exception:
        # Fallback if encoding can't be downloaded/loaded
        def count_tokens(text: str) -> int:
            return len(text) // 4
except ImportError:
    def count_tokens(text: str) -> int:
        return len(text) // 4

# Model name mapping: Display Name -> LiteLLM Model ID
MODEL_MAPPING = {
    "GPT-4o": "openrouter/openai/gpt-4o",
    "GPT-4o-mini": "gpt-4o-mini",  # Use LiteLLM's direct ID as OpenRouter prefix might be missing
    "DeepSeek-V3": "openrouter/deepseek/deepseek-chat",
    "DeepSeek-R1": "openrouter/deepseek/deepseek-r1",
    "Claude-3-Haiku": "openrouter/anthropic/claude-3-haiku",
}

# Import prompts
from prompts.common import SYSTEM_CONTEXT as SYSTEM_PROMPT
from prompts.rationalization import RATIONALIZATION_USER_TEMPLATE as USER_TEMPLATE

def get_model_pricing(display_name: str) -> dict:
    """
    Get pricing for a model using LiteLLM.
    
    Returns:
        dict with keys 'input' and 'output' (cost per 1M tokens)
    """
    if display_name in MODEL_MAPPING:
        litellm_model_id = MODEL_MAPPING[display_name]
        try:
            # Get pricing from LiteLLM (model_cost is a dictionary)
            if litellm_model_id in model_cost:
                model_data = model_cost[litellm_model_id]
                # LiteLLM returns cost per token, we need per 1M tokens
                input_cost = model_data.get("input_cost_per_token", 0) * 1_000_000
                output_cost = model_data.get("output_cost_per_token", 0) * 1_000_000
                
                return {"input": input_cost, "output": output_cost}
            else:
                print(f"Warning: Model {litellm_model_id} not found in LiteLLM pricing")
        except Exception as e:
            print(f"Error fetching pricing for {display_name} from LiteLLM: {e}")
    
    # If model not found or error occurs, return zeros
    print(f"Warning: No pricing found for {display_name}")
    return {"input": 0.0, "output": 0.0}

MAX_OUTPUT_TOKENS = 8192

# Prompts loaded from external files

def main():
    parser = argparse.ArgumentParser(description="Calculate projected costs for LLM generation based on e-graph traces.")
    parser.add_argument(
        "--traces", 
        type=str, 
        help="Path to traces.json file (default: searches in egraphs/traces.json)"
    )
    parser.add_argument(
        "--avg-output", 
        type=int, 
        default=1500,
        help="Average tokens per output (default: 1500)"
    )
    parser.add_argument(
        "--max-output", 
        type=int, 
        default=MAX_OUTPUT_TOKENS,
        help=f"Max tokens per output for worst-case scenario (default: {MAX_OUTPUT_TOKENS})"
    )
    args = parser.parse_args()

    traces_path = args.traces
    avg_output = args.avg_output
    max_output = args.max_output
    
    if not traces_path:
        # Default search logic if no path provided
        search_paths = [
            "../egraphs/traces.json",
            "egraphs/traces.json",
            "../../egraphs/traces.json",
            "/home/khaled/dev/PFE/extracting-paths-egraph-chehab/egraphs/traces.json"
        ]
        
        for path in search_paths:
            if os.path.exists(path):
                traces_path = path
                break

    if not traces_path or not os.path.exists(traces_path):
        print(f"Error: traces.json not found. Please provide a path using --traces")
        return

    with open(traces_path, 'r') as f:
        traces_data = json.load(f)

    total_steps = 0
    total_input_tokens = 0
    
    system_tokens = count_tokens(SYSTEM_PROMPT)

    for trace_obj in traces_data:
        # Some objects in traces.json might be formatted differently
        steps = trace_obj.get("trace", [])
        for step in steps:
            total_steps += 1
            
            # Fill template
            user_prompt = USER_TEMPLATE.format(
                expression=step.get("whole_before_ids", step.get("whole_before", "")),
                target_id=step.get("target_id", "UNKNOWN"),
                rule=step.get("rule", ""),
                direction=step.get("type", ""),
                local_expression=step.get("local_before", ""),
                local_result=step.get("local_after", "")
            )
            
            total_input_tokens += system_tokens + count_tokens(user_prompt)

    avg_total_output = total_steps * avg_output
    max_total_output = total_steps * max_output

    print(f"LLM COST ESTIMATION")
    print(f"Source Data: {traces_path}")
    print("-" * 65)
    print(f"Total Generation Steps:  {total_steps:,}")
    print(f"Avg Output Tokens/Step:  {avg_output:,} (Target)")
    print(f"Max Output Tokens/Step:  {max_output:,} (Worst Case)")
    print("-" * 65)
    print(f"Projected Input Tokens:   {total_input_tokens:,}")
    print(f"Projected Output (Avg):   {avg_total_output:,}")
    print(f"Projected Output (Max):   {max_total_output:,}")
    print("-" * 65)

    print(f"{'Model':<20} | {'Input Cost':<12} | {'Output (Avg)':<12} | {'Total (Avg)':<12}")
    print("-" * 65)

    for model_name in MODEL_MAPPING.keys():
        prices = get_model_pricing(model_name)
        input_cost = (total_input_tokens / 1_000_000) * prices["input"]
        output_avg_cost = (avg_total_output / 1_000_000) * prices["output"]
        output_max_cost = (max_total_output / 1_000_000) * prices["output"]
        
        total_avg = input_cost + output_avg_cost
        total_max = input_cost + output_max_cost
        
        print(f"{model_name:<20} | ${input_cost:>10.4f} | ${output_avg_cost:>10.4f} | ${total_avg:>10.4f}")

    print("-" * 65)
    print(f"{'Worst Case (Max Output)':<20} | {'Total Cost':<12}")
    for model_name in MODEL_MAPPING.keys():
        prices = get_model_pricing(model_name)
        input_cost = (total_input_tokens / 1_000_000) * prices["input"]
        total_max = input_cost + (max_total_output / 1_000_000) * prices["output"]
        print(f"{model_name:<20} | ${total_max:>10.4f}")

if __name__ == "__main__":
    main()
