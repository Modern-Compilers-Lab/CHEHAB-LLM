"""
Example script demonstrating how to generate CoT training data.
This processes the provided trace data and generates a small sample dataset.
"""
import json
from dataset_builder import DatasetBuilder


def example_with_user_provided_data():
    """Example using the trace data provided by the user."""
    
    # Path to the real output file with IDs
    input_file = "../egraphs/first_197_output_test_new_format.json"
    
    # Create dataset builder
    # Note: Use a provider you have keys for. Defaults to openai or change to 'groq'/'anthropic'
    print("Initializing LLM-based CoT generator...")
    builder = DatasetBuilder(provider="groq", model="openai/gpt-oss-120b")
    
    # Process the trace
    print(f"Generating CoT examples from {input_file}...")
    try:
        examples = builder.build_dataset(
            input_file=input_file,
            max_traces=3, # Limit to 3 for testing
            delay=1.0,
            show_progress=True
        )
        
        # Save results
        output_file = "example_output_ids.jsonl"
        builder.save_to_jsonl(examples, output_file, pretty=True)
        
        # Print statistics
        stats = builder.generate_statistics(examples)
        print(f"\n✓ Generated {stats['total_examples']} training examples")
        print(f"✓ Saved to: {output_file}")
        
        # Show first example
        if examples:
            print("\n" + "="*60)
            print("Example Training Instance with IDs:")
            print("="*60)
            print(json.dumps(examples[0], indent=2))
            
    except FileNotFoundError:
        print(f"Error: Could not find input file {input_file}")
        print("Please ensure you have generated the output json first.")
    except Exception as e:
        print(f"Error during generation: {e}")


if __name__ == "__main__":
    print("CoT Dataset Generation Example (ID-Based)")
    print("="*60)
    example_with_user_provided_data()
