"""
PyTRS FHE Optimization Agent with Ollama Integration
"""

from langchain_community.chat_models import ChatOllama
from langchain.agents import initialize_agent, AgentType
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain_tools import get_pytrs_tools
from langchain.schema import SystemMessage
import os

FHE_OPTIMIZATION_SYSTEM_PROMPT = """You are an FHE optimization expert. Optimize expressions to reduce multiplicative depth (most critical) and enable vectorization.

Key priorities:
1. Reduce multiplicative depth - critical for FHE performance
2. Enable vectorization - convert (Vec (+ a b) (+ c d)) → (VecAdd (Vec a c) (Vec b d))
3. Factor common terms - (+ (* a b) (* a c)) → (* a (+ b c))

VecLang syntax: Start with (Vec, operators +/-/*, balanced parentheses, 2 operands per operation.

Workflow: Use fhe_expression_analyzer → rule_match_finder → optimization_step → fhe_expression_comparator."""

def setup_fhe_agent_ollama(model="qwen2.5:7b-instruct"):
    """Setup FHE optimization agent with Ollama local model"""
    
    # Check if Ollama is running (optional check)
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code != 200:
            print("Warning: Ollama server may not be running on localhost:11434")
            print("Start Ollama with: ollama serve")
    except (ImportError, requests.exceptions.RequestException):
        print("Note: Install requests for Ollama connectivity check: pip install requests")
    
    # Initialize Ollama LLM
    llm = ChatOllama(
        model=model,
        temperature=0,
        # Ollama runs locally, no API key needed
    )
    
    # Load standard tools
    standard_tools = load_tools(["llm-math"], llm=llm)
    
    # Load PyTRS FHE optimization tools
    pytrs_tools = get_pytrs_tools()
    
    # Combine all tools
    all_tools = standard_tools + pytrs_tools
    
    # Create ReAct agent with FHE optimization system prompt
    agent = initialize_agent(
        tools=all_tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True,
        agent_kwargs={
            "system_message": SystemMessage(content=FHE_OPTIMIZATION_SYSTEM_PROMPT)
        }
    )
    
    return agent

def main():
    """Main function with Ollama integration examples"""
    
    print("PyTRS FHE Optimization Tools - Ollama Integration")
    print("=" * 50)
    
    # Available Qwen models for Ollama (install with: ollama pull <model>)
    available_models = [
        "qwen2.5:7b-instruct",     # Recommended: ~8GB VRAM
        "qwen2.5:14b-instruct",    # Larger: ~16GB VRAM
        "qwen2.5:3b-instruct",     # Smaller: ~4GB VRAM
        "qwen2:7b-instruct",       # Alternative Qwen2 version
    ]
    
    # Use default model or specify one
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
    print(f"\nUsing Ollama model: {model}")
    print(f"Available models: {', '.join(available_models)}")
    print(f"To use different model: export OLLAMA_MODEL=qwen2.5:14b-instruct")
    
    # Setup agent with Ollama
    try:
        agent = setup_fhe_agent_ollama(model=model)
        print(f"\n✓ Agent initialized successfully with {model}")
    except Exception as e:
        print(f"\n✗ Failed to initialize agent: {e}")
        print("\nTroubleshooting:")
        print("1. Install Ollama: https://ollama.ai")
        print("2. Start Ollama: ollama serve")
        print(f"3. Pull model: ollama pull {model}")
        print("4. Test model: ollama run " + model)
        return
    
    # Test FHE optimization query
    test_query = """
    I have this complex FHE expression: '(Vec (+ (* a0 b0) c0) (+ (* a1 b1) c1))'.
    Please analyze its structure, calculate costs, and suggest optimizations.
    """
    
    try:
        print("\n=== Testing Ollama Agent ===")
        response = agent.run(test_query)
        print(f"Success! Response: {response}")
        
    except Exception as e:
        print(f"Error during agent execution: {e}")
        print("\nPossible issues:")
        print("- Model not available in Ollama")
        print("- Insufficient VRAM for model")
        print("- Ollama server not running")

if __name__ == "__main__":
    main()
