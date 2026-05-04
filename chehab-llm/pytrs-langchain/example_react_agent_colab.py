"""
PyTRS FHE Optimization Agent for Google Colab with Ollama
"""

import os
import subprocess
import time
from langchain_community.chat_models import ChatOllama
from langchain.agents import create_react_agent, AgentExecutor
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain_tools import get_pytrs_tools
from langchain_core.messages import SystemMessage
from langchain import hub

FHE_OPTIMIZATION_SYSTEM_PROMPT = """
You are a Fully Homomorphic Encryption (FHE) optimization expert using strategic term rewriting for optimization.
Apply rules in order to vectorize the expression while keeping the number of rotations reasonable
"""

def install_ollama_colab():
    """Install and setup Ollama in Google Colab"""
    print("Installing Ollama in Google Colab...")
    
    # Install Ollama
    try:
        subprocess.run(["curl", "-fsSL", "https://ollama.ai/install.sh"], 
                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        subprocess.run(["sh", "-c", "curl -fsSL https://ollama.ai/install.sh | sh"], 
                      shell=True, check=True)
        print("✓ Ollama installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install Ollama: {e}")
        return False
    
    # Start Ollama server in background
    try:
        subprocess.Popen(["ollama", "serve"], 
                        stdout=subprocess.DEVNULL, 
                        stderr=subprocess.DEVNULL)
        print("✓ Ollama server started")
        time.sleep(3)  # Wait for server to start
    except Exception as e:
        print(f"✗ Failed to start Ollama server: {e}")
        return False
    
    return True

def pull_model_colab(model="qwen2.5:3b-instruct"):
    """Pull Ollama model in Colab (use smaller models for free tier)"""
    print(f"Pulling model: {model}")
    
    try:
        result = subprocess.run(["ollama", "pull", model], 
                               capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            print(f"✓ Model {model} pulled successfully")
            return True
        else:
            print(f"✗ Failed to pull model: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print("✗ Model pull timed out (5 minutes)")
        return False
    except Exception as e:
        print(f"✗ Error pulling model: {e}")
        return False

def setup_fhe_agent_colab(model="qwen2.5:3b-instruct"):
    """Setup FHE optimization agent for Google Colab"""
    
    # Check GPU availability
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"GPU: {gpu_name} ({gpu_memory:.1f}GB)")
        else:
            print("Warning: No GPU detected. Ollama will run on CPU (slower)")
    except ImportError:
        print("PyTorch not available for GPU check")
    
    # Initialize Ollama LLM
    llm = ChatOllama(
        model=model,
        temperature=0,
        base_url="http://localhost:11434",  # Explicit Ollama URL
    )
    
    # Load tools
    standard_tools = load_tools(["llm-math"], llm=llm)
    pytrs_tools = get_pytrs_tools()
    all_tools = standard_tools + pytrs_tools
    
    # Get the react prompt from hub
    prompt = hub.pull("hwchase17/react")
    
    # Modify the prompt template to include our system message
    original_template = prompt.template
    modified_template = FHE_OPTIMIZATION_SYSTEM_PROMPT + "\n\n" + original_template
    prompt.template = modified_template
    
    # Create the react agent
    agent = create_react_agent(llm, all_tools, prompt)
    
    # Create agent executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=all_tools,
        verbose=True,
        handle_parsing_errors=True
    )
    
    return agent_executor

def main_colab():
    """Main function optimized for Google Colab"""
    
    print("PyTRS FHE Optimization - Google Colab Setup")
    print("=" * 50)
    
    # Recommended models for Colab (smaller for free tier)
    colab_models = {
        "free": "qwen2.5:3b-instruct",      # ~4GB VRAM - works on free tier
        "pro": "qwen2.5:7b-instruct",       # ~8GB VRAM - needs Colab Pro
        "pro_plus": "qwen2.5:14b-instruct"  # ~16GB VRAM - needs Colab Pro+
    }
    
    # Auto-select model based on available memory
    model = colab_models["free"]  # Default to free tier model
    
    print(f"Using model: {model} (optimized for Colab)")
    print("Model options:")
    for tier, model_name in colab_models.items():
        print(f"  {tier}: {model_name}")
    
    # Setup Ollama
    if not install_ollama_colab():
        print("Failed to setup Ollama. Exiting.")
        return
    
    # Pull model
    if not pull_model_colab(model):
        print("Failed to pull model. Exiting.")
        return
    
    # Setup agent
    try:
        agent = setup_fhe_agent_colab(model=model)
        print(f"\n✓ Agent initialized successfully with {model}")
    except Exception as e:
        print(f"\n✗ Failed to initialize agent: {e}")
        return
    
    # Test query
    test_query = """(Vec (+ (* in_0_0 in_0_1) in_0_2) (+ (* in_1_0 in_1_1) in_1_2))"""
    
    try:
        print("\n=== Testing Colab Agent ===")
        response = agent.invoke({"input": test_query})
        print(f"Success! Response: {response['output']}")
        
    except Exception as e:
        print(f"Error: {e}")

# Colab-specific helper functions
def check_colab_resources():
    """Check Colab resources and recommend model"""
    try:
        import psutil
        import torch
        
        # Check RAM
        ram_gb = psutil.virtual_memory().total / 1e9
        print(f"RAM: {ram_gb:.1f}GB")
        
        # Check GPU
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"GPU Memory: {gpu_memory:.1f}GB")
            
            if gpu_memory >= 15:
                return "qwen2.5:14b-instruct"
            elif gpu_memory >= 8:
                return "qwen2.5:7b-instruct"
            else:
                return "qwen2.5:3b-instruct"
        else:
            return "qwen2.5:3b-instruct"
            
    except ImportError:
        return "qwen2.5:3b-instruct"

if __name__ == "__main__":
    # Check if running in Colab
    try:
        import google.colab
        print("Running in Google Colab")
        main_colab()
    except ImportError:
        print("Not running in Colab - use example_react_agent_ollama.py instead")
