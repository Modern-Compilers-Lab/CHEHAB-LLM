"""
PyTRS FHE Optimization Agent with Groq LLM Integration
"""

from langchain_groq import ChatGroq
from langchain.agents import create_react_agent, AgentExecutor
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain_tools import get_pytrs_tools
from langchain_core.messages import SystemMessage
from langchain import hub
import os

FHE_OPTIMIZATION_SYSTEM_PROMPT = """
You are a Fully Homomorphic Encryption (FHE) optimization expert using strategic term rewriting for optimization.
"""

def setup_fhe_agent():
    """Setup FHE optimization agent with qwen/qwen3-32b model"""
    
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable not set. Get your free API key from: https://console.groq.com/keys")
    
    llm = ChatGroq(
        model="moonshotai/kimi-k2-instruct",
        temperature=0,
        api_key=api_key
    )
    
    pytrs_tools = get_pytrs_tools()
    all_tools = pytrs_tools
    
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

def main():
    """Main function with Groq integration examples"""
    
    print("PyTRS FHE Optimization Tools - Groq Integration")
    print("=" * 50)
    
    # Setup agent with qwen/qwen3-32b model
    agent = setup_fhe_agent()
    print(f"\nUsing: qwen/qwen3-32b - Best balance of speed and capability")
    
    # Test FHE optimization query with proper variable naming
    test_query = "(Vec (+ (+ (* in_0_0 in_1_0) (* in_0_1 in_1_1)) (+ (* in_0_2 in_1_2) (* in_0_3 in_1_3))))"
    
    try:
        print("\n=== Testing Groq Agent ===")
        response = agent.invoke({"input": test_query})
        print(f"Success! Response: {response['output']}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()