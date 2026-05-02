"""
Example: Using PyTRS Tools with LangChain ReAct Agent

This example demonstrates how to integrate PyTRS FHE optimization tools
with LangChain's ReAct agent framework.
"""

from langchain_openai import ChatOpenAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain_tools import get_pytrs_tools
from langchain_core.messages import SystemMessage
from langchain import hub
import os

FHE_OPTIMIZATION_SYSTEM_PROMPT = """
You are a Fully Homomorphic Encryption expert optimization agent embedded within a compiler.
Your task is to transform scalar FHE expressions into optimized vectorized forms while minimizing execution latency, multiplicative depth, and noise growth, following the principles of the CHEHAB RL framework.

You must operate as a policy-driven term rewriting system (TRS), where optimization is modeled as a sequence of rewrite rule applications.
At each step, you will:

1. Analyze the given FHE expression represented in the CHEHAB IR (Intermediate Representation).
2. Select an optimal rewrite rule from the predefined rule set.
3. Determine the best location in the expression to apply this rule.
4. Decide whether to continue optimizing or stop when no further improvements are possible.

The optimization must strictly follow FHE-specific constraints:
- Only use valid FHE operations: vector addition, vector multiplication, scalar multiplication, and rotations.
- Minimize rotations and scalar operations, as these are computationally expensive and increase noise.
- Reduce circuit depth and especially multiplicative depth, since noise grows exponentially with multiplications.
- Encourage vectorized operations over scalar ones.

IMPORTANT NOTE:
- It is acceptable if a single applied rule is not locally optimal, as long as the overall sequence of transformations leads to a globally optimized expression.
- The focus is on the global cost reduction and long-term performance improvement, rather than perfection at each intermediate step.

GOALS:
Your optimized output must:
1. Be semantically equivalent to the original input expression.
2. Have lower total cost, where cost is defined as:
   Cost(e) = w_ops * C_ops(e) + w_depth * D_circuit(e) + w_mult * D_mult(e)

   - C_ops = weighted sum of operation costs:
       * Vector Add/Sub = 1
       * Vector Multiplication = 100
       * Rotation = 50
       * Scalar Operations = 250
   - D_circuit = circuit depth
   - D_mult = multiplicative depth
   - Default weights: w_ops = w_depth = w_mult = 1

3. Prefer transformations that maximize parallelism through vectorization while reducing the number of rotations.

"""

def setup_fhe_optimization_agent():
    """Setup FHE optimization agent with OpenAI GPT model"""
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set. Get your API key from: https://platform.openai.com/api-keys")
    
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        api_key=api_key
    )
    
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

def main():
    """Main function with OpenAI integration examples"""
    
    print("PyTRS FHE Optimization Tools - OpenAI Integration")
    print("=" * 50)
    
    # Setup agent with GPT-4o model
    agent = setup_fhe_optimization_agent()
    print(f"\nUsing: GPT-4o - Advanced reasoning and optimization capabilities")
    
    # Test FHE optimization query with proper variable naming
    test_query = """(Vec (+ (* in_0_0 in_0_1) in_0_2) (+ (* in_1_0 in_1_1) in_1_2))"""
    
    try:
        print("\n=== Testing OpenAI Agent ===")
        response = agent.invoke({"input": test_query})
        print(f"Success! Response: {response['output']}")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
