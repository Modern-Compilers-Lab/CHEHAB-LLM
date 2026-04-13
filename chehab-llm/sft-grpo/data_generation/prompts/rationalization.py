RATIONALIZATION_USER_TEMPLATE = """**Task: Explain the optimization decision for this FHE expression**

    **Expression to optimize:**
    ```
    {expression}
    ```

    **Optimization Action (Ground Truth):**
    - Target Node ID: {target_id}
    - Rule Applied: {rule}
    - Direction: {direction}

    **Local transformation:**
    ```
    Input:  {local_expression}
    Output: {local_result}
    ```

    ---

    **Your Task:**
Generate **concise, insight-driven reasoning** following the 4-step structure defined in your system context. Focus on justifying *why* the rule `{rule}` is the correct choice here and what its categorical benefit is.
"""
