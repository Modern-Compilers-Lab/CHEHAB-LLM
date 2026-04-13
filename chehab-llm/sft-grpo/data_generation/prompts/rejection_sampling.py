REJECTION_SAMPLING_USER_TEMPLATE = """**Task: Analyze and optimize this FHE expression**

**Expression:**
```
{expression}
```

---

**Your Task:**
Identify the optimal update step for the above expression.
Use ONLY the explicit rule list in the system context. Do NOT invent or rename rules.
Follow the 4-step structure (Structural Analysis, Condition Evaluation, Transformation & Benefit, Decision) defined in your system context.
Provide **concise, insight-driven reasoning** that justifies your choice Categorically (Optimization vs Canonicalization vs Simplification).
"""
