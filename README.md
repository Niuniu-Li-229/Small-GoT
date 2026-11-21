# Small-GoT
CS 5100 Final Project · Wanjing Yang, Leijie Tao, Yuxi Ou, Chenni Wang

**Question:** Does the Graph-of-Thoughts reasoning from V2V-GoT still help cooperative driving when the 7B LLM is replaced by a small neural network?

```mermaid
mindmap
  root((Small-GoT))
    Problem
      Cars miss objects hidden behind trucks or buses
      Connected cars share what they see
      V2V-GoT solves this with a 7B LLM and 9 reasoning steps
      Is the gain from the reasoning structure or from the big LLM
    Approach
      Small Transformer instead of a 7B LLM
      Same 9-step reasoning graph Q1 to Q9
        Perception - which objects matter, incl. hidden ones
        Prediction - how they will move
        Planning - our future trajectory
      Compare with a direct planner of the same size
    Experiments
      S0 Constant-velocity baseline
      S1 Direct planner, no GoT
      S2 Ego-only planner, optional
      S3 Full Small-GoT
      S4 Simplified perception graph
      S5 Simplified prediction graph
    Hypotheses
      H1 GoT lowers collision rate vs direct planner
      H2 Much cheaper to train, run, and communicate
      H3 Planning-aware prediction matters more than occlusion-aware perception
    Data and Metrics
      V2V-GoT-QA dataset, built on V2V4Real
      Official V2V-GoT evaluation scripts
      L2 error and collision rate for planning
      F1, accuracy, L1 for intermediate steps
```

**Key comparison:** S1 vs S3. Same model size and same inputs; the only difference is the reasoning graph.

See [References/](References/README.md) for the papers, our proposal, and our plan.
