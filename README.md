# Small-GoT
CS 5100 Final Project · Wanjing Yang, Leijie Tao, Yuxi Ou, Chenni Wang

**Live demo: [niuniu-li-229.github.io/Small-GoT/visualization](https://niuniu-li-229.github.io/Small-GoT/visualization/)**: an interactive walkthrough of our trained Small-GoT model. It follows one real test sample from the raw detection boxes through the token network, the Transformer, the nine reasoning steps, the losses and training, and ends with results on the whole test set. Every number on the page comes from the real data and checkpoint. Available in English and Chinese ([中文版](https://niuniu-li-229.github.io/Small-GoT/visualization/#lang=zh), or the button at the top right).

**Question:** Does the Graph-of-Thoughts reasoning from V2V-GoT still help cooperative driving when the 7B LLM is replaced by a small neural network?

```mermaid
flowchart LR
    V["<b>V2V-GoT</b><br/>7B LLM + 9-step reasoning"] --> Q["<b>Structure</b> or<br/><b>big LLM?</b>"]
    Q --> S1["<b>S1 · Direct planner</b><br/>small model, no reasoning"]
    Q --> S3["<b>S3 · Small-GoT</b><br/>small model, 9-step reasoning"]
    S1 --> E["<b>Compare</b><br/>L2 error · collision rate"]
    S3 --> E

    classDef box fill:#ffffff,stroke:#8a9bb0,color:#1f2933
    classDef key fill:#1f3a5f,stroke:#1f3a5f,color:#ffffff
    class V,S1,E box
    class Q,S3 key
```

**Hypotheses:** (1) Small-GoT has a lower collision rate than the direct planner. (2) It is far cheaper than V2V-GoT. (3) Planning-aware prediction matters more than occlusion-aware perception.

## Experiments

| ID | Experiment | Purpose |
|----|-----------|---------|
| S0 | Constant-velocity baseline | Lower bound; checks the evaluation pipeline |
| S1 | Direct planner (no GoT) | Main comparison with S3 |
| S2 | Ego-only direct planner *(optional)* | Does sharing information between cars help? |
| S3 | **Full Small-GoT** | Our model |
| S4 | Simplified perception graph | Does occlusion-aware perception help? |
| S5 | Simplified prediction graph | Does planning-aware prediction help? |

**Key comparison:** S1 vs S3. The only difference is the reasoning graph.

See [References/](References/README.md) for the papers, our proposal, and our plan.
