<div align="center">

# EECS 595 coursework: GPT

**Coursework for EECS 595 (Natural Language Processing) at the University of Michigan, Fall 2025.**

![Python](https://img.shields.io/badge/python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Coursework](https://img.shields.io/badge/UMich-EECS%20595-00274C)

</div>

> [!NOTE]
> **Starter code, not a finished model.** `gpt.py` is the homework 3 starter file as handed out: its TODO sections are not filled in, and it imports a course `rope` module that isn't in this repository. Earlier homework (tokenizers and classification in HW1, Word2Vec and an attention classifier in HW2) is in the commit history: see commit `a3cf3b8` and `ae81247`.

## What homework 3 builds

A GPT-style decoder language model with more recent techniques than the original GPT-2:

```mermaid
flowchart LR
    T[Token ids] --> E[Token embeddings<br/>no positional table]
    E --> B
    subgraph B["Transformer block × N"]
        direction TB
        N1[RMSNorm] --> A[Causal multi-head attention<br/>with RoPE]
        A --> N2[RMSNorm]
        N2 --> F[SwiGLU feed-forward]
    end
    B --> N3[Final RMSNorm] --> H[Vocabulary head]
```

| Part of `gpt.py` | What it's for |
|---|---|
| `GPTEmbedding` | Token embeddings; position comes from rotary embeddings inside attention |
| `MultiHeadAttention` | Causal self-attention with RoPE on queries and keys |
| `SwiGLU`, `FeedForward` | Gated feed-forward layer with an 8/3 hidden expansion |
| `TransformerBlock`, `GPTModel` | Pre-norm blocks with RMSNorm and residuals, then the stacked decoder |
| `generate_new_tokens`, `generate_text` | Autoregressive sampling with temperature |
| `GPTDataset`, `GPTArrowDataset`, `create_dataloader` | Sliding-window training data from text or a pre-tokenized Arrow dataset |
| `setup_tokenizer` | GPT-2 tokenizer with chat special tokens (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`) |
