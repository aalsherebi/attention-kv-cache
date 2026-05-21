# Single-Head Attention with KV Cache

> COMP10002 Foundations of Computing — Assignment 1, 2026 | University of Melbourne

**Language:** C (C17) &nbsp;|&nbsp; **Build:** Clang via Makefile &nbsp;|&nbsp; **Topic:** Transformer attention mechanism

---

## Overview

A from-scratch C implementation of single-head self-attention — the core mechanism behind transformer language models like GPT. The program steps through each stage of the attention computation, printing intermediate matrices at each phase, and finishes with autoregressive token generation using a **KV cache** to avoid redundant recomputation.

This is the "Attention Is All You Need" paper expressed in plain C with fixed-size arrays and no external libraries.

---

## What It Implements

The program works through six stages:

| Stage | Operation | Complexity |
|---|---|---|
| 1 | Tokenise input text, build one-hot vectors, display embedding table | O(n log n + u²) |
| 2 | Project embeddings through W_Q, W_K, W_V weight matrices | O(n · d²) |
| 3 | Compute raw attention scores (Q · Kᵀ / √d) | O(n² · d) |
| 4 | Apply causal mask and softmax to produce attention weights | O(n²) |
| 5 | Compute weighted sum of value vectors → attention output | O(n² · d) |
| 6 | Autoregressive generation with KV cache — generate g tokens without recomputing past keys/values | O(g · (d² + (n+g) · d)) |

---

## Files

| File | Description |
|---|---|
| `a1.c` | Full implementation |
| `Makefile` | Build configuration (clang, C17, -Wall -Wextra) |
| `spec.pdf` | Assignment specification |
| `optional_tools/` | Helper Python scripts for generating and explaining test inputs |

---

## Build & Run

```bash
make
./a1 < input.txt
```

Or compile manually:

```bash
clang -Wall -Wextra -pedantic -std=c17 -o a1 a1.c -lm
./a1 < input.txt
```

The program reads from `stdin`. The input encodes the vocabulary, weight matrices (W_Q, W_K, W_V), and the prompt token sequence. See `spec.pdf` for the full format.

The `optional_tools/` directory contains Python scripts to generate valid test inputs and explain the output at each stage.

---

## Key Design Decisions

- **Fixed-size static arrays** — no dynamic allocation in the main computation. Bounds: `MAX_TOKENS = 64`, `MAX_D = 64`, `MAX_GEN = 32`.
- **Causal masking** — applied before softmax so each token attends only to itself and earlier positions, matching the autoregressive property of language models.
- **Stable softmax** — shifts each row by its maximum before exponentiation to prevent numerical overflow.
- **KV cache** (Stage 6) — stores key and value projections from prior steps; each new generated token only requires computing Q for that token rather than reprocessing the full sequence.

---

## Complexity Summary

The dominant cost is the attention matrix — O(n² · d) — which grows quadratically with sequence length. This is the well-known scaling bottleneck of standard attention that motivated architectures like linear attention and sliding-window attention in later research.

---

## Course

COMP10002 — Foundations of Computing
University of Melbourne, Semester 1 2026
