<div align="center">

<img src="docs/assets/SIEE_Experience_Reversal.png" alt="SIEE Experience Reversal across 4 fresh worlds" width="100%">

# SIEE: Staton Intelligence Emergence Engine

**Learning makes learning cheaper: online structural intelligence from raw byte streams inside a constant-size state (4 MiB / 16 MiB), with no KV cache and no tokenizer.**

[![Concept DOI](https://img.shields.io/badge/Concept_DOI-10.5281%2Fzenodo.25791545-0F766E)](https://doi.org/10.5281/zenodo.25791545)
[![Version v2.1.2](https://img.shields.io/badge/Preprint_v2.1.2-10.5281%2Fzenodo.25818674-0D9488)](https://zenodo.org/records/25818674)
[![Lean 4](https://img.shields.io/badge/Formal_Proof-Lean_4_(70_theorems)-2563EB)](https://doi.org/10.5281/zenodo.25744832)
[![License](https://img.shields.io/badge/License-Apache--2.0-475569)](LICENSE)
[![C++20](https://img.shields.io/badge/Core-C%2B%2B20_%2F_CUDA-1E293B)](Makefile)

[English](README.md) · [日本語](README.ja.md) · [Paper 5 PDF](docs/paper5_siee.pdf) · [Japanese Summary](docs/paper5_ja.md) · [Related Repo: `i-Qbu/singul`](https://github.com/i-Qbu/singul)

</div>

---

**SIEE** learns directly from raw byte streams online, storing its entire persistent state inside a fixed **4 MiB** or **16 MiB** budget without a key–value (KV) cache, vocabulary table, or language-specific priors. Informed by the machine-checked Lean 4.38.0-rc2 formalization (`grandUnification`, 70 theorems, zero `sorry`, three standard axioms), this repository ships the frozen C++20/CUDA reference kernel together with a zero-dependency CPU-first CLI and plot reproduction tables (`data/`) so anyone can reproduce the Paper 5 experience-reversal curve, the header-order swap diagnostic, and constant-size snapshot replay in seconds.

## 30-Second Quickstart (CPU Only — No GPU Required)

Requires only `g++` with C++20 support and `make`.

```bash
git clone https://github.com/i-Qbu/SIEE.git
cd SIEE
make

# 1. Reproduce the Paper 5 experience-reversal curve on fresh world 301 (~10 s on CPU)
./build/siee_demo reversal

# 2. Run online prediction + exact save/restore replay on any file
./build/siee_demo stream README.md

# 3. Reproduce the header-order swap limitation diagnostic (~8 s on CPU)
./build/siee_demo header-swap
```

Have an NVIDIA GPU? Build the optional CUDA decoder path with:

```bash
make cuda CUDA=/usr/local/cuda CUDA_ARCH=sm_61   # adjust CUDA_ARCH for your GPU
./build/siee_demo reversal --cuda --gpu 0
```

> **Note:** On CPU, the reference core (`src/core/siee_ref.hpp`) executes the exact same algorithm as the frozen native kernel. Useful flags: `--world <id>` (default `301`), `--budget-mib 4|16` (default `16`), and `--all-k` for `k ∈ {0, 1, 2, 4, 8}`.

## Architecture Overview

<p align="center">
  <img src="docs/assets/fig2_architecture.png" alt="Causal dataflow of SIEE inside a bounded 4 or 16 MiB persistent state envelope" width="100%">
</p>

SIEE runs a strictly causal online predict–update loop inside a fixed **4 MiB** or **16 MiB** persistent state envelope: every byte is predicted before updating the state, excess-loss triggers re-search over candidate structural links, exposure-weighted value eviction enforces the constant-size cap, and recursive composition combines validated relations without storing past token histories in a KV cache.

## Key Results (Paper 5 Preprint v2.1.2)

### 1. First-Job-Paid Reuse Amortization (16 MiB Budget, 20 Contiguous Chunks)

With every initialization, save (`8.04 / 8.61 ms`), restore (`57.88 / 49.72 ms` across 19 restores), and compute second billed into the composite cost $C_{\text{full}} = Q + 10 t_{\text{full}}$:

<p align="center">
  <img src="docs/assets/fig5_reuse_formatswap.png" alt="Controlled First-Job Reuse and Header-Order Swap results" width="100%">
</p>

| Corpus (20 chunks) | Method | Cold $Z$ `C_full` | Reuse $R$ `C_full` | Within-Arm Change | Wall Time $Z \to R$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `enwik8` (128 KiB/chunk) | **SIEE** | 708,499.37 | **677,986.60** | **`-4.31%`** | 384.72 → 412.61 s (`+7.25%`) |
| `enwik8` (128 KiB/chunk) | PPM-C | 761,758.68 | 737,054.13 | `-3.24%` | 72.02 → 120.92 s |
| `enwik8` (128 KiB/chunk) | Transformer (TF) | 1,001,733.63 | 899,938.16 | `-10.16%` | 166.93 → 161.17 s |
| `WikiText-103` LF-norm (60 KiB/chunk) | **SIEE** | 354,808.06 | **337,357.35** | **`-4.92%`** | 188.34 → 190.36 s (`+1.07%`) |
| `WikiText-103` LF-norm (60 KiB/chunk) | PPM-C | 375,804.90 | 363,197.34 | `-3.35%` | 24.71 → 40.01 s |
| `WikiText-103` LF-norm (60 KiB/chunk) | Transformer (TF) | 489,089.78 | 444,092.20 | `-9.20%` | 81.40 → 75.35 s |

- **Lowest absolute composite cost:** SIEE ($R$) beats PPM-C by **`-8.01%`** (`enwik8`) / **`-7.11%`** (`WikiText-103`) and TF by **`-24.66%`** / **`-24.03%`**.
- **Honest trade-off:** SIEE's wall-clock time *increased* (`+7.25%` / `+1.07%`); total composite cost fell because prediction-loss reductions outweighed the extra compute time. TF showed the largest *within-arm* relative drop (`-10.16%` / `-9.20%`).
- **Save-overhead payback:** Under post-hoc accounting that cancels the shared Job 1 run, cumulative `R − Z` turns negative immediately at Job 2 (`-1,863.31` on `enwik8`, `-1,158.23` on `WikiText-103`).

### 2. 5-Step Compositional Order Task & Experience Reversal

<p align="center">
  <img src="docs/assets/fig1_scaling_hero.png" alt="Hierarchical structural reasoning and capacity reversal" width="100%">
</p>

On four fresh unseen worlds 301–304 evaluated online (32 KiB prior + 0–16 KiB target, 16 MiB state cap, `hits / 1,024`):

- **Standard Header Order (`k = 0`, 16 KiB):** SIEE reaches **`922 / 1,024 (90.0%)`** (`420 / 512` both-correct, `111 / 128` first-16; per-world hits: `241, 239, 202, 240`) vs. Transformer **`69 / 1,024 (6.7%)`**, PPM-C **`34 / 1,024 (3.3%)`**, SHUFFLE `54 / 1,024`, OFF `51 / 1,024`.
- **Experience Reversal (`retire = 0` in every row):** Prior related experience (`k = 8` identical-world blocks) accelerates early learning yet flips behind zero prior experience (`k = 0`) between 8 KiB and 12 KiB in **all 4 fresh worlds** (and all 4 dev worlds):

| Prior Related Blocks | 0 KiB | 4 KiB | 8 KiB | 12 KiB | 16 KiB | End Both (`/512`) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k = 0` | 10 | 24 | 84 | **753** | **922** | **420** |
| `k = 8` | **141** | **183** | **414** | 467 | 543 | 152 |

### 3. Standard Public Streams & Fixed-State Efficiency

<p align="center">
  <img src="docs/assets/fig4_stdbench.png" alt="Standard-benchmark online BPB trajectories and multi-task Snapshot-and-Grow cost" width="100%">
</p>

On official `enwik8` test (5.00 MB) and LF-normalized `WikiText-103` raw test (1.29 MB) at 16 MiB, SIEE achieves the lowest overall BPB (`2.2020` on `enwik8`, `2.2167` on `WikiText-103`) and lowest multi-task cumulative cost.

<p align="center">
  <img src="docs/assets/fig3_throughput.png" alt="Solo latency, mixed-arm throughput, and constant-size state vs. unwindowed KV memory" width="100%">
</p>

### 4. Honest Limitation: Header-Order Swap Collapse

Swapping only the opening two bytes of every record (`[task_id, x_0, ops, y]` → `[x_0, task_id, ops, y]`) across training and evaluation collapses 16 MiB SIEE on fresh worlds 301–304 (`k = 0`):

- **Compositional task:** **`922 → 2`** (`420 → 0` both-correct; `995 / 1,024` top-1 predictions land on an *operation* symbol instead of a state value).
- **Single-step Last-Op task:** **`1,024 → 2`** (`1,003 / 1,024` top-1 predictions land on an operation symbol; on the *old* Last-Op task, Swapped still scores `799 / 1,024`).

Because both flat and compositional tasks collapse together and swapping columns alters relative positions and bigrams alongside the opening anchor, we do **not** attribute this failure solely to opening-anchor fixation. Rather, the current implementation exhibits **strong input-order dependence in its proposal grammar**.

**Paper 6 Roadmap:** Teaching SIEE to autonomously learn its proposal grammar under per-question restore evaluation—eliminating fixed input-order dependence without task-specific priors—is the core objective of **Paper 6**.

## FAQ

1. **What can I reproduce on CPU without a GPU?**  
   The default `make` build runs the unmodified frozen reference core (`src/core/siee_ref.hpp`) on CPU and reproduces the Paper 5 `reversal` curve, `stream` online prediction + exact snapshot save/restore replay, and the `header-swap` diagnostic. The optional CUDA decoder (`make cuda`) only accelerates execution on NVIDIA GPUs.
2. **Is 4 MiB / 16 MiB total process RAM or persistent state size?**  
   It is the strict upper bound on SIEE's **persistent learned state** (and snapshot payload). Temporary working buffers, I/O arenas, and the host/OS runtime consume separate memory during execution, but the learned state itself never grows with stream length like an unwindowed KV cache.
3. **Why does `header-swap` drop accuracy from 922/1,024 to 2/1,024?**  
   Both the 5-step compositional task (`922 → 2`) and the 1-step Last-Op task (`1,024 → 2`) collapse when `[task_id, x_0]` is swapped to `[x_0, task_id]`, with top-1 predictions shifting onto operation symbols (`995/1,024` and `1,003/1,024`). We disclose this honestly as input-order dependence in the current proposal grammar rather than claiming invariance.
4. **Which DOI should I cite?**  
   Use the **permanent Concept DOI** [`10.5281/zenodo.25791545`](https://doi.org/10.5281/zenodo.25791545) to always resolve to the latest version, or the **v2.1.2 Version DOI** [`10.5281/zenodo.25818674`](https://zenodo.org/records/25818674) to pin the exact Preprint v2.1.2 release. Machine-readable metadata is in [`CITATION.cff`](CITATION.cff) and [`docs/refs.bib`](docs/refs.bib).

## Repository Layout

```text
.
├── Makefile                        # Default: CPU-only `build/siee_demo`; optional: `make cuda`
├── LICENSE                         # Apache-2.0
├── CITATION.cff                    # Machine-readable citation metadata (v2.1.2)
├── README.md / README.ja.md        # English & Japanese documentation
├── data/                           # Plot reproduction .dat tables (see data/README.md)
├── docs/
│   ├── paper5_siee.pdf             # Paper 5 Preprint v2.1.2 PDF (19 pages)
│   ├── paper5_ja.md                # Japanese summary of Paper 5 v2.1.2
│   ├── refs.bib                    # BibTeX entries for Paper 5 and companion works
│   └── assets/                     # SIEE_Experience_Reversal.png & fig1–fig5 PNGs
└── src/
    ├── core/                       # Unmodified frozen C++20 reference kernel
    ├── cuda/                       # Unmodified frozen CUDA decoder
    ├── arena/                      # Unmodified frozen agent wrapper & API
    ├── compositional_world.hpp     # 5-step compositional order benchmark (std / swapped header)
    ├── siee_cpu_stub.cpp           # Link-only stub enabling CPU-only builds with unmodified headers
    └── siee_demo.cpp               # CLI: `stream`, `reversal`, `header-swap`
```

All files under `src/core/`, `src/cuda/`, and `src/arena/` are exact, byte-for-byte copies of the frozen native kernel used in Paper 5.

## Papers, Formalization & Related Repositories

- **Related Repository:** [`i-Qbu/singul`](https://github.com/i-Qbu/singul) (broader Singul research series)

| Paper | Title | DOI |
| :--- | :--- | :--- |
| **Paper 5 (v2.1.2)** | *Learning Makes Learning Cheaper: Online Structural Intelligence with Constant-Size State* | Concept: [`10.5281/zenodo.25791545`](https://doi.org/10.5281/zenodo.25791545)<br>v2.1.2: [`10.5281/zenodo.25818674`](https://zenodo.org/records/25818674) |
| **Paper 4 (Lean 4)** | *Learning Makes Learning Cheaper: A Unified Theory of Recursive Intelligence, Autonomous Contact Acquisition, and Metabolic Cost Reversal* | [`10.5281/zenodo.25744832`](https://doi.org/10.5281/zenodo.25744832) |
| **Staton Dynamics** | *Three Universal Equations for Relation Composition, Self-Recursive Revision, and Exact Computational Skipping* | [`10.5281/zenodo.25680051`](https://doi.org/10.5281/zenodo.25680051) |
| **Staton** | *A Shared Free-Energy Functional for Constrained Sequence Operations, Relational Delegation, and Local Identification* | [`10.5281/zenodo.25653290`](https://doi.org/10.5281/zenodo.25653290) |

## Citation

Machine-readable BibTeX entries are provided in [`docs/refs.bib`](docs/refs.bib) and [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{watanabe2026siee,
  title        = {{Learning Makes Learning Cheaper: Online Structural Intelligence with Constant-Size State}},
  author       = {Watanabe, Daichi},
  howpublished = {Zenodo preprint (Preprint v2.1.2)},
  year         = {2026},
  month        = dec,
  doi          = {10.5281/zenodo.25818674},
  url          = {https://zenodo.org/records/25818674},
  note         = {Version DOI for Preprint v2.1.2. Permanent Concept DOI: https://doi.org/10.5281/zenodo.25791545}
}
```

## License

Copyright 2026 Daichi Watanabe (`chitatap_lab`). Licensed under the [Apache License 2.0](LICENSE).
