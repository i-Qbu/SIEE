# Figure Reproduction Data (`data/`)

This directory contains the whitespace-separated `.dat` tables used to generate the plots in **Paper 5 Preprint v2.1.2** (`10.5281/zenodo.25818674`, Concept DOI: `10.5281/zenodo.25791545`).

> Note: `fixed_seed_reuse_enwik8_16m.dat` and `fixed_seed_reuse_wt103_16m.dat` correspond to the fixed-seed reuse (Snapshot-and-Grow) curves in Figure 4 and were renamed from internal build names for public clarity without modifying any numeric value.

| File | Corresponding Figure | Description | Columns |
| :--- | :--- | :--- | :--- |
| `order.dat` | Figure 1 (`fig1_scaling_hero.png`) | 5-step compositional order task summary on the 4-repository development suite (16 MiB, 48 KiB online) | `method`, `accuracy` (%), `paired` (both-correct %), `small` (early BPB), `large` (late BPB) |
| `experience.dat` | Figure 1 (`fig1_scaling_hero.png`) | Prior-experience reversal curve (`hits / 1,024`) across added target bytes | `KiB` (0–16), `zero` (`k=0`), `one` (`k=1`), `two` (`k=2`), `four` (`k=4`), `eight` (`k=8`), `control` (zero-prior Transformer) |
| `timing.dat` | Figure 3 (`fig3_throughput.png`) | Solo latency, mixed-arm observed throughput, GPU share, and solo latency ratio | `condition`, `value` |
| `state.dat` | Figure 3 (`fig3_throughput.png`) | Constant-size persistent state caps vs. hypothetical unwindowed KV memory linear fit | `smallCap` (MiB), `largeCap` (MiB), `windowed`, `intercept`, `slope` |
| `enwik8_16m.dat` | Figure 4 (`fig4_stdbench.png`) | Online BPB trajectory on official `enwik8` test stream (5.00 MB, 16 MiB cap) | `mb`, `SIEE`, `TF`, `PPM_C`, `OFF`, `SHUFFLE`, `SIEE_cum`, `TF_cum`, `PPM_C_cum`, `OFF_cum`, `SHUFFLE_cum` |
| `wt103_16m.dat` | Figure 4 (`fig4_stdbench.png`) | Online BPB trajectory on LF-normalized `WikiText-103` raw test stream (1.29 MB, 16 MiB cap) | `mb`, `SIEE`, `TF`, `PPM_C`, `OFF`, `SHUFFLE`, `SIEE_cum`, `TF_cum`, `PPM_C_cum`, `OFF_cum`, `SHUFFLE_cum` |
| `fixed_seed_reuse_enwik8_16m.dat` | Figure 4 (`fig4_stdbench.png`) | Fixed-seed multi-task Snapshot-and-Grow cumulative cost on `enwik8` (16 MiB cap) | `M` (task count 1–20), `SIEE`, `PPM_C`, `TF` |
| `fixed_seed_reuse_wt103_16m.dat` | Figure 4 (`fig4_stdbench.png`) | Fixed-seed multi-task Snapshot-and-Grow cumulative cost on LF-normalized `WikiText-103` (16 MiB cap) | `M` (task count 1–20), `SIEE`, `PPM_C`, `TF` |
| `totals.dat` | Figure 5 (`fig5_reuse_formatswap.png`) | First-job-paid reuse total composite cost $C_{\text{full}}$ (in thousands) over 20 contiguous chunks | `corpus`, `method`, `coldK` ($Z$), `reuseK` ($R$) |
| `headers.dat` | Figure 5 (`fig5_reuse_formatswap.png`) | Header-order swap diagnostic (`hits / 1,024`) on fresh worlds 301–304 (16 MiB, `k=0`) | `method`, `steps` (5 or 1), `standard` (`[task_id, x_0]`), `swapped` (`[x_0, task_id]`) |
| `reuse_enwik8_cumdiff.dat` | Supplementary / Figure 5 | Post-hoc cumulative `R - Z` composite cost difference (in thousands) on `enwik8` after canceling shared Job 1 | `job` (1–20), `cum_diff_c_full_k` |
| `reuse_wt103_cumdiff.dat` | Supplementary / Figure 5 | Post-hoc cumulative `R - Z` composite cost difference (in thousands) on LF-normalized `WikiText-103` after canceling shared Job 1 | `job` (1–20), `cum_diff_c_full_k` |

All numeric values match the frozen Paper 5 Preprint v2.1.2 artifact tables.
