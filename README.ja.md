<div align="center">

<img src="docs/assets/SIEE_Experience_Reversal.png" alt="新規4世界におけるSIEEの経験逆転現象" width="100%">

# SIEE: Staton Intelligence Emergence Engine

学ぶことが、学ぶことを安くする。KVキャッシュもトークナイザも持たず、定数サイズ状態（4 MiB / 16 MiB）で生バイト列から構造を獲得するオンライン知能エンジン。

[![Concept DOI](https://img.shields.io/badge/Concept_DOI-10.5281%2Fzenodo.25791545-0F766E)](https://doi.org/10.5281/zenodo.25791545)
[![Version v2.1.2](https://img.shields.io/badge/Preprint_v2.1.2-10.5281%2Fzenodo.25818674-0D9488)](https://zenodo.org/records/25818674)
[![Lean 4](https://img.shields.io/badge/Formal_Proof-Lean_4_(70定理)-2563EB)](https://doi.org/10.5281/zenodo.25744832)
[![License](https://img.shields.io/badge/License-Apache--2.0-475569)](LICENSE)
[![C++20](https://img.shields.io/badge/Core-C%2B%2B20_%2F_CUDA-1E293B)](Makefile)

[English](README.md) · [日本語](README.ja.md) · [Paper 5 PDF](docs/paper5_siee.pdf) · [日本語サマリー](docs/paper5_ja.md) · [関連リポジトリ: `i-Qbu/singul`](https://github.com/i-Qbu/singul)

</div>

---

SIEEは、キー・バリュー（KV）キャッシュ、語彙テーブル、言語固有の事前知識を一切持たず、生バイト列をオンラインで処理しながら再利用可能な構造を4 MiBまたは16 MiBの固定状態上限内に獲得する知能カーネルです。Lean 4.38.0-rc2による機械検査済み形式証明（`grandUnification`：70定理・`sorry` 0・標準3公理）を基盤に、本リポジトリでは論文5の凍結ネイティブコア（C++20 / CUDA）を無改変で収録し、図再現データ（`data/`）も同梱しています。GPUがなくてもCPUだけで約10秒で経験逆転カーブ・先頭2欄入れ替え診断・スナップショット完全一致復元を手元で再現できます。

## 30秒クイックスタート（CPUのみ・GPU不要）

必要な環境はC++20対応の`g++`と`make`だけです。

```bash
git clone https://github.com/i-Qbu/SIEE.git
cd SIEE
make

# 1. 新規世界 301 で論文 5 の経験逆転カーブを再現（CPU で約 10 秒）
./build/siee_demo reversal

# 2. 任意ファイルのオンライン予測とスナップショット保存・完全一致復元デモ
./build/siee_demo stream README.md

# 3. 先頭 2 欄入れ替えによる限界診断を再現（CPU で約 8 秒）
./build/siee_demo header-swap
```

NVIDIA GPUがある環境では、任意のCUDAデコーダ版もビルドできます。

```bash
make cuda CUDA=/usr/local/cuda CUDA_ARCH=sm_61   # GPU 世代に合わせて CUDA_ARCH を変更
./build/siee_demo reversal --cuda --gpu 0
```

> 補足として、CPU実行では参照コア（`src/core/siee_ref.hpp`）が凍結ネイティブコアと同一のアルゴリズムを実行します。主なオプションは`--world <番号>`（既定`301`）、`--budget-mib 4|16`（既定`16`）、`--all-k`（`k ∈ {0, 1, 2, 4, 8}`全表示）です。

## アーキテクチャ概要

<p align="center">
  <img src="docs/assets/fig2_architecture.png" alt="4 MiB / 16 MiB 定数サイズ状態内における SIEE の因果データフロー" width="100%">
</p>

SIEEは4 MiBまたは16 MiBの固定永続状態内で、厳密に因果的なオンライン予測・更新ループを実行します。各バイトを予測したあとに状態を更新し、超過損失をきっかけに候補構造を再探索する仕組みです。露出重み付き値淘汰で定数サイズの上限を維持しつつ、検証済みの関係を再帰的に合成します。

## 主要結果（Paper 5 Preprint v2.1.2）

### 1. 初回実務込み公正償却比較（16 MiB上限・連続20区間）

初期化・初回保存（`8.04 / 8.61 ms`）・復元19回（`57.88 / 49.72 ms`）・学習採点の全時間を合成費用 $C_{\text{full}} = Q + 10 t_{\text{full}}$ に計上した結果です。

<p align="center">
  <img src="docs/assets/fig5_reuse_formatswap.png" alt="初回実務再利用比較と先頭2欄入れ替え診断" width="100%">
</p>

| コーパス（連続 20 区間） | 方式 | 冷開始 $Z$ `C_full` | 再利用 $R$ `C_full` | 方式内変化 | 壁時計時間 $Z \to R$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `enwik8`（128 KiB/件） | **SIEE** | 708,499.37 | **677,986.60** | **`-4.31%`** | 384.72 → 412.61 s（`+7.25%`） |
| `enwik8`（128 KiB/件） | PPM-C | 761,758.68 | 737,054.13 | `-3.24%` | 72.02 → 120.92 s |
| `enwik8`（128 KiB/件） | Transformer（TF） | 1,001,733.63 | 899,938.16 | `-10.16%` | 166.93 → 161.17 s |
| `WikiText-103` LF 正規化列（60 KiB/件） | **SIEE** | 354,808.06 | **337,357.35** | **`-4.92%`** | 188.34 → 190.36 s（`+1.07%`） |
| `WikiText-103` LF 正規化列（60 KiB/件） | PPM-C | 375,804.90 | 363,197.34 | `-3.35%` | 24.71 → 40.01 s |
| `WikiText-103` LF 正規化列（60 KiB/件） | Transformer（TF） | 489,089.78 | 444,092.20 | `-9.20%` | 81.40 → 75.35 s |

方式間の比較では、SIEE（$R$）の絶対総費用が最小となり、対PPM-Cで`-8.01%`（`enwik8`）／`-7.11%`（`WikiText-103`）、対TFで`-24.66%`／`-24.03%`です。一方で、SIEEの壁時計時間は`+7.25%` / `+1.07%`増加しています。予測損失の低下が時間増加を上回った結果、総費用は下がりました。方式内の相対削減率ではTF（`-10.16%` / `-9.20%`）が最大です。また、第1件の共通実行分を相殺する事後感度分析では、累積`R − Z`が第2件目で負に転じます（`enwik8`: `-1,863.31`、`WikiText-103`: `-1,158.23`）。

### 2. 5段階順序合成タスクと経験逆転

<p align="center">
  <img src="docs/assets/fig1_scaling_hero.png" alt="階層的構造推論と容量・経験逆転カーブ" width="100%">
</p>

新規4世界301–304において、事前経験32 KiB＋目標学習0〜16 KiB（16 MiB上限、`hits / 1,024`）を評価した結果です。

標準見出し順（`k = 0`, 16 KiB）では、SIEEが`922 / 1,024 (90.0%)`（両側正答`420 / 512`、先頭16問`111 / 128`、世界別`241, 239, 202, 240`）を達成し、Transformerの`69 / 1,024 (6.7%)`、PPM-Cの`34 / 1,024 (3.3%)`、SHUFFLE `54 / 1,024`、OFF `51 / 1,024`を大きく上回りました。

経験逆転（全行で`retire = 0`）では、関連経験8ブロック（`k = 8`）が序盤（0〜8 KiB）で大きく先行しますが、8 KiBから12 KiBのあいだで関連経験0ブロック（`k = 0`）に逆転されます。この逆転は新規4世界すべて（および開発4世界すべて）で再現しました。

| 関連経験ブロック数 | 0 KiB | 4 KiB | 8 KiB | 12 KiB | 16 KiB | 最終両側正答（`/512`） |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k = 0` | 10 | 24 | 84 | **753** | **922** | **420** |
| `k = 8` | **141** | **183** | **414** | 467 | 543 | 152 |

### 3. 標準公開ベンチマークと定数サイズ状態効率

<p align="center">
  <img src="docs/assets/fig4_stdbench.png" alt="標準公開ベンチマークのオンラインBPB推移と複数タスク累積費用" width="100%">
</p>

公式`enwik8`テスト（5.00 MB）およびLF正規化`WikiText-103`生テスト（1.29 MB）の16 MiB条件において、SIEEは全体BPB（`enwik8`: `2.2020`、`WikiText-103`: `2.2167`）と複数タスク累積費用で最小を達成しました。

<p align="center">
  <img src="docs/assets/fig3_throughput.png" alt="単独レイテンシ・混在スループット・定数状態と仮想KVメモリの比較" width="100%">
</p>

### 4. 限界の開示：先頭2欄入れ替えでの崩壊

学習・評価の両方で先頭2バイトのみを入れ替える（`[task_id, x_0, ops, y]` → `[x_0, task_id, ops, y]`）と、新規4世界301–304（16 MiB, `k = 0`）のSIEEは大きく崩壊します。

5段階順序合成タスクでは`922 → 2`（両側正答`420 → 0`、答え欄の最有力予測が*操作記号*だった問題が`995 / 1,024`）に落ち込みました。単段最終操作タスクでも`1,024 → 2`（最有力予測が操作記号だった問題が`1,003 / 1,024`。なお*旧*最終操作タスクでは入れ替え後でも`799 / 1,024`正解）となりました。

単段・5段の両課題が同時に低下し、入れ替えによって相対位置や隣接組も変化するため、「冒頭固定だけが原因」とは断定していません。現実装には合成の有無をまたぐ入力順（提案文法）への強い依存があります。

Paper 6のロードマップとして、毎問復元評価のもとで提案文法そのものを自律学習し、タスク固有の事前知識なしで固定入力順への依存を解消することを中心課題に据えています。

## よくある質問（FAQ）

1. **GPUなしのCPUだけでどこまで再現できますか？**  
   既定の`make`ビルドは凍結参照コア（`src/core/siee_ref.hpp`）をそのままCPUで実行し、論文5の`reversal`（経験逆転）、`stream`（オンライン予測とスナップショット完全一致復元）、`header-swap`（先頭2欄入れ替え診断）を再現できます。任意の`make cuda`はNVIDIA GPU上での実行高速化用です。
2. **4 MiB / 16 MiBはプロセス全体のRAM上限ですか？**  
   いいえ、SIEEが保持する永続学習状態（およびスナップショット本体）の上限サイズです。実行時の一時作業バッファやI/O領域・OSランタイムは別途メモリを使用しますが、学習状態そのものは非窓化KVキャッシュのようにストリーム長に応じて増大しません。
3. **なぜ`header-swap`で正答数が922/1,024から2/1,024に落ちるのですか？**  
   `[task_id, x_0]`を`[x_0, task_id]`に入れ替えると、5段階合成課題（`922 → 2`）と単段最終操作課題（`1,024 → 2`）の双方が同時に崩壊し、最有力予測が操作記号側へ偏ります（`995/1,024`・`1,003/1,024`）。現実装の提案文法が持つ入力順依存としてそのまま開示しています。
4. **論文を引用する際はどのDOIを使えばよいですか？**  
   常に最新版へ解決したい場合は恒久Concept DOI [`10.5281/zenodo.25791545`](https://doi.org/10.5281/zenodo.25791545) を、Preprint v2.1.2を厳密に固定したい場合はVersion DOI [`10.5281/zenodo.25818674`](https://zenodo.org/records/25818674) を使用してください。機械可読な書誌情報は [`CITATION.cff`](CITATION.cff) と [`docs/refs.bib`](docs/refs.bib) にあります。

## リポジトリ構成

```text
.
├── Makefile                        # 既定: CPU のみ `build/siee_demo` / 任意: `make cuda`
├── LICENSE                         # Apache-2.0
├── CITATION.cff                    # 機械可読な引用メタデータ（v2.1.2）
├── README.md / README.ja.md        # 英語・日本語ドキュメント
├── data/                           # 図再現用 .dat 表（列定義は data/README.md）
├── docs/
│   ├── paper5_siee.pdf             # Paper 5 Preprint v2.1.2 公開 PDF（19 ページ）
│   ├── paper5_ja.md                # Paper 5 v2.1.2 日本語サマリー
│   ├── refs.bib                    # 関連論文の BibTeX
│   └── assets/                     # SIEE_Experience_Reversal.png および fig1〜fig5 PNG
└── src/
    ├── core/                       # 凍結ネイティブコア（C++20・無改変）
    ├── cuda/                       # 凍結 CUDA デコーダ（無改変）
    ├── arena/                      # 凍結エージェントラッパー・API（無改変）
    ├── compositional_world.hpp     # 5 段階順序合成タスク生成器（標準 / 先頭 2 欄入れ替え）
    ├── siee_cpu_stub.cpp           # 無改変ヘッダで CPU 単体ビルドを通すリンク用スタブ
    └── siee_demo.cpp               # CLI（`stream` / `reversal` / `header-swap`）
```

`src/core/`・`src/cuda/`・`src/arena/`以下のファイルは、論文5の凍結ネイティブコアから1バイトも改変せずそのまま収録しました。

## 関連論文・形式証明・リポジトリ

関連リポジトリは [`i-Qbu/singul`](https://github.com/i-Qbu/singul)（Singul研究シリーズ本体）です。

| 論文 | タイトル | DOI |
| :--- | :--- | :--- |
| **Paper 5（v2.1.2）** | *Learning Makes Learning Cheaper: Online Structural Intelligence with Constant-Size State* | Concept: [`10.5281/zenodo.25791545`](https://doi.org/10.5281/zenodo.25791545)<br>v2.1.2: [`10.5281/zenodo.25818674`](https://zenodo.org/records/25818674) |
| **Paper 4（Lean 4）** | *Learning Makes Learning Cheaper: A Unified Theory of Recursive Intelligence, Autonomous Contact Acquisition, and Metabolic Cost Reversal* | [`10.5281/zenodo.25744832`](https://doi.org/10.5281/zenodo.25744832) |
| **Staton Dynamics** | *Three Universal Equations for Relation Composition, Self-Recursive Revision, and Exact Computational Skipping* | [`10.5281/zenodo.25680051`](https://doi.org/10.5281/zenodo.25680051) |
| **Staton** | *A Shared Free-Energy Functional for Constrained Sequence Operations, Relational Delegation, and Local Identification* | [`10.5281/zenodo.25653290`](https://doi.org/10.5281/zenodo.25653290) |

## 引用（BibTeX）

全5エントリのBibTeXは [`docs/refs.bib`](docs/refs.bib)、機械可読メタデータは [`CITATION.cff`](CITATION.cff) に掲載しています。

## ライセンス

Copyright 2026 Daichi Watanabe (`chitatap_lab`). ライセンスは [Apache License 2.0](LICENSE) です。
