# CVGR<sup>2</sup>

This repository provides a PyTorch reference implementation of the models and training procedures described in our paper:

> Zhongjin Zhang, Cong Fu, and Jiazhi Xia. **[Exploiting Complementary Item Information for Generative Recommendation](https://arxiv.org/abs/2612.35385)**. arXiv, 2026.

## Paper & Resources

- Paper: [arXiv:2612.35385](https://arxiv.org/abs/2612.35385) · [PDF](https://arxiv.org/pdf/2612.35385) · [BibTeX](#citation)
- Dataset (Hugging Face): [PIIR/ReSID-dataset](https://huggingface.co/datasets/PIIR/ReSID-dataset)

Our data processing, FAMAE representation learning, and GAOQ SID construction
build on [ReSID](https://github.com/FuCongResearchSquad/ReSID).

## Overview

We propose **CVGR<sup>2</sup>** (Complementary-View Generative Recommendation and
Re-Ranking) for next-item recommendation. The generator retrieves candidates
from three complementary views of each item. A history-aware re-ranker then
scores the merged candidates against the user's interaction history.

- **Multi-view generation.** We independently quantize representations of
  user behavior, item text, and the item transition graph to give each item
  three Semantic IDs (SIDs). An Interleaved
  Temporal-View (ITV) encoder alternates between modeling user histories within
  each view and exchanging information across views. A separate decoder for
  each view generates candidate SIDs. Dense item embeddings supplement the
  SID inputs with fine-grained information lost during quantization.
- **History-aware re-ranking.** For each candidate in the merged list,
  the re-ranker combines the item's relevance to the user's history with
  the scores and ranks assigned by the decoders.

Both stages use **Learn-Before-Fuse (LBF)** training. The generator first
learns from SIDs alone, then incorporates dense item representations. The
re-ranker first learns to score items from user history, then freezes this
base model and trains an adapter to incorporate decoder evidence.

![CVGR2 architecture and Learn-Before-Fuse training schedule](assets/framework.png)

## Directory Structure

```text
configs/          Dataset-specific configurations
dataset/          Data download and processing
preprocessing/    Item representations and SID construction
pipeline/
  run.py          End-to-end workflow
  generator/      Multi-view SID generation and candidate retrieval
  ranking/        History-aware re-ranking and evaluation
```

## Installation

Use Python 3.12. For raw data processing with PySpark, we recommend Java 17.

```bash
git clone https://github.com/FuCongResearchSquad/CVGR2.git
cd CVGR2
conda create -n cvgr2 python=3.12 -y
conda activate cvgr2
pip install -r requirements.txt
```

## End-to-End Workflow

For Baby Products:

```bash
python -m pipeline.run --config configs/bp.json --device cuda:0
```

This downloads and processes the dataset, constructs the three representations
and SID spaces, trains the generator and re-ranker, and evaluates the
validation-selected models on the test set.

| Configuration | Dataset directory |
| --- | --- |
| `mi.json` | `Musical_Instruments` |
| `vg.json` | `Video_Games` |
| `is.json` | `Industrial_and_Scientific` |
| `bp.json` | `Baby_Products` |
| `acs.json` | `Arts_Crafts_and_Sewing` |
| `so.json` | `Sports_and_Outdoors` |
| `tg.json` | `Toys_and_Games` |
| `hh.json` | `Health_and_Household` |
| `bpc.json` | `Beauty_and_Personal_Care` |
| `bk.json` | `Books` |

### 1. Dataset Processing

To reproduce the inputs from raw Amazon Reviews 2023 data:

```bash
python -m dataset.download --config configs/bp.json
python -m dataset.process --config configs/bp.json
```

Raw files are stored in `dataset/raw/Baby_Products/`. The processing step writes
model inputs to `dataset/processed/Baby_Products/`, including item text indexed
by the same item IDs used in the interaction sequences.

Alternatively, use the published splits and item features from
[PIIR/ReSID-dataset](https://huggingface.co/datasets/PIIR/ReSID-dataset).
Download the Amazon Reviews 2023 item metadata separately and follow the
[ReSID import guide](dataset/README.md#use-the-resid-splits) to align product
text with ReSID item IDs. If you need to rebuild the ID mapping, also download
the category's 5-core interaction CSV.

### 2. Representation and SID Construction

```bash
python -m preprocessing.text.encode --config configs/bp.json --device cuda:0
python -m preprocessing.famae.train --config configs/bp.json --device cuda:0
python -m preprocessing.graph.train --config configs/bp.json --device cuda:0
python -m preprocessing.sid --config configs/bp.json
```

Text representations use Sentence-T5-xxl followed by feature standardization.
FAMAE learns item and side-information embeddings with multi-field masking.
Node2Vec learns graph representations from the directed, IUF-weighted item graph.
GAOQ independently quantizes each representation space into a three-token SID.
The item mapping is shared across all artifacts, with row zero reserved for padding.

Outputs are stored under `runs/Baby_Products/preprocessing/`. Model inputs are
assembled into `runs/Baby_Products/prepared/assets.pt`.

### Dense Representations

By default, G2 uses Node2Vec graph embeddings for dense refinement, and
the re-ranker uses Sentence-T5 text embeddings for historical items and
candidates. Each entry in `dense_source` accepts `graph` or `text`:

```json
{
  "dense_source": {
    "generator": "graph",
    "ranker": "text"
  }
}
```

The three SID views and G1 are unchanged. After switching the generator
source, run `python -m pipeline.run --config configs/bp.json --from-stage g2 --device cuda:0`
to train G2, rebuild candidates, and train both ranking stages. If only the
ranker source changes, start at `--from-stage r1` to reuse the candidate cache.
R2 uses the same frozen item embeddings as R1.

### 3. Generation

```bash
python -m pipeline.generator.run --config configs/bp.json --device cuda:0
```

| Stage | Operation |
| --- | --- |
| `g1` | Train the three-view SID-only ITV generator |
| `g2` | Initialize from the validation-selected G1 checkpoint and refine SID inputs with frozen item embeddings |
| `cache` | Decode 50 candidates per view and cache candidate unions and SID matching features |

Candidates are generated from the validation-selected G2 checkpoint and cached
for re-ranking.

### 4. Re-Ranking and Evaluation

```bash
python -m pipeline.ranking.run --config configs/bp.json --device cuda:0
```

| Stage | Operation |
| --- | --- |
| `r1` | Train history-conditioned item relevance using frozen item embeddings |
| `r2` | Freeze the base ranker and train the SID-evidence encoder and additive adapter |
| `evaluate` | Evaluate CVGR2-SUM and CVGR2 using test R@5, R@10, N@5, and N@10 |

Generation and ranking have independent models, data loaders, training loops,
and evaluation routines. Ranking reads the exported candidate cache without
loading or executing the generator.

### Training Configuration

The ten dataset configurations use the following optimization settings:

| Stage | Maximum epochs | Batch size | Learning rate | Warmup epochs |
| --- | ---: | ---: | ---: | ---: |
| G1 | 500 | 2048 | 0.005 | 5 |
| G2 | 200 | 2048 | 0.001 | 3 |
| R1 | 50 | 256 | 0.001 | 1 |
| R2 | 30 | 256 | 0.001 | 1 |

Both entry points accept `--stage` for running one stage. To continue the complete
workflow after a completed stage, specify the next stage, for example:

```bash
python -m pipeline.run --config configs/bp.json --from-stage g1 --device cuda:0
```

### Outputs

The default graph/text configuration produces the following layout.
Switching G2 to text places its outputs directly under the dataset directory.
Switching the ranker to graph places R1, R2, and the final report under
`graph_ranker/` within the selected generator's output directory.

```text
runs/Baby_Products/
  logs/                     Stage logs and configuration snapshots
  preprocessing/
    text/                   Standardized embeddings and scaler
    famae/                  Selected model, embeddings, and training history
    graph/                  Graph, selected model, embeddings, training history
    sid/                    SID maps and quantization metadata
  prepared/assets.pt        Aligned SID maps and frozen dense representations
  g1/                       SID-only checkpoint and training history
  graph_generator/
    logs/                   G2, cache, and ranking logs
    g2/                     Refined-generator checkpoint and training history
    cache/{train,valid,test}/  Generated candidates and matching features
    r1/                     History-only checkpoint and training history
    r2/                     LBF re-ranker checkpoint and training history
    test_metrics.json       Final test metrics
```

Generator checkpoints are selected by validation SumProb R@10; re-ranker
checkpoints are selected by validation R@10. In re-ranker validation and testing,
targets absent from the candidate set count as misses. All metrics are reported
as percentages.

## Main Results

The paper reports a **23.06% relative improvement in mean Recall@10** over
ReSID across ten Amazon Reviews 2023 datasets ([Table 1](https://arxiv.org/pdf/2612.35385#page=5)).
**CVGR2-SUM** ranks items by summing their scores across decoders.
**CVGR2** applies the history-aware re-ranker to the merged candidate set.

The table reports R@10 (%). Sequential baselines use item-side information.
Avg. Gain is the relative improvement of CVGR2 over each
method in mean R@10 across the ten datasets. Best results are **bold** and
second-best results are <u>underlined</u>.

| Method | MI | VG | IS | BP | ACS | SO | TG | HH | BPC | BK | Avg. Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HGN | 4.6886 | 5.4091 | 3.2148 | 2.7780 | 2.7142 | 1.9707 | 1.9291 | 2.0159 | 2.1948 | 3.9676 | +104.64% |
| SASRec | 6.3905 | 9.1364 | 5.3782 | 4.2475 | 4.6368 | 3.1899 | 4.0110 | 2.8745 | 3.3985 | 6.2910 | +27.53% |
| BERT4Rec | 6.1357 | 8.7932 | 4.8756 | 3.8952 | 4.3878 | 2.8641 | 3.5623 | 2.7350 | 3.1184 | 5.6425 | +37.36% |
| S<sup>3</sup>-Rec | 6.1085 | 8.4322 | 4.4140 | 3.8595 | 4.2022 | 2.9693 | 3.3820 | 2.7416 | 3.2168 | 6.3910 | +38.24% |
| TIGER | 5.9190 | 8.8383 | 4.6028 | 4.0583 | 4.4620 | 2.7946 | 3.2183 | 2.7617 | 2.9882 | 4.0820 | +44.53% |
| LETTER | 6.2282 | 9.1442 | 4.8166 | 4.1582 | 4.6396 | 2.8844 | 3.4012 | 2.7704 | 3.1513 | 4.5707 | +38.09% |
| EAGER | 5.2274 | 8.6333 | 4.0567 | 3.3053 | 3.7491 | 2.3618 | 2.8914 | 2.2323 | 2.6510 | 4.9719 | +57.68% |
| ETEGRec | 5.7880 | 8.6875 | 3.9300 | 3.6881 | 3.8885 | 2.3611 | 2.6966 | 2.2890 | 2.7418 | 2.8423 | +62.41% |
| LIGER | 6.6107 | 9.6052 | 4.9808 | 4.1988 | 4.3261 | 2.8716 | 3.4089 | 2.3489 | 3.0058 | 2.5024 | +44.09% |
| ReSID | 6.4465 | 9.2664 | 5.1173 | 4.4072 | 4.8498 | 3.2309 | 3.9247 | 3.1703 | 3.5733 | 7.3707 | +23.06% |
| CVGR2-SUM | **6.9530** | <u>9.9313</u> | **5.4181** | <u>4.7149</u> | <u>5.3648</u> | <u>3.5769</u> | <u>4.5406</u> | <u>3.3861</u> | <u>3.9225</u> | <u>8.6569</u> | +11.92% |
| CVGR2 | <u>6.8936</u> | **11.4650** | <u>5.3805</u> | **5.1350** | **5.9505** | **3.9725** | **5.5959** | **3.8887** | **4.4748** | **10.4410** | -- |

## Citation

If you use CVGR2 in your research, please cite our paper:

```bibtex
@misc{zhang2026cvgr2,
  title         = {Exploiting Complementary Item Information for Generative Recommendation},
  author        = {Zhongjin Zhang and Cong Fu and Jiazhi Xia},
  year          = {2026},
  eprint        = {2612.35385},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  url           = {https://arxiv.org/abs/2612.35385}
}
```

## Acknowledgements

The Transformer components are adapted from
[Hugging Face Transformers](https://github.com/huggingface/transformers).
