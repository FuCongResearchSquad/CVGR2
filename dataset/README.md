# Amazon Reviews 2023

Dataset (Hugging Face): [https://huggingface.co/datasets/PIIR/ReSID-dataset](https://huggingface.co/datasets/PIIR/ReSID-dataset)

The datasets and preprocessing protocol follow
[ReSID](https://github.com/FuCongResearchSquad/ReSID).
Choose either the raw Amazon Reviews 2023 workflow or the
[published ReSID splits](#use-the-resid-splits).

## Process Amazon Reviews 2023 from scratch

### Download

The workflow uses rating-only 5-core interactions and item metadata from the
[Amazon Reviews 2023 benchmark](https://amazon-reviews-2023.github.io/).

```bash
python -m dataset.download --config configs/bp.json
```

Alternatively, download the
[interaction CSV](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only/Baby_Products.csv.gz)
and [item metadata](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Baby_Products.jsonl.gz),
then place them in:

```text
dataset/raw/Baby_Products/
  Baby_Products.csv.gz
  meta_Baby_Products.jsonl.gz
```

Uncompressed `.csv` and `.jsonl` files with the same base names are also accepted.
For other categories, use the corresponding names listed in the root README.

### Processing

```bash
python -m dataset.process --config configs/bp.json
```

## Use the ReSID splits

This workflow keeps ReSID's train, validation, and test splits and structured
item features. CVGR2 joins Amazon product text to ReSID item IDs by `parent_asin`.

1. Download the [Baby Products Parquet files](https://huggingface.co/datasets/PIIR/ReSID-dataset/tree/main/Baby_Products/leave_one_out/dataset)
   into `dataset/raw/Baby_Products/leave_one_out/dataset/`, preserving the
   `train/`, `valid/`, `test/`, and `item_feature/` subdirectories.
2. Download the [Amazon product metadata](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Baby_Products.jsonl.gz)
   to `dataset/raw/Baby_Products/meta_Baby_Products.jsonl.gz`.
3. Import the splits using one of the following commands.

**First-time setup.** Download the [5-core interaction CSV](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only/Baby_Products.csv.gz)
to `dataset/raw/Baby_Products/Baby_Products.csv.gz`. CVGR2 uses these
interactions to reconstruct the item mapping, not to replace the published splits.

```bash
python -m dataset.process --config configs/bp.json \
  --resid dataset/raw/Baby_Products/leave_one_out/dataset
```

**With an existing mapping.** If you have the matching `pipeline_cache/item_id_mapping`
Parquet directory from ReSID preprocessing, skip the interaction CSV and supply
the mapping instead:

```bash
python -m dataset.process --config configs/bp.json \
  --resid dataset/raw/Baby_Products/leave_one_out/dataset \
  --item-mapping /path/to/pipeline_cache/item_id_mapping
```

The importer checks the store and category IDs against ReSID's item features
before writing to `dataset/processed/Baby_Products/`. Start with an unused
output directory. After either import, continue with text encoding:

```bash
python -m pipeline.run --config configs/bp.json --from-stage text --device cuda:0
```
