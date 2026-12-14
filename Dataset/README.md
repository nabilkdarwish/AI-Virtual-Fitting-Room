# Dataset

Preprocessed clothing catalog metadata and isolated studio garment imagery used by `04_Virtual_TryOn` and `05_Frontend_Backend`.

## Contents
- `Catalog/catalog_metadata.csv`: Filtered product attributes excluding excluded/non-wearable articles.
- `Catalog/catalog_metadata.json`: Runtime catalog manifest with paths to isolated PNG garment assets.
- `Catalog/HD_Studio/`: High-resolution isolated studio garments (`Men`, `Women`, `Boys`, `Girls`, and `Bottoms`) indexed in `hd_studio_catalog.json`.
- `Samples/`: Full-body sample studio photos (`male_sample_1.png`, `sample_boy_fullbody.jpg`) for offline/demo testing.

## Asset Counts
- **Standard Catalog:** 3,307 isolated garment images.
- **HD Studio Catalog:** 61 high-resolution studio images.
- **Total:** 3,368 catalog images.

Primary source: [Fashion Product Images Small](https://huggingface.co/datasets/ashraq/fashion-product-images-small), segmented using [SegFormer Clothes Parser](https://huggingface.co/mattmdjaga/segformer_b2_clothes) with manual verification.
