# Dataset Catalog Status

| Collection | Image Count | Description |
| :--- | ---: | :--- |
| Standard Catalog | 3,307 | Isolated clothing garments categorized by gender/age, article type, and color |
| HD Studio | 61 | High-resolution curated studio garments (tops, outerwear, kurtas, trousers, jeans, galabeya/dresses, kids) |
| **Total** | **3,368** | Active runtime catalog imagery |

## Files
- `Catalog/catalog_metadata.csv`: Cleaned apparel records.
- `Catalog/catalog_metadata.json`: Primary JSON manifest consumed by `GarmentLoader`.
- `Catalog/HD_Studio/hd_studio_catalog.json`: Manifest indexing the 61 HD Studio items with crop and body-length annotations.
- All JSON paths point to verified `.png` files under `Catalog/`.

Sources: [Fashion Product Images Small](https://huggingface.co/datasets/ashraq/fashion-product-images-small) and [SegFormer Clothes Parser](https://huggingface.co/mattmdjaga/segformer_b2_clothes).
