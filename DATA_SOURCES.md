# Data sources

## Primary dataset: TCGA PANCAN HiSeq extract (UCI dataset 401)

* **Dataset:** "gene expression cancer RNA-Seq", UCI Machine Learning Repository,
  dataset 401. Creator Samuele Fiorini, donated 2016. DOI
  [10.24432/C5R88H](https://doi.org/10.24432/C5R88H). UCI describes it as a random
  extraction of the TCGA PANCAN HiSeq data; original source Synapse `syn4301332`.
* **Underlying project:** Weinstein JN et al., The Cancer Genome Atlas Pan-Cancer
  analysis project. *Nat Genet* 2013;45:1113-1120.
  [doi:10.1038/ng.2764](https://doi.org/10.1038/ng.2764).
* **Licence:** UCI distributes dataset 401 under CC BY 4.0 (redistribution allowed with
  attribution). Raw data are still kept out of this repository.

### How we obtain it

UCI and Synapse are not reachable from the build environment, so
`scripts/download_data.py` fetches a GitHub copy pinned to one commit:

* Repository `smoothy100x/StatLearn`, commit
  `5b2ce849092a2518927b0951c92dd96c7b68ac98`, folder `TCGA-PANCAN-HiSeq/`.
* That repository has no licence of its own. We rely on UCI's CC BY 4.0 terms and
  attribute UCI/Fiorini 2016 and Weinstein et al. 2013, not the mirror.

| File | SHA-256 |
|---|---|
| `data.csv.gz` (download) | `26fde7d6e2b42f3d11a41cc2db523018c0ac39c2ff08f80cd6255ebf3682f030` |
| `data.csv` (decompressed, 206,186,150 bytes) | `e3e7eff51f4a5fe5f121fb183c09786c767c755ef10d1c7b3ce3c193a7082ca9` |
| `labels.csv` (12,713 bytes) | `e1653ccf5a630deb3b953ccac5a8b331b89adc5433e5d2d3444c1fc01d79e7aa` |

### What `tumor-origin validate-data` checks (all passed on 2026-12-14)

* 801 samples x 20,531 gene columns, unique sample ids and gene names.
* All values numeric and finite (no missing values).
* Labels align one-to-one with expression rows.
* Classes exactly {BRCA, COAD, KIRC, LUAD, PRAD} with counts BRCA 300, KIRC 146,
  LUAD 141, PRAD 136, COAD 78.
* File SHA-256 values match the table above.

### Not verified

* UCI publishes no checksum, so byte-identity with the original UCI tarball is
  unproven. Re-download from UCI on an open network and compare the `data.csv` hash.
* Class imbalance (BRCA 37.5%, COAD 9.7%) means splits must be stratified and metrics
  macro-averaged.
