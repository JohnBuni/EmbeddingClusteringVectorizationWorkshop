# Embedding, Clustering, and Vectorization Workshop

## Overview

A Machine Learning Programming workshop investigating word embeddings, natural language preprocessing, vectorization, hierarchical clustering, and semantic query expansion.

Three embedding architectures are implemented and evaluated:

- Word2Vec CBOW
- Word2Vec Skip-gram
- GloVe

## Author

John Buni

## Dataset

The project uses the **Brown Corpus**, containing 500 documents, 15 textual categories, and approximately 1.16 million token occurrences.

- **Source:** [NLTK Brown Corpus](https://www.nltk.org/book/ch02.html)
- **Download:** [Brown Corpus Dataset](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip)
- **License:** Non-commercial use, as described in the [dataset metadata](https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/brown.xml).

## Results

| Metric | CBOW | Skip-gram | GloVe |
|---|---:|---:|---:|
| Precision@5 | **64%** | 56% | 14% |
| Precision@10 | **55%** | 49% | 15% |
| Semantic ROC-AUC | 0.9725 | **0.9775** | 0.7225 |
| Training Time (s; GloVe epoch sum) | **25.12** | 76.34 | 268.22 |

**Recommended model:** CBOW for the recorded, fully judged semantic query expansion experiment. Relevance judgments are subjective and AI-assisted; results and training times may vary on rerun.

**Reproducibility:** A fresh Windows Python 3.13.1 virtual environment using the pinned dependencies reproduced the reported model-quality metrics. All 168 code cells executed sequentially without errors, and all 17 consolidated validation checks passed.

## Getting Started

**Python version used:** 3.13.1

```powershell
git clone https://github.com/JohnBuni/EmbeddingClusteringVectorizationWorkshop.git
cd EmbeddingClusteringVectorizationWorkshop

py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Open the notebook in VS Code with the Python and Jupyter extensions, select the project virtual environment as the kernel, and run all cells from the repository root. NLTK reuses an available Brown Corpus cache or downloads the corpus if needed; models are trained and generated locally.

If a rerun retrieves previously unjudged neighbors, review the pending relevance assessments before interpreting the provisional precision scores. See the detailed documentation for this workflow.

## Project Documentation

- [Experimental Notebook](EmbeddingClusteringVectorizationWorkshop.ipynb)
- [Detailed Project Documentation](docs/PROJECT_DOCUMENTATION.md)
- [Evaluation Artifacts](evaluation/)
- [Python Dependencies](requirements.txt)

See the detailed documentation for methodology, configurations, results, limitations, references, and reproducibility instructions.

## Repository

https://github.com/JohnBuni/EmbeddingClusteringVectorizationWorkshop
