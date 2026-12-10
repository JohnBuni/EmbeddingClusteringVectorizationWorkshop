# Embedding, Clustering, and Vectorization Workshop — Project Documentation

## Project Overview

This project investigates traditional word embedding architectures, distributional semantics, vectorization, hierarchical clustering, and application-specific embedding evaluation.

The workshop implements and compares three word embedding architectures using a shared textual corpus:

- Word2Vec Continuous Bag of Words (CBOW)
- Word2Vec Skip-gram
- Global Vectors for Word Representation (GloVe)

The primary application investigated is **semantic query expansion**, in which semantically related words are retrieved to supplement an original search query.

## Course Information

- **Course:** Machine Learning Programming
- **Assignment:** Embedding, Clustering, and Vectorization Workshop

## Name/Student ID

John Buni - 9115726

## Project Objectives

- Acquire and analyze a real-world textual corpus.
- Develop a reproducible natural language preprocessing pipeline.
- Construct a shared frequency-filtered vocabulary.
- Train predictive CBOW and Skip-gram word embeddings.
- Construct a sparse word co-occurrence matrix.
- Investigate hierarchical clustering of selected words.
- Implement and train a count-based GloVe embedding model.
- Evaluate semantic similarity and discrimination.
- Investigate embedding space geometry and frequency-dependent behavior.
- Compare embedding architectures using task-specific evaluation metrics.
- Recommend an embedding architecture for semantic query expansion.

## Dataset

### Brown Corpus

The Brown Corpus is a collection of historical written American English developed at Brown University by W. Nelson Francis and Henry Kučera.

The corpus contains multiple textual genres, including news, fiction, government, religion, scientific writing, and popular literature.

The dataset is acquired programmatically using the Natural Language Toolkit (NLTK).

| Dataset Characteristic | Value |
|---|---:|
| Documents | 500 |
| Textual Categories | 15 |
| Original Token Occurrences | 1,161,192 |
| Sentences | 57,340 |
| Unique Raw Tokens | 56,057 |
| Normalized Sentences | 56,833 |
| Normalized Token Occurrences | 1,005,119 |
| Normalized Vocabulary | 47,678 |
| Token Occurrences Covered by Shared Vocabulary | 949,775 |
| Final Shared Vocabulary | 13,945 |
| Normalized Vocabulary Coverage | 29.25% |
| Normalized Token Coverage | 94.49% |

### Dataset Sources

- [NLTK Brown Corpus Information](https://www.nltk.org/book/ch02.html)
- [Brown Corpus Download](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip)
- [Official Dataset Metadata](https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/brown.xml)

### Dataset License

The Brown Corpus may be used for non-commercial purposes according to the official NLTK dataset metadata.

The dataset is used exclusively for educational experimentation in this workshop.

Raw dataset files are not included in this repository. The notebook checks for an available NLTK Brown Corpus and downloads it only when needed, using the local `data/nltk_data/` directory for the download.

[NLTK Dataset Licensing Information](https://github.com/nltk/nltk_data/blob/gh-pages/DATASET-LICENSES.md)

## Methodology

### Natural Language Preprocessing

The preprocessing pipeline includes:

1. Corpus acquisition.
2. Document and sentence collection.
3. Exploratory data analysis.
4. Text cleaning.
5. Demonstrate regular-expression tokenization on sample text and a reconstructed Brown sentence; use the corpus-provided tokens for model training.
6. Lowercase normalization.
7. Word frequency analysis.
8. Frequency-based vocabulary filtering.
9. Shared vocabulary construction.

Stopwords are retained to preserve contextual information. Tokens are lowercased and retained if they contain an alphabetic character; punctuation-only and numeric-only tokens are removed. Stemming and lemmatization are not applied. Sentence boundaries are preserved, apart from removing sentences that become empty. The regex demonstration illustrates tokenization without changing the training corpus.

A minimum word frequency threshold of five occurrences is used to establish the shared embedding vocabulary. It retains 13,945 of 47,678 normalized word types (29.25%) while covering 94.49% of normalized token occurrences.

### Word2Vec

Two predictive Word2Vec architectures are trained using Gensim.

**CBOW:** Predicts a target word using surrounding contextual words.

**Skip-gram:** Predicts surrounding contextual words using a target word.

Both architectures generate dense 100-dimensional word representations using negative sampling, frequent-word subsampling, dynamic context windows and one training worker.

### Word Co-occurrence and Clustering

A symmetric, distance-weighted word co-occurrence matrix is constructed with an inverse-distance weight of 1/d for words up to five positions apart, within the same sentence. Only shared-vocabulary words form matrix entries; excluded words still occupy their original positions in the normalized sentence.

The 13,945 × 13,945 float32 CSR matrix contains 2,275,806 nonzero entries and is 98.83% sparse. Its storage is 17.42 MiB versus 741.82 MiB for a dense float32 matrix, a 97.65% reduction in matrix storage (not peak process memory).

Positive Pointwise Mutual Information (PPMI) reweights the observed relationships, leaving 1,898,139 nonzero entries. Average-linkage hierarchical clustering with cosine distance explores 35 selected words, producing seven groups in the reported exploratory result. The dendrogram is not a supervised classification result.

### GloVe

A count-based GloVe model is implemented using global word co-occurrence statistics and a weighted logarithmic regression objective.

The NumPy implementation trains target and context embeddings and bias terms from scratch using mini-batch AdaGrad. It includes finite-difference gradient checks, loss monitoring, and artifact persistence. The final vectors are the element-wise sum of target and context vectors, exported as Gensim KeyedVectors for consistent comparison. Optimizer accumulator states are not saved, so the saved parameters are intended for reuse and inspection, not an exact training restart.

The mean half-weighted squared training loss decreased from 0.031840 to 0.007116 over 25 epochs (77.65% reduction). This indicates progress on the training objective, not necessarily semantic retrieval quality.

### Embedding Evaluation

The embedding architectures are evaluated using:

- Vocabulary and token coverage.
- Frequency-dependent vector magnitude analysis.
- Related and contrasting word-pair similarity.
- Semantic discrimination gaps.
- ROC-AUC.
- Random-pair cosine similarity.
- Embedding space anisotropy.
- Nearest-neighbor retrieval.
- Retrieved word frequency analysis.
- Top-K neighbor agreement.
- Semantic query expansion precision.
- Principal component analysis.

## Experimental Configuration

| Parameter | Value |
|---|---:|
| Random Seed | 42 |
| Embedding Dimensions | 100 |
| Maximum Context Window Size | 5 |
| Minimum Word Frequency | 5 |
| Shared Vocabulary Size | 13,945 |
| CBOW Epochs | 20 |
| Skip-gram Epochs | 20 |
| GloVe Epochs | 25 |
| GloVe Batch Size | 4,096 |
| GloVe Learning Rate | 0.05 |
| GloVe Weighting Threshold (x_max) | 100 |
| GloVe Weighting Exponent (alpha) | 0.75 |
| Word2Vec Training Workers | 1 |
| Word2Vec Negative Samples | 5 |
| Word2Vec Subsampling Threshold | 0.001 |
| Word2Vec Initial / Minimum Learning Rate | 0.025 / 0.0001 |
| Evaluation Queries | 10 |
| Semantic Evaluation Word Pairs | 40 |

## Experimental Results

### Consolidated Model Comparison

These values describe the completed clean-environment experiment recorded in the notebook, with fully judged retrieval candidates. The reported model-quality metrics reproduced those of the original experiment at the displayed precision; training times changed. Results are not guaranteed to be identical in future runs.

| Evaluation Metric | CBOW | Skip-gram | GloVe |
|---|---:|---:|---:|
| Vocabulary Size | 13,945 | 13,945 | 13,945 |
| Embedding Dimensions | 100 | 100 | 100 |
| Matrix Memory (MiB) | 5.32 | 5.32 | 5.32 |
| Training Time (Seconds; GloVe epoch sum) | 25.12 | 76.34 | 268.22 |
| Vocabulary Coverage | 29.25% | 29.25% | 29.25% |
| Token Coverage | 94.49% | 94.49% | 94.49% |
| Query Coverage | 100% | 100% | 100% |
| Mean Related Similarity | 0.4616 | 0.4352 | 0.5745 |
| Mean Contrasting Similarity | 0.0426 | 0.1485 | 0.2399 |
| Semantic Discrimination Gap | **0.4190** | 0.2867 | 0.3346 |
| Semantic ROC-AUC | 0.9725 | **0.9775** | 0.7225 |
| Mean Nearest-Neighbor Similarity | 0.6260 | 0.5893 | 0.9195 |
| Median Retrieved Word Frequency | 79.50 | 11.00 | 152.00 |
| Precision@5 | **64.00%** | 56.00% | 14.00% |
| Precision@10 | **55.00%** | 49.00% | 15.00% |
| Selected Words PCA Variance | 27.53% | 16.61% | 53.16% |
| Task-Specific Ranking | **1** | 2 | 3 |

The complete notebook contains an expanded comparison of 25 quantitative evaluation metrics.

### Principal Findings

- CBOW achieved the highest semantic query expansion precision at both evaluated retrieval depths.
- Skip-gram achieved the highest semantic ROC-AUC.
- GloVe produced high nearest-neighbor cosine similarity but comparatively low semantic relevance. Its first ten principal components explained 96.64% of full-vocabulary normalized-vector variance (versus 49.19% for CBOW and 40.82% for Skip-gram), indicating strong concentration in a few directions. High similarity is not evidence of high relevance.
- Skip-gram retrieved lower-frequency words on average; CBOW achieved the strongest mean semantic discrimination gap. PCA of the 80 selected words is a lossy visualization, not a standalone measure of embedding quality.
- CBOW required the shortest recorded training duration.
- All three embedding matrices required identical storage capacity.

Word2Vec timings measure the model training calls and exclude vocabulary construction. The consolidated GloVe figure sums epoch durations (268.22 seconds); the full optimization loop took 268.28 seconds, excluding co-occurrence construction and training-data preparation. Differences in epochs, context sampling, objectives, and implementation limit direct computational efficiency comparisons. All final matrices occupy approximately 5.32 MiB, excluding model metadata and training state.

### Recommended Model

**CBOW is recommended for the evaluated semantic query expansion use case.**

CBOW achieved:

- Precision@5: 64.00%
- Precision@10: 55.00%
- Semantic ROC-AUC: 0.9725
- Semantic discrimination gap: 0.4190

CBOW exceeded Skip-gram by eight percentage points and GloVe by 50 percentage points at Precision@5 (and by six and 40 percentage points, respectively, at Precision@10). It retrieved 32 relevant top-five candidates across 50 retrievals. Five expansion terms are a reasonable starting point in this experiment, not a universally optimal cutoff.

The model recommendation is specific to the selected dataset, preprocessing pipeline, training configurations, and ten evaluation queries. Ranking prioritizes Precision@5, then Precision@10, with semantic ROC-AUC as a final tie-breaker; the other metrics provide context. If a new run contains unjudged neighbors, the ranking is provisional until those judgments are completed.

## Repository Structure

```text
EmbeddingClusteringVectorizationWorkshop/
│
├── EmbeddingClusteringVectorizationWorkshop.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   └── PROJECT_DOCUMENTATION.md
├── evaluation/
│   ├── precision_per_query.csv
│   ├── precision_summary.csv
│   └── relevance_assessment.csv
├── data/       # Generated locally
├── models/     # Generated locally
└── .venv/      # Local Python virtual environment
```

Dataset files, generated model artifacts, virtual environments, and temporary cache files are excluded from version control.

## Installation and Setup

### Prerequisites

- Python 3.13.1 (the recorded experiment environment)
- Git
- Visual Studio Code with Python and Jupyter extensions, or another Jupyter-compatible environment
- An internet connection for installing dependencies and downloading the dataset

### 1. Clone the Repository

```bash
git clone https://github.com/JohnBuni/EmbeddingClusteringVectorizationWorkshop.git
cd EmbeddingClusteringVectorizationWorkshop
```

### 2. Create a Virtual Environment

Windows PowerShell, using the Python 3.13 launcher:

```powershell
py -3.13 -m venv .venv
```

On macOS or Linux, use the installed Python 3.13 interpreter (for example, `python3.13 -m venv .venv`).

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The pinned dependency list records the Windows Python 3.13 environment; exact package availability may differ on other platforms.

### 5. Register the Jupyter Kernel (Optional)

If the virtual environment is not already selectable in your notebook editor, register it explicitly:

```bash
python -m ipykernel install --user --name embedding-workshop --display-name "Python (Embedding Workshop)"
```

### 6. Execute the Notebook

Open:

`EmbeddingClusteringVectorizationWorkshop.ipynb`

Select the project virtual environment or registered Jupyter kernel.

Run all notebook cells sequentially from the project root directory.

The notebook handles dataset acquisition, preprocessing, model training, artifact generation, evaluation, and visualization. No pretrained embedding download or GPU is required. Keep the committed relevance reference in the evaluation directory; see the Evaluation Artifacts section for how to complete new judgments.

## Notebook Organization

| Section | Description |
|---|---|
| 1 | Introduction |
| 2 | Environment Setup and Reproducibility |
| 3 | Dataset Acquisition |
| 4 | Exploratory Data Analysis |
| 5 | NLP Preprocessing Pipeline |
| 6 | Word2Vec — CBOW and Skip-gram |
| 7 | Co-occurrence and Hierarchical Clustering |
| 8 | GloVe Training |
| 9 | Embedding Evaluation and Comparison |
| 10 | Conclusions |
| 11 | References |

## Technologies

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- NLTK
- Gensim
- tqdm
- Jinja2
- IPykernel and IPython (notebook execution and display)

## Reproducibility

The experimental workflow uses controlled random seeds, shared vocabulary construction, consistent embedding dimensionality, documented training configurations, and systematic validation checks.

The software versions used during experimentation are recorded in the notebook.

The workflow was re-executed in a separate project directory using a newly created Windows Python 3.13.1 virtual environment and the pinned dependencies. Dependency installation and `pip check` succeeded. Only the notebook and requirements file were copied into the test directory; no previously generated project data, models or evaluation artifacts were carried over. All 168 code cells executed sequentially (1–168) without recorded errors, all 17 consolidated comparison validation checks passed, and the previous `tqdm` notebook-widget compatibility warning was absent. The original relevance judgments were reconstructed from the embedded reference, with all 278 unique retrieved query-neighbor pairs judged.

The reported corpus statistics and model-quality metrics matched the original experiment at the displayed precision. The combined recorded training time (using the GloVe epoch sum) was 369.68 seconds, compared with 333.13 seconds originally. NLTK may have reused an existing global Brown Corpus cache, so this test does not independently verify downloading the corpus from scratch. It also does not establish bitwise equality of model artifacts.

Training durations and numerical results may vary across hardware, software environments, and independent training runs. Single-worker Word2Vec and fixed random seeds improve repeatability but do not guarantee identical vectors or rankings. The recorded notebook outputs describe the successful clean-environment experiment; restart the kernel and run all cells in order to reproduce the workflow in another environment.

## Limitations

- Relatively small historical English corpus.
- Exclusion of low-frequency vocabulary entries.
- Static word representations that cannot distinguish context-specific meanings.
- Limited semantic evaluation samples.
- Subjective, AI-assisted binary relevance assessments of a pooled candidate set, rather than an independently validated benchmark.
- Cosine similarity and low-dimensional PCA do not establish the quality of actual document retrieval.
- No exhaustive hyperparameter optimization.
- No repeated-run statistical uncertainty analysis.
- No independent end-to-end document retrieval evaluation.

The experimental findings do not establish universal superiority of any embedding architecture.

## Future Work

Future extensions may incorporate larger contemporary corpora, hyperparameter optimization, independent relevance annotations, repeated training runs, embedding space postprocessing, contextual embeddings, and complete information retrieval system evaluation.

## Evaluation Artifacts

The repository includes exported evaluation artifacts to support experimental transparency and reproducibility.

| File | Description |
|---|---|
| `evaluation/precision_per_query.csv` | Query-level semantic retrieval precision |
| `evaluation/precision_summary.csv` | Consolidated precision results for each model |
| `evaluation/relevance_assessment.csv` | Persistent binary relevance reference, keyed by Query and Neighbor |

The original evaluation pools 300 retrieval observations (three models × ten queries × ten neighbors) into 278 unique query-neighbor pairs: 104 relevant and 174 irrelevant. Model identities, ranks, and similarity scores are excluded from the candidate assessment table. The original binary judgments are AI-assisted and use the same rubric for all models; meaningful domain associations and contrasts may be relevant, while generic function words and unrelated associations are not.

Precision@K is computed per query at K = 5 and 10, then macro-averaged across ten queries. These judgments measure expansion-term relevance, not improvements in end-to-end search ranking.

### Relevance judgments on a new run

The notebook loads the existing relevance reference if present, or reconstructs the original labeled pool from the embedded reference when the file is absent. It never automatically treats a previously unseen query-neighbor pair as irrelevant.

If a new training run retrieves previously unjudged pairs:

1. Inspect `evaluation/pending_relevance_assessment.csv`, which contains the new pairs with missing relevance labels.
2. Review them using the rubric in Section 9.7.3.1. Assign 1 for relevant and 0 for irrelevant.
3. Append the reviewed rows to `evaluation/relevance_assessment.csv`, keeping its `Query`, `Neighbor`, and `Relevant` columns and preserving all existing judgments. Each pair must be unique.
4. With the trained models still available in the active kernel, rerun the notebook from Section 9.7.3 (Pooled Relevance Assessment) through the end of the evaluation. Alternatively, restart and run all cells sequentially; retraining may introduce additional new neighbors that need review.

With incomplete judgments, the notebook reports lower and upper precision bounds, judgment coverage and a provisional ranking. It writes separate `provisional_precision_per_query.csv`, `provisional_precision_summary.csv`, and `provisional_precision_bounds.csv` files in `evaluation/` without overwriting the original completed-run results or reference judgments.

When all returned candidates have valid judgments, the notebook regenerates the standard precision CSVs. Commit reviewed reference updates and corresponding complete evaluation results when appropriate; pending and provisional files are temporary review outputs, not finalized results. The original experiment's annotations are subjective and are not an independently validated benchmark.

## References

- Mikolov et al. (2013). [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781).
- Mikolov et al. (2013). [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546).
- Pennington, Socher, and Manning (2014). [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/).
- [Natural Language Toolkit](https://www.nltk.org/).
- [Gensim Word2Vec Documentation](https://radimrehurek.com/gensim/models/word2vec.html).
- Manning, Raghavan, and Schütze (2008). [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/).

Expanded academic and technical references are provided in Section 11 of the notebook.

## Acknowledgments

This project was developed as an educational assignment for the Machine Learning Programming course using instructor-provided workshop materials.

## Repository

https://github.com/JohnBuni/EmbeddingClusteringVectorizationWorkshop
