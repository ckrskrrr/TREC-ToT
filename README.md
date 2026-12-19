# Tip-of-the-Tongue Movie Search

Find a movie from a half-remembered plot description. This project combines a
self-built BM25 index, dense passage retrieval, query rewriting, soft metadata
filters, title guesses matched against the index, and LLM re-ranking. Results
show the matched passage so users can see why a movie was retrieved.

## Results

Final system results on the 150-query TREC-ToT development split:

| System | MRR | Success@1 | Success@10 |
|---|---:|---:|---:|
| Hybrid retrieval, no LLM | 0.130 | 9% | 17% |
| Closed-book LLM, no retrieval | 0.205 | 17% | 27% |
| **Full system** | **0.384** | **35%** | **45%** |

These are results on the development split, not a held-out test-set score.
Detailed experiment tables are in [`results/`](results/).

## Requirements

- Python 3.11 or newer
- TREC-ToT 2023 data (not included in this repository)
- A Gemini API key for LLM features; Groq and TMDB keys are optional
- A CUDA-capable GPU is recommended for building the dense index; CPU may work
  but can take considerably longer

Install PyTorch for your hardware first, following the
[official PyTorch instructions](https://pytorch.org/get-started/locally/), then
install the project:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Data and indexes

The raw dataset is approximately 4 GB and is deliberately excluded from Git.
Obtain TREC-ToT 2023 separately and place it in `TREC-TOT/`, with this layout:

```text
TREC-TOT/
├── corpus.jsonl
├── train/
│   ├── queries.jsonl
│   └── qrel.txt
└── dev/
    ├── queries.jsonl
    └── qrel.txt
```

Set `TOT_RAW_DIR` if the dataset is stored elsewhere. Derived data and indexes
are written outside the repository to `C:\trec-tot-data` by default; override
that location with `TOT_DATA_DIR`. An ASCII-only data path is recommended on
Windows.

Build the data and the indexes used by the final pipeline:

```powershell
python scripts/build_slim.py
python scripts/build_passages.py --words 150 --stride 75
python scripts/build_bm25.py --tag doc
python scripts/build_dense.py --tag 150_75 --model BAAI/bge-base-en-v1.5
```

Indexing requires substantial time, memory, and disk space. The dense-index
step downloads the embedding model if it is not already available.

## Run the demo

Copy `.env.example` to `.env` and add your own API keys. Never commit `.env` or
share its contents. `GEMINI_API_KEY` enables LLM features;
`GROQ_API_KEY` and `TMDB_API_KEY` are optional.

```powershell
Copy-Item .env.example .env
python scripts/serve.py
```

Open <http://127.0.0.1:8000>. The indexes must have been built first. The LLM
can be disabled in the interface to use retrieval without an API call.

## Tests

```powershell
python -m pytest
```

## Repository contents

- `src/totsearch/` — retrieval, indexing, LLM integrations, evaluation, and web app
- `scripts/` — corpus/index builders, experiments, analysis, and demo launcher
- `tests/` — unit tests
- `results/` — compact experiment summaries
- `presentation/` — project presentation and demo materials

The repository does not include the raw dataset, generated indexes, or API
credentials. The project's original code is MIT-licensed (see [`LICENSE`](LICENSE)).
That license does not grant rights to the TREC-ToT dataset or other third-party
materials; check their terms before reusing dataset-derived files included here.
