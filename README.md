# SHM Chat

Code for the AAU 5th-semester project (DAKI) *SHM Chat*: a self-hosted retrieval system over 78 Danish
Standard Process Procedure (SPP) documents from Aalborg Portland. SHM are the first letters of the group
members' names.

SHM Chat takes an operator's question and shows the three best SPP sections with their document and section
number. It ranks chunks of the documents with BM25 and with the dense embedding model F2LLM-v2-1.7B, merges
the two rankings by reciprocal rank fusion (k = 60), re-orders the best 30 chunks with the reranker
BAAI/bge-reranker-v2-m3, and turns the ranked chunks into the three best sections. A generator
(Qwen3-14B, 4-bit) that writes an answer from these sections was tested as a comparison and is not part of
SHM Chat.

The report explains every step and choice. This repository holds the scripts and the result files behind it.

## Two things to know before reading the code

* **dev = validation.** The scripts call the 12 validation questions `dev` and the 23 test questions `test`.
* **SPPChat** is the name of the company's project and of last year's system. Some scripts and
  `final_config.txt` still use that name; they belong to SHM Chat.

## Folders

The folders follow the pipeline, from Word files to the final test run. The section numbers refer to the report.

| Folder | What is in it | Report |
|---|---|---|
| `1_data_preparation/` | Word to PDF (reference copies), Word to Markdown with computed heading numbers, check of the numbers against the PDFs, picture and shape counts, Word structure counts, matching the questions to documents and the dev/test split, the label check sheet, and `overrides.csv` (the seven label changes of Table 4.1) | 3.2, 4.2 |
| `2_chunking/` | the chunker (sets A to G) and the token-length check | 5.1 |
| `3_retrieval/` | embedding scripts (E5, BGE-M3 and the larger models), the BM25 grid search, the BM25-against-E5 comparison, the laptop timing, and the Slurm jobs for the cluster runs | 5.2–5.5, 6.2, 6.3 |
| `4_generation/` | the grading-sheet builder, the Slurm jobs for the generator runs, and the earlier versions of the generator script used for the runs of 2 and 5 December | 5.7, 6.4–6.6, Appendix A.2 |
| `5_abstention_checks/` | the score check and the removed-document check (validation questions only) | 6.3.1 |
| `6_final_configuration/` | **the files fixed before the test run**: the evaluation script (with the BM25 code and the hit rule), the ranking script, the generator script, the two test jobs, `final_config.txt`, their checksums and the test-run log | 6.7 |
| `7_results/` | result files behind the tables in Chapter 6 | Ch. 6 |
| `data/` | which data files are needed and why they are not here | – |

The main logic is in three files of `6_final_configuration/`:
`eval_retrieval.py` (BM25, dense, fusion, reranker, hit rule, metrics), `export_ranking.py` (saves the ranking
of the final retriever) and `generate_answers_v6.py` (sections from the ranking, the step to three sections,
the generator and the automatic checks).

## The files fixed before the test run

`final_files.sha256` was written on 8 December 2026 at 13:20, before the test ranking at 13:25
(`test_runs.log`). It holds the checksums of the five scripts and of `final_config.txt`. To check that the
files in this repository are the ones that produced the test result:

```bash
cd 6_final_configuration
sha256sum -c final_files.sha256          # every line must say OK
```

On Windows (PowerShell): `Get-FileHash <file> -Algorithm SHA256` and compare with the file.
These files must not be edited, not even their formatting, or the check fails.

## How to run

The scripts import each other and the jobs run them from one folder, so first copy them into one working folder:

```bash
bash setup_workdir.sh ~/sppchat          # Linux / cluster
```
```powershell
powershell -ExecutionPolicy Bypass -File setup_workdir.ps1 -Target C:\work\shm   # Windows / laptop
```

Then add the data files listed in `data/README.md`. Each script prints its own usage with `--help`.

**Laptop stage** (Windows, Python 3.12, `requirements-laptop.txt`):

```text
python docx_to_markdown.py --input <docx folder> --output md_out
python add_pages_from_pdf.py --md md_out --pdf <pdf folder>
python chunk_spps.py --input md_out --output chunks --strategy both --max-words 200                 # sets A and F
python chunk_spps.py --input md_out --output chunks --strategy heading --max-words 200 --skip-template   # set B (final); see --help for C, D, E, G
python prepare_questions.py --csv questions.csv --chunks chunks/chunks_heading_200w.jsonl --overrides overrides.csv --out questions.jsonl
python grid_bm25.py --questions questions.jsonl --chunks chunks/chunks_heading_200w_notemplate.jsonl
python embed_chunks.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl --model intfloat/multilingual-e5-large --query-prefix "query: " --passage-prefix "passage: " --out emb_e5large.npz
python eval_retrieval.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl --split dev --method hybrid --emb emb_e5large.npz --k1 2.0 --b 0.5 --prefix 5
```

**Cluster stage** (AAU AI-LAB, Slurm, one or more NVIDIA L4, Python 3.10, `requirements-cluster.txt`):

```text
sbatch f2llm_small.sh             # F2LLM-v2-1.7B vectors + dense run   (f2llm_14b.sh, harrier_27b.sh for the larger models)
sbatch rerank_job.sh              # dense and hybrid with the reranker over the top 30
sbatch stage2_retrieve.sh         # saves the dev ranking for the generator
sbatch stage2_gen.sh Qwen/Qwen3-14B s2_qwen_full full     # generator on the dev questions
```

The test questions can only be scored with `--final`, and every test run is written to `test_runs.log`.
The test set was scored once, on 8 December 2026, with `stage3_test_retrieve.sh` and `stage3_test_gen.sh`.
It must not be run again.

## Models

All models are used as published, without training. Revisions on the cluster (from the Hugging Face cache):

| Model | Role | Revision |
|---|---|---|
| codefuse-ai/F2LLM-v2-1.7B | dense retriever of SHM Chat | c5650fe0573b810008b5fbf79f51ff9bfa1f2e83 |
| BAAI/bge-reranker-v2-m3 | reranker of SHM Chat | 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e |
| Qwen/Qwen3-14B | generator (comparison) | 40c069824f4251a91eefaf281ebe4c544efd3e18 |
| codefuse-ai/F2LLM-v2-14B | compared embedder | 8be6125a8acb7c6e103ae8dcd754e098a6ddc90d |
| microsoft/harrier-oss-v1-27b | compared embedder | 0c0fc62f6d8af9e8604cb818c412301b103a0093 |
| utter-project/EuroLLM-22B-Instruct-2512 | compared generator | 8c6ed5c8d18527d9daed994f645032b86c53f0bb |
| intfloat/multilingual-e5-large, BAAI/bge-m3 | compared embedders (laptop) | not recorded |

## Results

| File | What it holds | Report |
|---|---|---|
| `7_results/results_laptop.csv`, `7_results/results_cluster.csv` | one line per retrieval run (tag, settings, Recall@k, MRR, nDCG@10 with 95% intervals) | Tables 6.1, 6.2, 6.6 |
| `7_results/grid_results.csv` | the 16 BM25 settings on the dev questions | Table 6.3 |
| `7_results/per_question/` | per run: rank of the first correct chunk for every dev question | Tables 6.1, 6.2 |
| `7_results/bm25_vs_e5_dev.csv` | where BM25 and E5 disagree, per dev question | 6.3 |
| `7_results/score_check_dev.csv` | top reranker scores and whether the correct section was in the top three | Table 6.4 |
| `7_results/timing.csv` | time per question for each method on the laptop (E5 stage) | – |
| `1_data_preparation/drawings_count.csv`, `docx_inspection.csv` | picture and shape counts, Word structure per document | 3.2.6, 4.2.3 |

The per-question files contain the question text. The repository is private for that reason.

## Not included

* The SPP documents, the questions and every output that holds their text (see `data/README.md`).
* The first corpus-analysis script with Pandoc (word, sentence and template-section counts in Section 3.2.1).
  It was not kept.
* Experiments and tools that are not part of the report, and the vectors and model files, which can be made again
  from the scripts.
