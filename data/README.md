# Data (not in the repository)

The 78 Standard Process Procedure (SPP) documents and the 35 labelled questions belong to Aalborg Portland.
They were supplied for this project and are not stored in this repository. Every file that holds their text
is listed in `.gitignore`.

To run the scripts, these files are needed in the working folder (see `setup_workdir.sh`):

| File or folder | What it is | Made by |
|---|---|---|
| the 78 `.docx` files | the SPP documents from Aalborg Portland | supplied |
| PDF copies of the `.docx` files | used only to check the heading numbers | `1_data_preparation/docx_to_pdf_batch.py` |
| `questions.csv` | the question sheet from Aalborg Portland | supplied |
| `md_out/` | one Markdown file per document, with computed heading numbers | `1_data_preparation/docx_to_markdown.py` |
| `chunks/chunks_heading_200w_notemplate.jsonl` | the 574 chunks used by every method (set B) | `2_chunking/chunk_spps.py` |
| `questions.jsonl` | the questions with labels and the dev/test split | `1_data_preparation/prepare_questions.py` with `overrides.csv` |
| `emb_*.npz` | saved chunk and question vectors of one embedding model | `3_retrieval/embed_chunks.py`, `3_retrieval/embed_llm.py` |
| `ranking_*.jsonl` | the saved ranking that the generator reads | `6_final_configuration/export_ranking.py` |

The run outputs that contain document text or generated answers (`gen_*.jsonl`, the grading sheets, the logs)
are kept with the project data, not here.
