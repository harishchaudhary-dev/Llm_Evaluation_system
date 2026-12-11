# LLM Evaluation System

A compact evaluation lab for a single RAG pipeline: ask questions about a penguin PDF, score the answers with DeepEval, and compare saved evaluation runs in a Streamlit dashboard.

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![DeepEval](https://img.shields.io/badge/Evaluation-DeepEval-147D64)
![LangChain](https://img.shields.io/badge/RAG-LangChain-1C3C3C)
![OpenAI](https://img.shields.io/badge/Models-OpenAI-412991?logo=openai&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![uv](https://img.shields.io/badge/Packages-uv-DE5FE9)

This project evaluates one LangChain RAG pipeline against 20 question-and-answer pairs about [`pdfs/Penguins_ACL.pdf`](pdfs/Penguins_ACL.pdf). The only active RAG implementation is [`RAG1/`](RAG1). The [`versions/`](versions) folders hold saved evaluation runs and the scripts that produced them for that same pipeline. They are not separate RAG implementations.

![Streamlit dashboard comparing the saved evaluation runs](screenshots/Screenshot_1.png)

---

## Table of Contents

- [Goals and Scope](#goals-and-scope)
- [Architecture](#architecture)
- [Repository Structure](#repository-structure)
- [Saved Results](#saved-results)
- [Evaluation Methodology](#evaluation-methodology)
- [Getting Started](#getting-started)
- [Running Evaluations](#running-evaluations)
- [Dashboard](#dashboard)
- [Running a New Experiment](#running-a-new-experiment)
- [Design Decisions](#design-decisions)
- [Known Limitations](#known-limitations)
- [Cost and Performance](#cost-and-performance)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Project Map](#project-map)

---

## Goals and Scope

**This project is for:**

- Learning and demonstrating how to evaluate a RAG pipeline with LLM-judged metrics.
- Comparing retrieval settings (such as the number of retrieved chunks, `k`) across saved runs.
- Visualizing run-over-run metric changes in a lightweight dashboard.

**This project is not:**

- A broad benchmark. The dataset is 20 questions about one PDF, so treat the results as an evaluation-design exercise.
- A production RAG service. The vector store is in memory and rebuilt on import.

---

## Architecture

```mermaid
flowchart LR
    PDF[pdfs/Penguins_ACL.pdf] --> FR[file_reader.py<br/>PyMuPDF text blocks]
    FR --> IDX[indexing.py<br/>text-embedding-3-large<br/>InMemoryVectorStore]
    IDX --> TOOL[tools.py<br/>collecting_info retrieval tool]
    TOOL --> AGENT[agent.py<br/>LangChain agent, gpt-4o<br/>ask question]
    DS[eval_dataset.jsonl<br/>20 Q&A pairs] --> RUN[versions/vN/eval_runner*.py]
    AGENT --> RUN
    RUN --> RES[resultsN.jsonl<br/>answer + retrieved context]
    RES --> SCORE[versions/vN/eval_all_metrics*_fast.py<br/>DeepEval metrics]
    SCORE --> EVAL[evaluated_resultsN.jsonl]
    EVAL --> SUM[versions/vN/evaluation_summary*.py]
    SUM --> EXP[experiment_vN.jsonl<br/>averages over 20 cases]
    EXP --> DASH[dashboard.py<br/>Streamlit]
```

### The live RAG path

1. [`RAG1/file_reader.py`](RAG1/file_reader.py) extracts text blocks from the PDF with PyMuPDF.
2. [`RAG1/indexing.py`](RAG1/indexing.py) embeds the chunks with `text-embedding-3-large` and stores them in a LangChain `InMemoryVectorStore`.
3. [`RAG1/tools.py`](RAG1/tools.py) exposes a retrieval tool called `collecting_info`.
4. [`RAG1/agent.py`](RAG1/agent.py) builds a LangChain agent on `gpt-4o`, calls the retrieval tool, and returns a structured answer plus the retrieved context.
5. The runner scripts call the same `RAG1.agent.ask` function across all 20 dataset rows and save JSONL output.

### The evaluation path

Each run is a three-stage pipeline: **generate** (runner), **score** (metric script), **summarize** (summary script). Stages communicate through JSONL files, so you can re-score or re-summarize without regenerating answers.

---

## Repository Structure

| Path | Role |
| --- | --- |
| [`RAG1/`](RAG1) | The only active RAG implementation |
| [`pdfs/Penguins_ACL.pdf`](pdfs/Penguins_ACL.pdf) | Source document used for retrieval |
| [`eval_dataset.jsonl`](eval_dataset.jsonl) | 20 evaluation questions with expected answers |
| [`versions/v1/`](versions/v1), [`v2/`](versions/v2), [`v3/`](versions/v3) | Saved evaluation runs plus runner, scorer, and summary scripts |
| [`single_tests/`](single_tests) | Small DeepEval examples, one metric at a time |
| [`experiment_v1.jsonl`](experiment_v1.jsonl), [`experiment_v2.jsonl`](experiment_v2.jsonl), [`experiment_v3.jsonl`](experiment_v3.jsonl) | Root-level evaluation summaries (the dashboard reads these) |
| [`dashboard.py`](dashboard.py) | Streamlit dashboard for the three root-level summaries |

---

## Saved Results

Each root summary file holds **one JSON object**, despite the `.jsonl` extension. These are the checked-in averages over 20 cases:

| Summary file | Run label | Saved retriever `k` | Answer relevancy | Faithfulness | Context relevancy | Correctness |
| --- | --- | :-: | :-: | :-: | :-: | :-: |
| [`experiment_v1.jsonl`](experiment_v1.jsonl) | `experiment_v1_k3` | 3 | 0.988 | 1.000 | 0.733 | 0.900 |
| [`experiment_v2.jsonl`](experiment_v2.jsonl) | `experiment_v2_k1` | 3 | 1.000 | 1.000 | 0.781 | 0.915 |
| [`experiment_v3.jsonl`](experiment_v3.jsonl) | `experiment_v3_k2` | 3 | 1.000 | 1.000 | 0.787 | 0.890 |

> **Read these numbers carefully**
>
> - **Snapshots, not guarantees.** DeepEval metrics use LLM judges, so reruns can vary.
> - **Label vs. stored `k` mismatch.** The run labels for v2 (`k1`) and v3 (`k2`) do not match the `retriever_k` value stored in their summary files (3 for all three). The dashboard displays labels and `retriever_k` exactly as stored. Do not draw conclusions about the effect of `k` from these three runs until the labels and stored values are reconciled. See [Known Limitations](#known-limitations).
> - **Small sample.** With 20 cases, one question changing score can move an average noticeably. Differences of a few hundredths are within plausible noise.

---

## Evaluation Methodology

| Metric | DeepEval implementation | What it checks | Main inputs |
| --- | --- | --- | --- |
| Answer relevancy | `AnswerRelevancyMetric` | Whether the answer addresses the question | Question, actual answer |
| Faithfulness | `FaithfulnessMetric` | Whether the answer is supported by the supplied context | Actual answer, retrieval context |
| Context relevancy | `ContextualRelevancyMetric` | Whether the retrieved context is useful for the question | Question, retrieval context |
| Correctness | `GEval` | Whether the answer is factually correct against the expected answer | Actual answer, expected answer |

- The metric scripts use a **0.7 threshold**.
- The `*_fast.py` scripts batch the evaluation through `deepeval.evaluate(...)` and write the scored JSONL files.
- Answer relevancy, faithfulness, and context relevancy are **reference-free** (no ground truth needed). Correctness is the only metric that uses the expected answer.

### How to read the metrics together

| Pattern | Likely meaning |
| --- | --- |
| High faithfulness, low context relevancy | The model sticks to what it retrieved, but retrieval pulls in noise. Look at chunking and `k`. |
| Low faithfulness, high correctness | The model may be answering from parametric knowledge instead of the retrieved context. |
| High context relevancy, low correctness | Retrieval works. Look at the prompt or the generation step. |

---

## Getting Started

### Requirements

| Requirement | Why |
| --- | --- |
| Python 3.12+ | Required by [`pyproject.toml`](pyproject.toml) |
| [`uv`](https://docs.astral.sh/uv/) | Installs and runs the locked environment |
| OpenAI API key | Needed for embeddings, answer generation, and DeepEval judge calls |

### Install

From the repository root:

```bash
uv sync
```

### Inspect a saved run (no API calls)

```bash
cd versions/v2
uv run python evaluation_summary2.py
cd ../..
```

Repeat the same pattern in `versions/v1` or `versions/v3` to summarize another saved run.

### Configure credentials

Create a `.env` file in the repository root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

Make sure `.env` is listed in `.gitignore` so the key is never committed.

---

## Running Evaluations

### Single-metric examples

```bash
uv run --env-file .env python single_tests/test_single_eval_answer_relevancy.py
uv run --env-file .env python single_tests/test_single_eval_faithfulness.py
uv run --env-file .env python single_tests/test_single_eval_context_relevancy.py
uv run --env-file .env python single_tests/test_single_eval_correctness.py
```

### Full run over all 20 cases

Run from the repository root:

```bash
# 1. Generate answers and retrieved context
uv run --env-file .env python versions/v3/eval_runner3.py

# 2. Score with DeepEval
uv run --env-file .env python versions/v3/eval_all_metrics3_fast.py

# 3. Summarize (no API calls)
uv run python versions/v3/evaluation_summary3.py
```

Change the folder and filename number to use the v1, v2, or v3 script set. All of them call the same `RAG1` pipeline.

**Where files land:** when started from the repository root, the generated `resultsN.jsonl` and `evaluated_resultsN.jsonl` files are written to the **root directory**. The checked-in saved copies live under `versions/vN/`.

---

## Dashboard

The Streamlit dashboard reads the three root summaries directly:

| File | Displayed as |
| --- | --- |
| [`experiment_v1.jsonl`](experiment_v1.jsonl) | `experiment_v1_k3` |
| [`experiment_v2.jsonl`](experiment_v2.jsonl) | `experiment_v2_k1` |
| [`experiment_v3.jsonl`](experiment_v3.jsonl) | `experiment_v3_k2` |

Run it from the repository root:

```bash
uv run streamlit run dashboard.py
```

**Overview table** of all saved runs and their four metric averages:

![Dashboard table of the three saved evaluation runs](screenshots/Screenshot_1.png)

**Metric comparison chart** stacking the four scores for each run:

![Metric comparison chart for the three saved runs](screenshots/Screenshot_4.png)

**Run inspector** for one saved run at a time (retriever `k`, test count, metric scores):

![Run inspector showing retriever k, test count, and metric scores](screenshots/Screenshot_2.png)

**Best score by metric** table:

![Best score by metric table](screenshots/Screenshot_3.png)

---

## Running a New Experiment

A checklist for producing a run you can trust:

1. **Change one variable at a time.** For example, the retriever `k` in [`RAG1/tools.py`](RAG1/tools.py):

   ```python
   docs = vectore_store.similarity_search(query, k=2)
   ```

   The variable name `vectore_store` is spelled that way in the source. Match it exactly if you edit the line, or rename it consistently.

2. **Rerun the full pipeline**: runner, then scorer, then summary.
3. **Label the summary to match what you ran.** The label and `retriever_k` in the summary file must reflect the real setting. This is the exact failure visible in the [saved results](#saved-results).
4. **Check hard-coded paths.** Several helper scripts (`compare_experiments.py`, `save_experiment.py`) use hard-coded filenames. Verify input and output paths before using them.
5. **Run more than once** if you want to separate a real change from judge variance.
6. **Add the new summary** to the dashboard's list of files if you want it displayed.

---

## Design Decisions

| Decision | Rationale | Trade-off |
| --- | --- | --- |
| In-memory vector store | Zero infrastructure, fast to iterate | Index is rebuilt on every import; nothing persists |
| One RAG implementation, many saved runs | Keeps the focus on evaluation rather than on pipeline variants | Version folders can be mistaken for separate pipelines |
| JSONL as the interchange format | Stages are decoupled, so you can rescore without regenerating | Summaries named `.jsonl` actually hold a single JSON object |
| LLM-judged metrics (DeepEval) | Captures semantic quality that string metrics cannot | Non-deterministic, costs API calls, and judge bias is possible |
| Agent with a retrieval tool | Matches how tool-using RAG is commonly built | The agent decides whether to retrieve, which adds variance |
| Pydantic response schema ([`RAG1/objects.py`](RAG1/objects.py)) | Structured output that includes the retrieved context for scoring | Couples the answer format to the evaluation inputs |

---

## Known Limitations

- **Run label and `retriever_k` mismatch.** All three saved summaries store `retriever_k = 3`, while the labels for v2 and v3 say `k1` and `k2`. Either the labels or the stored values are wrong. Fix this before comparing runs by `k`.
- **Small, single-document dataset.** 20 questions about one PDF cannot support generalized claims.
- **Judge dependence.** The same LLM family generates answers and (via DeepEval's default judge setup) scores them. Self-preference bias is possible.
- **Ceiling effects.** Faithfulness is 1.000 in every run and answer relevancy is near 1.000, so those metrics barely discriminate between runs. Context relevancy and correctness carry most of the signal.
- **Import-time side effects.** [`RAG1/indexing.py`](RAG1/indexing.py) builds the index when imported, which triggers embedding API calls.
- **Hard-coded helper scripts.** `compare_experiments.py` and `save_experiment.py` use fixed filenames.
- **`main.py` is a placeholder.** It is not an entry point to the system.
- **No automated tests or CI** for the project code itself. `single_tests/` are metric demos.

---

## Cost and Performance

- Runner scripts call OpenAI for **embeddings and answer generation**.
- Metric scripts call **DeepEval judge models**, usually several calls per test case per metric.
- A full run (20 cases × 4 metrics) can take time and incur API costs. Check your provider's usage dashboard.
- Use `single_tests/` to validate your setup and key before launching a full run.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Authentication error from OpenAI | Missing or invalid `OPENAI_API_KEY` | Check `.env` and that you passed `--env-file .env` |
| Scripts cannot find a results file | Run from a different working directory than expected | Run from the repo root, or check the hard-coded paths |
| Dashboard shows stale or unexpected labels | It displays the labels and `retriever_k` stored in each summary | Fix the values in the summary file |
| Scores differ from the table above | LLM judge variance | Rerun several times and compare averages |
| Slow startup when importing the RAG | Index is built at import time | Expected; see Known Limitations |

---

## Roadmap

Ideas that would raise the project from an exercise to a more reliable evaluation harness:

- [ ] Reconcile run labels with stored `retriever_k` values and rerun the affected experiments.
- [ ] Parameterize `k` (CLI flag or env var) and write it into the summary automatically instead of editing source.
- [ ] Replace hard-coded filenames with CLI arguments.
- [ ] Rename single-object summaries to `.json`, or store as true JSONL.
- [ ] Record run metadata in each summary: models, embedding model, chunking, timestamp, git commit.
- [ ] Persist the vector store and remove import-time index building.
- [ ] Repeat runs and report mean and standard deviation to quantify judge variance.
- [ ] Use a different judge model than the generator to reduce self-preference bias.
- [ ] Expand the dataset beyond 20 questions and one document, including unanswerable questions.
- [ ] Add retrieval-level metrics (such as hit rate or recall on labeled source chunks).
- [ ] Add a CI job that runs lint and the single-metric smoke tests.

---

## Project Map

| Path | Purpose |
| --- | --- |
| [`RAG1/agent.py`](RAG1/agent.py) | LangChain agent and `ask(question)` entry point |
| [`RAG1/tools.py`](RAG1/tools.py) | Retrieval tool and the active `k` setting |
| [`RAG1/indexing.py`](RAG1/indexing.py) | PDF chunk embedding and in-memory vector store setup |
| [`RAG1/file_reader.py`](RAG1/file_reader.py) | PDF text extraction helper |
| [`RAG1/prompts.py`](RAG1/prompts.py) | System prompt for the RAG assistant |
| [`RAG1/objects.py`](RAG1/objects.py) | Pydantic response schema |
| [`versions/v1/`](versions/v1) | First saved run: runner, metric scripts, scored results, summary |
| [`versions/v2/`](versions/v2) | Second saved run: runner, metric scripts, scored results, summary |
| [`versions/v3/`](versions/v3) | Third saved run: runner, metric scripts, scored results, summary |
| [`single_tests/`](single_tests) | Standalone DeepEval metric demos |
| [`compare_experiments.py`](compare_experiments.py) | Helper script with hard-coded comparison filenames |
| [`save_experiment.py`](save_experiment.py) | Helper script that writes an evaluation summary from evaluated results |
| [`dashboard.py`](dashboard.py) | Streamlit dashboard |
| [`main.py`](main.py) | Placeholder entry point |
