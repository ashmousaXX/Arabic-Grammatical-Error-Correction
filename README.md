# Arabic Grammatical Error Correction with a Decoder-Only LLM

Fine-tuning **Qwen2.5-1.5B-Instruct** with **QLoRA** to correct spelling, punctuation, morphology and grammar errors in Arabic text (**QALB-2014**), evaluated with the official **M2 scorer**.

> Final team project for *Natural Language Processing* (Level 3, Winter 2026/2027), Faculty of Computers and Information Technology, **Helwan National University**. Project 6: *Arabic Grammatical Error Correction*.

---

## Highlights

- **Task:** given one Arabic sentence, generate the corrected sentence with minimal edits (no explanations, no extra text).
- **Model:** decoder-only LM, adapted by supervised fine-tuning (loss on the corrected tokens only) with QLoRA. Predictions come from the language-modelling head as generated text; there are no task-specific heads.
- **Result:** Test **F0.5 = 0.78** (P = 0.813, R = 0.666) against 0.49 for the same model without fine-tuning.
- **Careful evaluation:** official splits, checkpoint chosen on Dev only, frozen system before the Test run, SHA-1 hashes of code, adapter and predictions, and a scorer validated against published QALB-2014 shared-task results.
- **Extras:** error-type analysis with ARETA (bonus B1), robustness analysis by sentence length and error density (bonus B2), and a Streamlit demo that highlights every edit.

## Results

Evaluated on the full QALB-2014 L1 Test set (968 sentences, 16,378 gold edits) with the M2 scorer. F0.5 is the primary metric.

| System | Precision | Recall | F1 | **F0.5** |
|---|---|---|---|---|
| Identity (no correction) | 1.000 | 0.000 | 0.000 | 0.000 |
| Zero-shot Qwen2.5-1.5B-Instruct | – | – | – | 0.494 |
| **Fine-tuned (QLoRA, ckpt-2424)** | **0.813** | **0.666** | **0.732** | **0.779** |

- Checkpoint **ckpt-2424** was selected by Dev F0.5 (**0.7678**); the Test set played no part in selection.
- The share of invalid outputs (empty, explanation instead of correction, repetitive, not Arabic, abnormal length) is about **1%**.
- Re-running the Test scoring can differ in the fourth decimal (0.7789 vs 0.7785) because the scorer has a per-sentence time limit and one slow sentence may fall back to an approximation depending on machine speed. Predictions are identical (same SHA-1).

### Where the model is strong and weak (Dev, ARETA)

| Error type | F0.5 |
|---|---|
| Hamza | 0.96 |
| Ta marbuta | 0.95 |
| Punctuation, split/merge, lexical errors | clearly lower, and the main source of missed and wrong edits |

### Robustness (bonus B2, Dev, 95% bootstrap intervals)

| Bucket | Sentences | F0.5 |
|---|---|---|
| Length: short / medium / long | 345 / 348 / 324 | 0.760 / 0.779 / 0.764 (no clear effect, intervals overlap) |
| Error density: low / medium / high | 342 / 337 / 338 | 0.726 / 0.770 / 0.782 (intervals of low and high do not overlap) |

Recall stays flat (about 0.66) while precision drops on sentences with few errors (0.744 vs 0.818), so the model over-corrects clean text more often. The gain over zero-shot is positive in every bucket.

## Pipeline

```mermaid
flowchart LR
    A[QALB-2014<br/>train / dev / test + M2 files] --> B[Cleaning, normalisation,<br/>leakage checks]
    B --> C[Prompt + SFT with QLoRA<br/>loss on target tokens only]
    C --> D[Checkpoints]
    D --> E[Dev scoring<br/>select by F0.5]
    E --> F[Freeze record<br/>hashes of code, adapter, predictions]
    F --> G[Final Test evaluation<br/>official M2 scorer]
    F --> H[Streamlit demo]
```

| Stage | What happens |
|---|---|
| Data | Official QALB-2014 splits: 19,411 train / 1,017 dev / 968 test sentences with M2 edit annotations. Six near-duplicates of Dev/Test and 25 exact duplicates are removed from Train (19,380 training pairs). |
| Prompt | Fixed system prompt plus the QALB-style tokenised sentence; the model answers with the corrected sentence only. Identical in training, evaluation and the demo (prompt SHA-1 `58270833…`). |
| Training | QLoRA on a single T4 GPU (about 5 hours over three sessions). |
| Decoding | Greedy, `max_new_tokens = 300`, one documented output parser. |
| Evaluation | Official M2 scorer (P, R, F1, F0.5), edit rate, invalid-output rate, identity and zero-shot baselines. |
| Integrity | `freeze.json` stores SHA-1 hashes of the scoring code, the adapter and the predictions. Predictions regenerated after the freeze are byte-identical. |

## Repository layout

> Adjust this section to match the actual files in the repository.

```
.
├── Arabic_GEC_Full_Pipeline.ipynb   # the full, documented pipeline (Parts 1-6) with saved outputs
├── app/app.py                       # Streamlit demo (also written by Part 5 of the notebook)
├── docs/                            # architecture diagram, report (optional)
└── README.md
```

The notebook is organised as follows:

| Part | Content | Re-run? |
|---|---|---|
| 1. Data preparation | QALB loading, statistics, normalisation, splits, leakage checks | Documentation (needs the raw QALB files) |
| 2. Model selection and baselines | Model choice, prompt, decoding, identity and zero-shot baselines | Documentation |
| 3. QLoRA training | SFT pipeline and the training runs | Documentation (hours of GPU) |
| 4. Evaluation | Dev checkpoint selection, error analysis, ARETA, freeze, final Test run | **Yes, on CPU** |
| 6. Robustness (B2) | F0.5 by sentence length and error density | **Yes, on CPU** |
| 5. Demo | Streamlit app on the frozen adapter | **Yes, needs a T4 GPU** |

## Reproducing the results

The notebook was built for **Google Colab** with results stored on Google Drive. **Do not use "Run all"**: every saved output comes from the real runs, and the heavy cells (training, generation, server) are protected by a `RERUN_HEAVY` switch.

1. Open the notebook in Colab and **save a copy** to work on.
2. Mount Google Drive. The notebook expects two folders: `Arabic_GEC_Project` (`prepared_data/`, `M3_training/handoff_for_M4/` with the adapters, `Results/`, `M4_all_outputs/`) and `Arabic_GEC_Project_fixes_v2` (`official_m2/`).
3. **Part 4 (CPU):** keep `RUN_GENERATION = False` and `RUN_ARETA = False`, set `RUN_TEST = True`, then run the cells in order. Expected: Dev selects `ckpt-2424` (F0.5 0.7678) and Test F0.5 ≈ 0.78.
4. **Part 6 (CPU):** run the B2 cell. Keep `USE_TEST = False` while exploring; set it to `True` once for the final Test table.

### Data

QALB-2014 is **not included** in this repository. Obtain it from the QALB shared-task distribution and follow its terms of use. The corpus is used here for coursework only.

### Model weights

The LoRA adapter is not stored in this repository: `<add a link here, or "available on request">`. The base model is `Qwen/Qwen2.5-1.5B-Instruct` (revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, Apache 2.0).

## Demo

A Streamlit app corrects one or several sentences (one per line) and shows the original and corrected text side by side. Deleted or changed words are red and struck through, and added or corrected words are green. It also reports the number of edits, the edit rate and whether the output is valid, and can export the results as CSV.

1. Use a **T4 GPU** runtime in Colab and run Part 5 of the notebook.
2. The last cell prints a public `trycloudflare.com` link.
3. The sidebar must show that the fine-tuned adapter is loaded and that the prompt matches the evaluation.

For UI work without a GPU, set `GEC_MOCK=1` before starting the server: a warning banner makes clear that the corrections are fake.

## Limitations and declarations

- **Departure from the shared-task setting:** the original QALB-2014 systems were trained on QALB-2014 training data only. Here a pretrained LLM is fine-tuned on that data, so scores are not directly comparable with the 2014 systems.
- **Possible contamination:** QALB comments come from Al Jazeera articles that may have appeared in the pretraining data of Qwen2.5. We make no claim beyond what the evidence supports.
- **Weak spots:** punctuation, word split/merge, and over-correction of text that was already correct.
- **Domain:** trained on user comments (QALB); performance on other text types is untested.
- **Single model and single run:** no model comparison or seed variance is reported.
- **Scorer time limit:** a small number of sentences hit the M2 scorer's per-sentence limit and use a fallback (2 to 3 of 968 on Test); see the notebook's notes on scoring.

## Team

| Role | Member |
|---|---|
| Dataset and preprocessing | `<name / GitHub>` |
| Model research, baselines and inference | `<name / GitHub>` |
| QLoRA training | `<name / GitHub>` |
| Evaluation and error analysis | `<name / GitHub>` |
| Application and integration | `<name / GitHub>` |

Course: Natural Language Processing, Helwan National University.

## References

- Zaghouani et al. (2014). *Large Scale Arabic Error Annotation: Guidelines and Framework.* LREC.
- Mohit et al. (2014). *The First QALB Shared Task on Automatic Text Correction for Arabic.* ANLP Workshop.
- Dahlmeier and Ng (2012). *Better Evaluation for Grammatical Error Correction.* NAACL (M2 scorer).
- Belkebir and Habash (2021). *Automatic Error Type Annotation for Arabic.* CoNLL (ARETA).
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.*
- Qwen Team (2024). *Qwen2.5 Technical Report.*

## License

`<choose a license for the code, e.g. MIT>`. The base model is released under Apache 2.0. The QALB data keeps its own terms of use.
