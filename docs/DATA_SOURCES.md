# Local Parquet mirrors used by `corpus_v1_recipe.toml`

Most sources in `configs/corpus_v1_recipe.toml` are streamed from the Hugging Face Hub. The 21 entries with
`kind = "local"` were read from Parquet mirrors under `$FEMTOSCIENCE_RAW_DIR/<dir>/train` that had been
downloaded beforehand by an earlier project. This file records where each one came from, so the corpus can be
rebuilt from public data.

How every mirror was written:

- take the first *N* files of the upstream repo (sorted by name) and apply the row filter / renderer below;
- send every 100th document to `val/` (not used by this corpus) and the rest round-robin into `train/` shards;
- stop at the character cap, where one is given;
- for the rows marked *decontam*, drop documents sharing a 13-gram with the evaluation sets.

The recipe then caps each mirror again at `max_tokens` (see the recipe), so these are upper bounds on what
entered the corpus.

| Dir | Upstream (subset / files), split `train` | Transform | License (upstream card) |
|---|---|---|---|
| `fineweb_edu` | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) `sample/100BT`, first 12 files | none | ODC-By |
| `fineweb_edu_ctx` | same 12 files | same documents, contextualized (see below) | ODC-By |
| `fineweb_edu_hq` | fineweb-edu `sample/100BT`, first 3 files | `int_score >= 4`; 1e9-char cap | ODC-By |
| `finepdfs_edu` | [HuggingFaceFW/finepdfs-edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) `data/eng_Latn/train`, 1 file | 1e9-char cap | ODC-By |
| `wikipedia` | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) `20231101.en`, first 3 files | 1e9-char cap | CC-BY-SA 3.0 / GFDL |
| `wikipedia_ctx` | same 3 files | all rows, contextualized | CC-BY-SA 3.0 / GFDL |
| `climbmix` | [karpathy/climbmix-400b-shuffle](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle), shards 0–79 | none | mirror card: MIT; original [nvidia/ClimbMix](https://huggingface.co/datasets/nvidia/ClimbMix): see its card (reported as CC-BY-NC-4.0) |
| `finemath` | [HuggingFaceTB/finemath](https://huggingface.co/datasets/HuggingFaceTB/finemath) `finemath-4plus`, 3 files | 1e9-char cap | ODC-By |
| `tinygsm` | [TinyGSM/TinyGSM](https://huggingface.co/datasets/TinyGSM/TinyGSM) `data`, 1 file | programs executed, failures and non-numeric answers dropped; rendered as chat with a Python tool; decontam; 3e8-char cap | MIT |
| `python` | [common-pile/stackv2_edu_filtered](https://huggingface.co/datasets/common-pile/stackv2_edu_filtered) `stack-edu-0072..0084` | `language == Python`, `int_score >= 4` | per-file open licenses (Common Pile) |
| `python_ctx` | same 13 files | same documents, contextualized | same |
| `shell` | stackv2_edu_filtered `stack-edu-0086..0088` | `language == Shell`, `int_score >= 4` | same |
| `terminal_openthoughts` | [open-thoughts/OpenThoughts-Agent-SFT-100K](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-SFT-100K), 3 files | terminus-2 trajectories rendered as compact bash tool-call chat; 1.5e8-char cap | Apache-2.0 |
| `terminal_nemotron` | [nvidia/Nemotron-Terminal-Corpus](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus) `skill_based/*/*/data_filtered`, first 9 files | same renderer; 4e8-char cap | CC-BY-4.0 |
| `terminal_nemotron_medium` | Nemotron-Terminal-Corpus `skill_based/{medium,mixed}`, 17 files | deterministic 25% subsample; same renderer; decontam | CC-BY-4.0 |
| `terminal_agenttrove` | [open-thoughts/AgentTrove](https://huggingface.co/datasets/open-thoughts/AgentTrove), 38 files | sources nl2bash 50%, bash textbook 100%, staqc 100%, stack_exchange 25%, exp_tas 10%; ≥ 5 assistant turns; NL2Bash test commands dropped; decontam | Apache-2.0 |
| `fc_apigen` | [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) `data/apigen-80k` | function calls with a mock `{"status": "success"}` tool result and a confirmation turn; decontam | Apache-2.0 (xLAM-derived part CC-BY-4.0) |
| `fc_glaive` | [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) | multi-turn, with the recorded tool responses; decontam | Apache-2.0 |
| `exec_traces` | none: synthetic shell / Python tasks that were actually executed, with their outputs | 8e7-char cap | generated for this project (not released) |
| `search_traces` | questions from the train splits of NQ-open, TriviaQA `rc.nocontext` and HotpotQA `distractor` | answered by an agent using BM25 search / fetch over Wikipedia `20231101.en`; decontam | CC-BY-SA 3.0 / unknown / CC-BY-SA 4.0 |
| `smoltalk` | [HuggingFaceTB/smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), 4 files | chat format; 30% of conversations get a system prompt; conversations > 24k chars dropped; decontam | Apache-2.0 |

## Notes

- **Contextualized (`_ctx`) mirrors** are not length-filtered. Each document is wrapped as
  `<|act_start|>source: … | title: … | type: … | date: …<|said|>TEXT<|act_end|>`, with metadata from the
  upstream row (URL domain, page type, author and crawl date for FineWeb-Edu; title for Wikipedia; repository,
  path and commit month for Stack-v2-edu). Attributed quotations inside the text become nested acts.
- **Duplicated text.** The recipe deliberately includes some documents twice in different renderings:
  `fineweb_edu` / `fineweb_edu_ctx` and `python` / `python_ctx` share their documents, `wikipedia` is a prefix
  of `wikipedia_ctx`, and `fineweb_edu_hq` is a subset of `fineweb_edu` (the same first 3 files).
- **Special tokens.** The `_ctx` mirrors contain `<|act_start|>`, `<|said|>` and `<|act_end|>`; the chat and
  agent mirrors contain the chat / tool-call special tokens of the tokenizer.
- **Confidence.** The flags above come from the download scripts. Train row counts match those flags, but no
  download manifest was kept. The licenses of the Stack-v2-edu-derived mirrors and of `fc_apigen` are not
  stated on their dataset cards; the TriviaQA card lists its license as unknown. Check the upstream cards
  before redistributing any rebuilt corpus.
