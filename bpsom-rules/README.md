# Extracting token-level rules from frozen Transformers with BP-SOM

This is the code for the paper

> Antal van den Bosch. *Extracting Token-Level Rules from Frozen Transformers with BP-SOM.* [arXiv:2612.20738](https://arxiv.org/abs/2612.20738)

A five-minute film explains the idea: [How a Language Model Reads the Word "How"](https://www.youtube.com/watch?v=pZGFI3G7Ot8).

A small probe is trained on the token states of a frozen BERT or GPT-2, together with a self-organising map (SOM) of 20 × 20 cells that is shared by all layers. Every token emits an evidence vector, and a sentence is classified by the sum of its tokens' evidence. Cells whose tokens come almost only from sentences of one class become *class cells*, and the scripts test what these cells hold and whether their tokens matter to the decision.

BP-SOM was developed by Ton Weijters in the 1990s. The original implementation is at the top level of [this repository](https://github.com/LanguageMachines/bp-som).

## Installation

```
pip install -r requirements.txt
```

The experiments were run with Python 3.9 and the versions listed in `requirements.txt`, on an Apple M1 Max with 32 GB of memory. The scripts use CUDA if it is available, then Apple's MPS, and otherwise the CPU. They have not been tested on CUDA. The models and data sets (BERT-base uncased, GPT-2 small, GLUE, TREC) are downloaded from Hugging Face on first use.

## Reproducing the paper

```
bash train.sh            # trains all probes, writes to runs/
bash analyse.sh          # runs all analyses, writes to results/
python make_figures.py   # draws Figures 2-8, writes to figures/
```

Both shell scripts take the names of the parts to run, for example `bash train.sh trec` followed by `bash analyse.sh trec`. TREC is the best part to start with. `train.sh` skips runs that are already finished. `make_figures.py` needs the parts `trec`, `sst2` and `agree`.

| Part | Experiment | Runs | Minutes per run |
|---|---|---|---|
| `synth` | synthetic tasks with a known rule, BERT | 18 | 14–46 |
| `trec` | question classification, BERT | 6 | 11 |
| `agree` | subject–verb agreement, GPT-2 | 6 | 10 |
| `sst2` | sentiment, BERT | 6 | 55 |
| `mnli` | natural language inference, BERT | 2 | 70 |
| `evidence` | appendix: the other reliability criterion, on TREC, agreement and SST-2 | 18 | as above |

The times are those of the M1 Max. All parts together take a little over a day.

Where to find the results of the paper (layer 10 unless the table says otherwise, means over the seeds):

| In the paper | File in `results/` | Script |
|---|---|---|
| Table 1, upper part | `synth_tables.txt` | `mil_analysis.py` |
| Table 1, class cells | `synth_class_cells.txt`, rows `sentence` | `relabel.py` |
| Table 2; MNLI in the section on limits | `sst2_tables.txt`, `trec_tables.txt`, `mnli_tables.txt` | `mil_multi.py` |
| Table 3 | `sst2_mask.txt`, `sst2_delete.txt`, `trec_mask.txt` | `mil_intervene.py` |
| Table 4 | `agree_swap.txt`, `agree_delete.txt` | `gpt_intervene.py` |
| Table 5 (layer 8) | `trec_how.txt` | `how_test.py` |
| Table 6, criterion *evidence* | `evidence_*_tables.txt`, rows `evidence` | `relabel.py` |
| Table 6, criterion *sentence* | `sst2_tables.txt`, `trec_tables.txt`; `agree_class_cells.txt`, rows `sentence` | `mil_multi.py`, `relabel.py` |
| Rule lists on TREC | `trec_rule_lists.txt` | `and_rules.py` |
| Subjects and attractors in GPT-2 | `agree_roles.txt` | `gpt_roles.py` |
| Negation on SST-2 | `sst2_negation.txt`, "polar words after a negator" | `neg_test.py` |
| General cross-layer rules | `trec_layer_rules.txt` (only with `bash analyse.sh layer_rules`) | `layer_rules.py` |

The probe accuracy on the agreement task is in the `results.json` of each run.

Results will differ slightly from the published ones. Training on MPS is not deterministic: repeating a run with the same seed changed the probe accuracy on TREC by up to 0.04.

## Files

- `bpsom_mil.py` trains one probe and its map. `--alpha 0.25` is BP-SOM; `--alpha 0` is the control, in which the map is fitted but does not influence the probe.
- `common.py` has the self-organising map with the BP-SOM error, and the extraction of token states.
- `synth_tasks.py`, `extra_tasks.py` and `gpt_tasks.py` build the synthetic tasks, TREC and the agreement prompts.
- `rule_list.py` learns ordered rule lists.
- The other scripts analyse trained probes. Each one documents its measures and options at the top of the file.

The run directories are described at the top of `bpsom_mil.py`.

## Citation

```bibtex
@article{vandenbosch2026extracting,
  title   = {Extracting Token-Level Rules from Frozen Transformers with {BP-SOM}},
  author  = {van den Bosch, Antal},
  journal = {arXiv preprint arXiv:2612.20738},
  year    = {2026}
}
```

## Licence

GNU General Public License v3.0, as the rest of this repository.
