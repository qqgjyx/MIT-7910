# MIT-6.7910

MIT 9.520 / 6.7910 Statistical Learning Theory, Fall 2026. Group: Juntang Wang and Víctor Conchello.

## Final project (Dec 11): Why does Muon train faster than AdamW? Its spectrum, and Top-1 Damped Muon

| Deliverable | Where |
|:--|:--|
| Paper (PDF) | [`paper/top1_damped_muon.pdf`](paper/top1_damped_muon.pdf); the talk's slides: [`paper/slides.pdf`](paper/slides.pdf) |
| Paper (source) | `overleaf_DampMuon/main.tex` (submodule, [qqgjyx/overleaf_DampMuon](https://github.com/qqgjyx/overleaf_DampMuon)) |
| Notebook | [`muon_vs_adamw_colab.ipynb`](muon_vs_adamw_colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/qqgjyx/MIT-7910/blob/main/muon_vs_adamw_colab.ipynb) |
| Code | `code/` (setup and usage in `code/README.md`) |
| Talk (Nov 30) | `overleaf_DampMuon/slides.tex` |
| Checkpoint report (Nov) | `checkpoint/` |

The notebook runs on a free Colab GPU. Sections 1 to 8 train a small GPT with AdamW, Muon, the power $p=-0.3$
and Top-1 Damped Muon. Section 9 repeats the paper's measurement of the best step along each part of Muon's
update (Sec. 5.2) on a checkpoint of a full 14M run, downloaded from this repo's release `top1-demo-v1`.

Top-1 Damped Muon in the code:

| What | Where |
|:--|:--|
| The rule (exact, tracked per matrix, batched) | `code/optsplit/optim/top1.py`, Muon option `optim.muon.damp` |
| Its tests | `code/tests/test_top1.py`, `code/tests/test_top1_diag.py` |
| Damped runs against Muon at 14M, with the losses to expect | `code/configs/suites/ts10m_top1.yaml` |
| The measurement of Sec. 5.2 | `code/optsplit/measure/top1_diag.py` |
| The checkpoint file of notebook section 9 | `code/scripts/top1_bundle.py` |

The 124M runs on FineWeb (paper, appendix) use a separate training code that is not in this repository.

We used AI assistants (Claude Code, Gemini) for code, figures and drafts; the paper's appendix "Use of AI tools"
says how, as the course requires.

## Literature reviews (Oct 2)

`litreview/` holds one document per project: an annotated literature review, three key papers, and a
page of implications.

| Project | Source |
|:--|:--|
| Why does late-stage learning-rate annealing help? | `topic1_annealing.tex` |
| Does an EoS mechanism explain E3M4 vs E2M5? | `topic2_e3m4_e2m5.tex` |
| Optimizer-controlled implicit bias and functional complexity | `topic3_optimizer_bias.tex` |

## Project plan (Oct 9)

`project_plan/project_plan.tex`: when do SGD, AdamW and Muon start to learn different functions
(nanoGPT), plus a moonshot on which layers carry the sharpness at the edge of stability.
`project_plan/decisions.md` logs each design choice and why.

## Topic 3 project code

`code/` holds the experiments of `project_plan/project_plan.pdf` (setup and usage in `code/README.md`).

## Building

Run `latexmk -pdf <file>.tex` inside the document's folder. Topics 1 and 3 and the plan share
`litreview/preamble.tex` and `litreview/refs.bib` (titles and authors from arXiv, venues checked
against proceedings); the plan adds `project_plan/plan_refs.bib`. Topic 2 is self-contained, with
its own bibliography. The preamble uses biblatex's bibtex backend because biber is broken on our
build machine.
