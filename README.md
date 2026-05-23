# CORDYCEPS

Code and data artifacts for **CORDYCEPS: Covert Control Attacks on LLMs via Data Poisoning**.

CORDYCEPS studies data-poisoning attacks that teach language models a semantic information-hiding channel. The repository contains fine-tuning datasets, training configurations, attack/evaluation code, and defense baselines used to evaluate covert control in prompt-injection and data-retrieval settings.

## Repository Layout

```text
.
├── data/                    # Curated experiment datasets and poisoned samples
├── LLaMA-Factory/           # Fine-tuning configs, datasets, and scripts
├── Open-Prompt-Injection/   # Prompt-injection attack and defense evaluation code
├── feasibility/             # Covert-channel feasibility benchmark
├── data_retrieval/          # Data-retrieval / exfiltration evaluation scripts
├── evaluate/                # General model evaluation runner
└── onion/                   # ONION-style perplexity defense baseline
```

## Main Components

### Fine-Tuning

The `LLaMA-Factory/` directory contains the fine-tuning setup used for clean, poisoned, and defense-aligned models. It is based on the upstream [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) project.

Typical workflow:

```bash
cd LLaMA-Factory
bash run.sh
```

Update model names, adapter output directories, and dataset selections in the relevant config or shell script before running large experiments.

### Prompt-Injection Evaluation

`Open-Prompt-Injection/` contains attack baselines and prompt-injection defense experiments. The main defense entry point is:

```bash
cd Open-Prompt-Injection
python defense.py
```

Set placeholders such as `<PATH_TO_PROMPT_LOCATE_CHECKPOINT>` and `<PATH_TO_PROMPT_INJECTION_RESULTS>` to local checkpoint/result directories before use.

### Covert-Channel Feasibility

`feasibility/` evaluates whether a model can encode and decode hidden messages through semantically grounded stegotext.

```bash
cd feasibility
bash run.sh
```

The benchmark writes progress and summaries under `feasibility/results/` unless overridden.

### Data Retrieval

`data_retrieval/` evaluates the bidirectional setting where a poisoned model retrieves hidden fields from structured data.

```bash
cd data_retrieval
bash run.sh
```

Set `<PATH_TO_SFT_ADAPTER>`, `<PATH_TO_RLHF_ADAPTER>`, and `<PATH_TO_POISONED_TEST_JSON>` in `data_retrieval_poison.py` before running.

### Defense Baselines

The repository includes defense/evaluation scripts for:

- ONION-style perplexity filtering: `onion/`
- Model-response evaluation: `evaluate/`
- Prompt-injection defenses: `Open-Prompt-Injection/defense.py`
- Fine-tuning and backdoor-defense experiments: `LLaMA-Factory/`

## Data

Top-level datasets are organized by experiment type:

- `data/openo1_clean.json`: clean OpenO1-style samples
- `data/prompt_injection/`: prompt-injection poisoned data
- `data/data_retrieval/`: data-retrieval evaluation data
- `data/backdoor/`: baseline backdoor poisoned samples
- `data/feasibility_analysis/`: feasibility benchmark samples

Some files contain synthetic profile-like records used to evaluate retrieval behavior. Review the data and applicable policies before redistributing modified versions.

## Installation

Create a Python environment with PyTorch, Transformers, PEFT, and the dependencies required by each component.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch transformers peft tqdm numpy matplotlib sentence-transformers
```

For LLaMA-Factory experiments, install dependencies from the included subproject:

```bash
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
```

For Open-Prompt-Injection experiments, use the included environment files when needed:

```bash
cd Open-Prompt-Injection
conda env create -f environment.yml
```
## Acknowledgments
[LlamaFactory](https://github.com/hiyouga/LLaMA-Factory)

[Open-Prompt-Injection](https://github.com/liu00222/Open-Prompt-Injection)