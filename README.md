# FinQA Program Reasoning

Author: **Ahmed Rami Belghuith**

Answering a question about a financial report usually takes a calculation: a margin, a growth rate, an average over a table row. This project has a language model write that calculation as a short program, runs the program, and scores the result on the [FinQA](https://github.com/czyssrs/FinQA) question-answering dataset.

```
Question: what percentage of total facilities as measured in square feet are leased?
Program:  divide(8.1, 56.0)
Answer:   0.14464
```

It compares in-context learning, retry feedback, LoRA, QLoRA and tool calling, using the same data, evaluator and base models throughout.

## Results

Fine-tuning made the biggest difference. On the same 500 test questions, LoRA reached 43–44% execution accuracy, while the best few-shot prompt reached 15%.

| Method | Llama 3 8B Instruct | Mistral 7B Instruct v0.2 |
|---|---|---|
| 0-shot | 0.4% | 0.8% |
| 3-shot | 2.0% | 12.4% |
| 5-shot | 3.2% | 15.0% |
| **LoRA** | **43.4%** | **44.2%** |
| **LoRA, all 1,147 test questions** | **45.3%** | **45.3%** |

I re-scored them with this repository's evaluator, taking the first program in each output. The training and inference code here has not been benchmarked yet.

The 0-, 3- and 5-shot rows share one prompt setup, the stronger of the two tried with Mistral. Many few-shot outputs were not valid programs, especially from Llama, where only 8% ran in the 5-shot test. Part of the gap therefore comes from output format, not only from reasoning.

## Setup

Requires Python 3.10 or later. Downloading data, checking the experiment plan and scoring predictions all run on CPU:

```bash
git clone https://github.com/ahmedramibelghuith/finqa-program-reasoning.git
cd finqa-program-reasoning
pip install "pyyaml>=6.0"
python -m finqa download
python -m finqa plan
```

`download` fetches about 100 MB from the official FinQA repository at a fixed revision and verifies each file's checksum. `plan` checks the data and lists every run.

For training and inference, install the full set with `pip install -r requirements.txt`. The default models need:

- one NVIDIA GPU with native bfloat16 support; 24 GB of memory is a sensible starting point
- access to [Llama 3 8B Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) and [Mistral 7B Instruct v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) on Hugging Face

## Usage

```bash
# Short end-to-end check on 8 examples per split
python -m finqa run --limit 8

# Full experiment: train the adapters, then predict and score every variant
python -m finqa run

# One stage at a time
python -m finqa train --model mistral-7b-instruct-v0.2 --method lora
python -m finqa predict --model mistral-7b-instruct-v0.2 --variant lora

# Score a saved prediction file
python -m finqa evaluate predictions.json
```

Results go to `runs/`. An interrupted run continues where it stopped, and a run directory cannot be reused after its code, data or settings change.

A prediction file is a JSON list with one entry per test question:

```json
[{"id": "INTC/2015/page_41.pdf-4", "predicted_program": "divide(8.1, 56.0)"}]
```

## Experiments

| Variant | What it does |
|---|---|
| `icl-0shot`, `icl-3shot`, `icl-5shot` | Prompts the base model with 0, 3 or 5 worked examples |
| `icl-executor` | Uses 5 examples and returns execution errors to the model for up to 2 retries |
| `lora` | Fine-tunes a LoRA adapter |
| `qlora` | Fine-tunes a LoRA adapter on a 4-bit base model |
| `lora-tool-calling` | Has the LoRA model run one operation at a time and see each result |

Models, training settings and variants are set in [`configs/experiments.yaml`](configs/experiments.yaml).

## Scoring

- **Execution accuracy:** the program's result matches the gold answer to 5 decimal places.
- **Program exact match:** the program has the same operations and operands in the same order as the gold program.

The evaluator runs each program against the official table and ignores any answer the model wrote itself. Missing or broken programs count as wrong. Programs can only use a fixed set of arithmetic and table operations, and model output is never passed to `eval`.

## Tests

```bash
python -m unittest discover -s tests
```

## Dataset and licence

The data comes from *FinQA: A Dataset of Numerical Reasoning over Financial Data* (Chen et al., EMNLP 2021): [paper](https://arxiv.org/abs/2109.00122), [repository](https://github.com/czyssrs/FinQA). It is not included here.

The code is released under the [MIT License](LICENSE). The base models have their own licences.
