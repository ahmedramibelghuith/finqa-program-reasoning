# Earlier experiment code

These scripts were used for the experiments behind the saved model outputs in [`results/`](../results). They are kept for reference. For new work, use the [`finqa/`](../finqa) package, which replaces them.

The author credit in the main README and this project's MIT License do not cover this folder. `finqa_evaluate.py` and parts of `check_accuracy_simple.py` and `evaluate_executor_predictions.py` come from the official [FinQA evaluator](https://github.com/czyssrs/FinQA), which has its own MIT License. Its copyright notice is in [LICENSE](../LICENSE).

## Files

| Path | What it does |
|---|---|
| `src/data_loader.py`, `src/data_loader_simplified.py` | Load and prepare the dataset |
| `src/train_lora.py`, `src/train_qlora.py` | Fine-tune the adapters |
| `src/inference.py` | Runs a fine-tuned model on the test set |
| `src/icl_inference.py` | Few-shot prompting |
| `src/icl_with_executor.py`, `src/enhanced_executor.py` | Few-shot prompting with retries after errors |
| `src/lora_tool_calling_langchain.py`, `src/tool_calling/`, `src/tools/` | Tool calling with LangChain |
| `finqa_evaluate.py`, `check_*.py`, `evaluate_*.py`, `src/evaluate*.py` | Score saved predictions |
| `run_all_experiments.sh` | Starts training or inference |
| `configs/` | Prompts and settings |

## Running it

Start in the repository's main folder. These steps run on CPU and prepare the dataset, including the 500 test questions used for few-shot prompting:

```bash
python -m finqa download
cd legacy
cp -r ../data data
python src/data_loader_simplified.py
python -c "import json; rows = json.load(open('data/simplified/test_simplified.json')); json.dump(rows[:500], open('data/simplified/test_500.json', 'w'))"
```

Training and inference need an NVIDIA GPU. This lists the available commands:

```bash
pip install -r requirements.txt sympy
bash run_all_experiments.sh
```

The GPU stages have not been rerun for this repository. The requirements only set minimum versions, so current releases may not work without changes.

## Known problems

- The training programs have a space between every character, so the models learned to write `a d d ( 1 ,   2 )`.
- LoRA training and inference use at most 10 sentences before the table and none after it. This hides evidence needed for about 28% of the test questions.
- `src/inference.py` keeps the last program in an output instead of the first, which damaged many Mistral predictions. The files in `results/` were extracted again from the full outputs.
- Some prompts, and `src/executor.py`, treat `greater` as returning the larger number. FinQA expects yes or no.
- `check_accuracy.py` splits programs at every comma, so it scores ordinary programs as wrong. Use `check_accuracy_simple.py`.
- `src/evaluate.py` runs program text with Python's `eval`, through `src/executor.py`. Do not use it on files you do not trust.

The scores in the main README were calculated with `finqa/`, not with these scripts.
