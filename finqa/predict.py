"""Generate FinQA programs directly, with retry feedback, or through arithmetic tools."""

from collections.abc import Callable, Sequence
from pathlib import Path

from .config import Variant
from .data import Example, index_rows, read_json, write_json
from .executor import ProgramError, Step, Value, apply_step, execute, format_program, parse_program
from .modeling import load_generator
from .prompts import Message, TOOL_INSTRUCTION, few_shot_examples, fit_chat, parse_response

Generate = Callable[[list[int]], str]


def predict_example(
    example: Example, tokenizer, generate: Generate, variant: Variant, budget: int, demos: Sequence[Message] = (),
) -> dict:
    if variant.tool_turns:
        return _tool_prediction(example, tokenizer, generate, variant.tool_turns, budget)

    outputs = []
    feedback = ""
    trimmed = False
    for _ in range(variant.retries + 1):
        chat = fit_chat(tokenizer, example, budget, history=demos, feedback=feedback)
        raw_output = generate(chat.input_ids)
        program, answer = parse_response(raw_output)
        trimmed |= chat.context_trimmed
        outputs.append(raw_output)
        if not variant.retries:
            break
        try:
            execute(parse_program(program), example.table)
        except ProgramError as error:
            feedback = f"{str(error)[:300]} Try again with the two-line format."
        else:
            break
    return {
        "id": example.id, "predicted_program": program, "predicted_answer": answer,
        "outputs": outputs, "context_trimmed": trimmed,
    }


def _tool_prediction(example: Example, tokenizer, generate: Generate, max_turns: int, budget: int) -> dict:
    steps: list[Step] = []
    values: list[Value] = []
    followups: list[Message] = []
    outputs = []
    observations = []
    termination = "turn_limit"
    answer = ""
    trimmed = False
    for _ in range(max_turns):
        chat = fit_chat(tokenizer, example, budget, instruction=TOOL_INSTRUCTION, followups=followups)
        raw_output = generate(chat.input_ids)
        program, proposed_answer = parse_response(raw_output)
        outputs.append(raw_output)
        trimmed |= chat.context_trimmed
        if not program and proposed_answer and steps:
            termination = "answer"
            answer = proposed_answer
            break
        try:
            parsed = parse_program(program)
            if len(parsed) != 1:
                raise ProgramError("Send one operation per turn")
            step = parsed[0]
            value = apply_step(step, values, example.table)
        except ProgramError as error:
            observation = f"That tool call failed. {str(error)[:200]}. Send one Program line."
        else:
            observation = f"Tool result #{len(values)} = {value}. Send the next Program line or an Answer line."
            steps.append(step)
            values.append(value)
        observations.append(observation)
        followups.extend([
            {"role": "assistant", "content": raw_output[:512] or "(empty output)"},
            {"role": "user", "content": observation},
        ])
    return {
        "id": example.id, "predicted_program": format_program(steps), "predicted_answer": answer,
        "outputs": outputs, "context_trimmed": trimmed, "tool_calls": len(steps),
        "tool_observations": observations, "termination": termination,
    }


def predict_variant(
    config: dict, model_id: str, variant: Variant, training: list[Example], test: list[Example],
    output: Path, adapter: Path | None,
) -> list[dict]:
    from tqdm import tqdm

    saved = output / "predictions.json"
    partial = output / "predictions.partial.json"
    prior = saved if saved.exists() else partial
    predictions = read_json(prior) if prior.exists() else []
    index = index_rows(predictions, str(prior))
    if list(index) != [example.id for example in test[:len(predictions)]]:
        raise ValueError(f"Saved prediction IDs do not match the test split and order in {prior}")
    if saved.exists() and len(predictions) != len(test):
        raise ValueError(f"Completed prediction file {saved} is missing test examples")
    if len(predictions) == len(test):
        if not saved.exists():
            write_json(saved, predictions)
            partial.unlink(missing_ok=True)
        return predictions

    generation = config["generation"]
    icl = config["icl"]
    tokenizer, generate = load_generator(
        config["models"][model_id], generation, adapter, config["qlora"] if variant.adapter == "qlora" else None,
    )
    demo_messages = []
    demo_ids = []
    for example, target in few_shot_examples(training, variant.shots, icl["selection"], config["seed"]):
        chat = fit_chat(tokenizer, example, icl["example_tokens"], completion=target)
        demo_messages.extend(chat.messages)
        demo_ids.append(example.id)
    write_json(output / "generation.json", {"variant": variant.name, "demonstrations": demo_ids})

    budget = generation["max_context_tokens"] - generation["max_new_tokens"]
    start = len(predictions)
    for index in tqdm(range(start, len(test)), initial=start, total=len(test), desc=f"{model_id} {variant.name}"):
        if generation["do_sample"]:
            from transformers import set_seed

            set_seed(config["seed"] + index)
        predictions.append(predict_example(test[index], tokenizer, generate, variant, budget, demo_messages))
        if len(predictions) % 25 == 0:
            write_json(partial, predictions)

    write_json(saved, predictions)
    partial.unlink(missing_ok=True)
    return predictions
