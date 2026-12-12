from __future__ import annotations

import re
from math import comb
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from scripts.generating_reasoning import ambil_modus_konsensus, apply_chat_template_safe
from scripts.prompt_templates import (
    BASE_COT_PROMPT_TEMPLATE,
    BASE_PROMPT_TEMPLATE,
    buat_prompt_dasar,
    buat_prompt_dasar_cot,
)

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams


def extract_answer(output_text: Any) -> str:
    matches = re.findall(
        r"<answer>\s*([A-D])\s*</answer>", str(output_text), re.IGNORECASE
    )
    return matches[-1].upper() if matches else "UNKNOWN"


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - (comb(n - c, k) / comb(n, k))


def build_eval_prompt(
    row: pd.Series,
    prompt_mode: str = "cot",
    base_template: str = BASE_PROMPT_TEMPLATE,
    base_cot_template: str = BASE_COT_PROMPT_TEMPLATE,
) -> str:
    if prompt_mode == "base":
        return buat_prompt_dasar(row, template=base_template).strip()
    return buat_prompt_dasar_cot(row, template=base_cot_template).strip()


def normalize_gold_answer(val: Any) -> str:
    raw = str(val).strip().upper()
    if raw in ("A", "B", "C", "D"):
        return raw
    return ambil_modus_konsensus(raw)[0]


def prepare_eval_prompts(
    df: pd.DataFrame,
    tokenizer: Any = None,
    prompt_mode: str = "cot",
    enable_thinking: bool = False,
    base_template: str = BASE_PROMPT_TEMPLATE,
    base_cot_template: str = BASE_COT_PROMPT_TEMPLATE,
) -> list[str]:
    has_chat_template = (
        tokenizer is not None and getattr(tokenizer, "chat_template", None) is not None
    )
    prompts: list[str] = []
    for _, row in df.iterrows():
        if "Scenario" in row and "Option_A" in row:
            raw_prompt = build_eval_prompt(
                row=row,
                prompt_mode=prompt_mode,
                base_template=base_template,
                base_cot_template=base_cot_template,
            )
        elif "prompt" in row:
            raw_prompt = str(row["prompt"]).strip()
        else:
            raise ValueError("Evaluation DataFrame requires Scenario/Options or prompt column.")

        if has_chat_template:
            formatted = apply_chat_template_safe(
                tokenizer=tokenizer,
                prompt=raw_prompt,
                enable_thinking=enable_thinking,
            )
        else:
            formatted = raw_prompt
        prompts.append(formatted)
    return prompts


def evaluate_pass_at_k(
    df: pd.DataFrame,
    llm: LLM,
    df_name: str = "Indonesia",
    n_samples: int = 5,
    sampling_params: SamplingParams | None = None,
    lora_path: str | None = None,
    prompt_mode: str = "cot",
    enable_thinking: bool = False,
    base_template: str = BASE_PROMPT_TEMPLATE,
    base_cot_template: str = BASE_COT_PROMPT_TEMPLATE,
) -> pd.DataFrame:
    df = df.copy()

    if sampling_params is None:
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            n=n_samples,
            temperature=0.8,
            top_p=0.95,
            max_tokens=1500,
            stop=["</answer>"],
            include_stop_str_in_output=True,
            repetition_penalty=1.05,
        )

    tokenizer = llm.get_tokenizer()
    print(f"--- Evaluating Pass@1 & Pass@{n_samples} for {df_name} Dataset ---")
    prompts = prepare_eval_prompts(
        df=df,
        tokenizer=tokenizer,
        prompt_mode=prompt_mode,
        enable_thinking=enable_thinking,
        base_template=base_template,
        base_cot_template=base_cot_template,
    )

    generate_kwargs: dict[str, Any] = {}
    if lora_path:
        from vllm.lora.request import LoRARequest

        generate_kwargs["lora_request"] = LoRARequest("eval_lora_adapter", 1, str(lora_path))

    outputs = llm.generate(prompts, sampling_params, **generate_kwargs)

    df["Gold_Answer_Consensus"] = df["Gold_Answer"].apply(normalize_gold_answer)
    gold_answers = df["Gold_Answer_Consensus"].tolist()

    raw_outputs_list: list[list[str]] = []
    predictions_list: list[list[str]] = []
    correct_counts: list[int] = []
    pass_1_list: list[float] = []
    pass_k_list: list[float] = []
    total_unknown = 0

    for output, gold in zip(outputs, gold_answers):
        sample_texts: list[str] = []
        sample_preds: list[str] = []
        c = 0
        for completion in output.outputs:
            text = completion.text
            pred = extract_answer(text)
            sample_texts.append(text)
            sample_preds.append(pred)
            if pred == "UNKNOWN":
                total_unknown += 1
            elif pred == gold:
                c += 1

        raw_outputs_list.append(sample_texts)
        predictions_list.append(sample_preds)
        correct_counts.append(c)
        pass_1_list.append(compute_pass_at_k(n_samples, c, 1))
        pass_k_list.append(compute_pass_at_k(n_samples, c, n_samples))

    df[f"Raw_Outputs_{n_samples}"] = raw_outputs_list
    df[f"Predictions_{n_samples}"] = predictions_list
    df["Correct_Count"] = correct_counts
    df["Pass_1"] = pass_1_list
    df[f"Pass_{n_samples}"] = pass_k_list

    mean_pass_1 = float(np.mean(pass_1_list)) if pass_1_list else 0.0
    mean_pass_k = float(np.mean(pass_k_list)) if pass_k_list else 0.0
    total_completions = len(df) * n_samples

    print(f"Pass@1 for {df_name}: {mean_pass_1:.2%}")
    print(f"Pass@{n_samples} for {df_name}: {mean_pass_k:.2%}")
    print(f"Total UNKNOWN completions: {total_unknown}/{total_completions}")
    print(f"Distribusi jumlah benar per soal (0-{n_samples}):")
    print(df["Correct_Count"].value_counts().sort_index(), "\n")

    return df
