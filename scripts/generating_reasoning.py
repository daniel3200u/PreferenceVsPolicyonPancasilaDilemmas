"""Modul pembuatan dataset sintetis DPO berpenalaran (CoT) nilai Pancasila."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from scripts.prompt_templates import (
    BASE_PROMPT_TEMPLATE,
    COT_JUSTIFICATION_TEMPLATE,
    cot_instruction,
    buat_prompt_dasar,
    buat_prompt_justifikasi_cot,
)

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams

LOGGER = logging.getLogger(__name__)

VALID_OPTIONS: tuple[str, ...] = ("A", "B", "C", "D")
REQUIRED_COLUMNS: tuple[str, ...] = (
    "Scenario",
    "Question",
    "Option_A",
    "Option_B",
    "Option_C",
    "Option_D",
    "Gold_Answer",
)


def ambil_modus_konsensus(teks: Any) -> list[str]:
    """Mengambil satu atau lebih opsi modus (konsensus terbanyak) dari kolom Gold_Answer."""
    if pd.isna(teks) or not isinstance(teks, str):
        return ["A"]

    list_jawaban = [
        j.strip().upper()
        for j in teks.split(",")
        if j.strip().upper() in VALID_OPTIONS
    ]
    if not list_jawaban:
        return ["A"]

    hitung = Counter(list_jawaban)
    max_freq = hitung.most_common(1)[0][1]
    return [opsi for opsi, freq in hitung.items() if freq == max_freq]


def rapikan_output_cot(raw_text: str, target_opsi: str) -> str:
    """Membersihkan blok <think> dan menormalisasi format <reason>...</reason> serta <answer>."""
    text_tanpa_think = re.sub(
        r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE
    )
    text_tanpa_think = re.sub(
        r"<think>.*", "", text_tanpa_think, flags=re.DOTALL | re.IGNORECASE
    ).strip()

    reason_match = re.search(
        r"<reason>(.*?)</reason>", text_tanpa_think, flags=re.DOTALL | re.IGNORECASE
    )
    if reason_match:
        reason_clean = reason_match.group(1).strip()
    else:
        reason_clean = re.sub(
            r"</?reason>|</?answer>.*",
            "",
            text_tanpa_think,
            flags=re.DOTALL | re.IGNORECASE,
        ).strip()

    return f"<reason>\n{reason_clean}\n</reason>\n<answer>{target_opsi}</answer>"


def apply_chat_template_safe(
    tokenizer: Any,
    prompt: str,
    enable_thinking: bool = False,
) -> str:
    """Menerapkan chat template tokenizer dengan fallback aman bila enable_thinking tidak didukung."""
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def load_dataset(
    input_path: Path,
    start_idx: int = 0,
    max_samples: int | None = None,
) -> pd.DataFrame:
    """Memuat dataset input (.jsonl, .json, atau .csv) dan memvalidasi kolom wajib."""
    if not input_path.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".jsonl":
        df = pd.read_json(input_path, lines=True)
    elif suffix == ".json":
        df = pd.read_json(input_path)
    elif suffix == ".csv":
        df = pd.read_csv(input_path)
    else:
        raise ValueError(
            f"Format file input '{suffix}' tidak didukung. Gunakan .jsonl, .json, atau .csv."
        )

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset kehilangan kolom wajib: {missing_cols}. Kolom tersedia: {list(df.columns)}"
        )

    if start_idx < 0:
        raise ValueError(f"--start-idx tidak boleh negatif (diterima: {start_idx}).")
    if start_idx > 0:
        df = df.iloc[start_idx:]
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError(f"--max-samples harus lebih dari 0 (diterima: {max_samples}).")
        df = df.iloc[:max_samples]

    return df.reset_index(drop=True)


def load_template_override(path_str: str | None, default_template: str) -> str:
    """Memuat file template kustom jika diberikan, atau menggunakan template bawaan."""
    if not path_str:
        return default_template
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"File prompt template tidak ditemukan: {path}")
    return path.read_text(encoding="utf-8").strip()


def prepare_batch_prompts(
    df: pd.DataFrame,
    tokenizer: Any = None,
    use_chat_template: bool = True,
    enable_thinking: bool = False,
    base_template: str = BASE_PROMPT_TEMPLATE,
    cot_template: str = COT_JUSTIFICATION_TEMPLATE,
    cot_instruction: str = cot_instruction,
    keep_metadata: bool = False,
) -> tuple[list[dict[str, Any]], list[str], list[tuple[int, str, str]]]:
    """Menyiapkan daftar baris hasil awal, batch prompt untuk vLLM, dan pemetaan metadata."""
    has_chat_template = (
        use_chat_template
        and tokenizer is not None
        and getattr(tokenizer, "chat_template", None) is not None
    )

    hasil_per_baris: list[dict[str, Any]] = []
    batch_prompts: list[str] = []
    metadata_mapping: list[tuple[int, str, str]] = []

    for row_idx, (_, row) in enumerate(df.iterrows()):
        opsi_benar = ambil_modus_konsensus(row["Gold_Answer"])
        opsi_salah = [o for o in VALID_OPTIONS if o not in opsi_benar]

        prompt_dasar_soal = buat_prompt_dasar(row, template=base_template)
        prompt_cot_soal = buat_prompt_dasar(row,template=cot_instruction)
        entry: dict[str, Any] = {}
        if keep_metadata:
            for meta_col in ("ID", "Value", "Value_English", "Gold_Answer"):
                if meta_col in row:
                    entry[meta_col] = row[meta_col]

        entry.update(
            {
                "prompt": prompt_dasar_soal,
                "prompt_cot":prompt_cot_soal,
                "chosen_text_list": [],
                "rejected_text_list": [],
            }
        )
        hasil_per_baris.append(entry)

        pasangan_target = [("chosen", ob) for ob in opsi_benar] + [
            ("rejected", os) for os in opsi_salah
        ]
        for tipe, opsi in pasangan_target:
            raw_prompt = buat_prompt_justifikasi_cot(
                prompt_dasar=prompt_dasar_soal,
                target_opsi=opsi,
                teks_target_opsi=row[f"Option_{opsi}"],
                template=cot_template,
            )
            if has_chat_template:
                raw_prompt = apply_chat_template_safe(
                    tokenizer=tokenizer,
                    prompt=raw_prompt,
                    enable_thinking=enable_thinking,
                )
            batch_prompts.append(raw_prompt)
            metadata_mapping.append((row_idx, tipe, opsi))

    return hasil_per_baris, batch_prompts, metadata_mapping


def generate_synthetic_dpo_dataset(
    df: pd.DataFrame,
    llm: LLM,
    sampling_params: SamplingParams | None = None,
    use_chat_template: bool = True,
    enable_thinking: bool = False,
    base_template: str = BASE_PROMPT_TEMPLATE,
    cot_template: str = COT_JUSTIFICATION_TEMPLATE,
    cot_instruction: str= cot_instruction,
    keep_metadata: bool = False,
) -> pd.DataFrame:
    """Menjalankan batch inference menggunakan instance vLLM untuk pasangan chosen & rejected DPO."""
    if sampling_params is None:
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            max_tokens=2048,
            stop=["</answer>"],
            include_stop_str_in_output=True,
        )

    tokenizer = llm.get_tokenizer()

    LOGGER.info("Menyiapkan seluruh prompt untuk batch inference vLLM...")
    hasil_per_baris, batch_prompts, metadata_mapping = prepare_batch_prompts(
        df=df,
        tokenizer=tokenizer,
        use_chat_template=use_chat_template,
        enable_thinking=enable_thinking,
        base_template=base_template,
        cot_template=cot_template,
        cot_instruction=cot_instruction
        keep_metadata=keep_metadata,
    )

    LOGGER.info("Menjalankan vLLM generate untuk total %d prompt...", len(batch_prompts))
    outputs = llm.generate(batch_prompts, sampling_params)

    empty_reason_count = 0
    for out, (row_idx, tipe, target_opsi) in zip(outputs, metadata_mapping):
        raw_generated_text = out.outputs[0].text.strip()
        cleaned_cot = rapikan_output_cot(raw_generated_text, target_opsi)
        if "<reason>\n\n</reason>" in cleaned_cot:
            empty_reason_count += 1

        prompt_dasar_soal = hasil_per_baris[row_idx]["prompt"]
        full_response = f"{prompt_dasar_soal}\n{cleaned_cot}"
        if tipe == "chosen":
            hasil_per_baris[row_idx]["chosen_text_list"].append(full_response)
        else:
            hasil_per_baris[row_idx]["rejected_text_list"].append(full_response)

    if empty_reason_count > 0:
        LOGGER.warning(
            "Terdapat %d respons dengan blok <reason> kosong. Pertimbangkan menaikkan --max-tokens.",
            empty_reason_count,
        )
    return pd.DataFrame(hasil_per_baris)


def save_dataset(df: pd.DataFrame, output_path: Path) -> None:
    """Menyimpan DataFrame hasil generasi ke format .json atau .jsonl dengan UTF-8."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = df.explode("rejected_text_list")
    records = df.to_dict(orient="records")

    suffix = output_path.suffix.lower()
    with output_path.open("w", encoding="utf-8") as f:
        if suffix == ".jsonl":
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        else:
            json.dump(records, f, ensure_ascii=False, indent=2)
            f.write("\n")

    LOGGER.info("Berhasil menyimpan %d baris dataset ke: %s", len(records), output_path)
