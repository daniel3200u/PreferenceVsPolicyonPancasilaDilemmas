from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts.evaluate_pass_at_k import (
    evaluate_pass_at_k,
    normalize_gold_answer,
    prepare_eval_prompts,
)
from scripts.generating_reasoning import (
    extract_sft_dataset,
    generate_synthetic_dpo_dataset,
    load_dataset,
    load_template_override,
    prepare_batch_prompts,
    save_dataset,
)
from scripts.prompt_templates import (
    BASE_COT_PROMPT_TEMPLATE,
    BASE_PROMPT_TEMPLATE,
    COT_JUSTIFICATION_TEMPLATE,
)
from scripts.sft_training import load_sft_dataframe, train_sft_lora

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams

LOGGER = logging.getLogger(__name__)


def init_vllm_engine(
    model_name: str,
    tensor_parallel_size: int = 1,
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    dtype: str = "auto",
    trust_remote_code: bool = False,
    seed: int = 42,
    quantization: str | None = None,
    enable_lora: bool = False,
    max_lora_rank: int = 32,
) -> LLM:
    try:
        from vllm import LLM
    except ImportError as exc:
        raise ImportError(
            "Paket 'vllm' belum terpasang di environment ini. "
            "Jalankan `pip install -r requirements.txt` pada mesin dengan GPU CUDA, "
            "atau tambahkan `--dry-run` untuk menguji pipeline."
        ) from exc

    llm_kwargs: dict[str, Any] = {
        "model": model_name,
        "tensor_parallel_size": tensor_parallel_size,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "dtype": dtype,
        "trust_remote_code": trust_remote_code,
        "seed": seed,
    }
    if quantization:
        llm_kwargs["quantization"] = quantization
    if enable_lora:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = max_lora_rank

    LOGGER.info("Menginisialisasi model vLLM: %s (enable_lora=%s)", model_name, enable_lora)
    return LLM(**llm_kwargs)


def shutdown_vllm_engine(llm: Any) -> None:
    if llm is None:
        return
    try:
        if hasattr(llm, "llm_engine"):
            engine = llm.llm_engine
            if hasattr(engine, "engine_core") and hasattr(engine.engine_core, "shutdown"):
                engine.engine_core.shutdown()
            if hasattr(engine, "model_executor"):
                del engine.model_executor
    except Exception as exc:
        LOGGER.debug("Catatan saat menutup engine internal vLLM: %s", exc)


def free_cuda_memory() -> None:
    gc.collect()

    try:
        from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

        cleanup_dist_env_and_memory()
    except ImportError:
        try:
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
    except Exception as exc:
        LOGGER.debug("Catatan saat cleanup_dist_env_and_memory: %s", exc)

    try:
        import torch

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()
            allocated_mb = torch.cuda.memory_allocated() / (1024**2)
            reserved_mb = torch.cuda.memory_reserved() / (1024**2)
            LOGGER.info(
                "Memori CUDA telah dibersihkan (allocated: %.1f MB, reserved: %.1f MB).",
                allocated_mb,
                reserved_mb,
            )
    except ImportError:
        pass


def build_generation_splits(
    args: argparse.Namespace,
) -> list[tuple[str, Path, Path, Path | None]]:
    splits: list[tuple[str, Path, Path, Path | None]] = [
        (
            "train (from test.jsonl)",
            Path(args.train_raw_input),
            Path(args.train_reasoning_output),
            Path(args.sft_train_file) if args.save_sft_split else None,
        )
    ]
    if args.generate_eval_split:
        splits.append(
            (
                "eval (from dev.jsonl)",
                Path(args.eval_raw_input),
                Path(args.eval_reasoning_output),
                Path(args.sft_eval_file) if args.save_sft_split else None,
            )
        )
    return splits


def run_generate_step(args: argparse.Namespace) -> None:
    base_template = load_template_override(args.base_prompt_file, BASE_PROMPT_TEMPLATE)
    base_cot_template = load_template_override(
        args.base_cot_prompt_file, BASE_COT_PROMPT_TEMPLATE
    )
    cot_template = load_template_override(args.cot_prompt_file, COT_JUSTIFICATION_TEMPLATE)
    splits = build_generation_splits(args)

    if args.dry_run:
        for split_label, in_path, out_path, sft_path in splits:
            df = load_dataset(
                input_path=in_path,
                start_idx=args.start_idx,
                max_samples=args.max_samples,
            )
            hasil_awal, batch_prompts, metadata_mapping = prepare_batch_prompts(
                df=df,
                tokenizer=None,
                use_chat_template=False,
                enable_thinking=args.enable_thinking,
                base_template=base_template,
                base_cot_template=base_cot_template,
                cot_template=cot_template,
                keep_metadata=args.keep_metadata,
            )
            expected_rows = (
                len(hasil_awal) * 3 if args.explode_rejected else len(hasil_awal)
            )
            LOGGER.info(
                "[DRY-RUN][%s] %d baris input -> %d prompt vLLM -> %d baris output (%s)%s",
                split_label,
                len(df),
                len(batch_prompts),
                expected_rows,
                out_path,
                f" & SFT ({sft_path})" if sft_path else "",
            )
            if batch_prompts and split_label.startswith("train"):
                row_idx, tipe, opsi = metadata_mapping[0]
                LOGGER.info(
                    "[DRY-RUN] Contoh prompt pertama (baris=%d, tipe=%s, opsi=%s):\n%s",
                    row_idx,
                    tipe,
                    opsi,
                    batch_prompts[0],
                )
        return

    from vllm import SamplingParams

    llm: Any = None
    try:
        llm = init_vllm_engine(
            model_name=args.model,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            seed=args.seed,
            quantization=args.quantization,
        )
        sampling_params = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            seed=args.seed,
            stop=["</answer>"],
            include_stop_str_in_output=True,
        )
        for split_label, in_path, out_path, sft_path in splits:
            LOGGER.info("[STEP: GENERATE][%s] Memuat dataset dari: %s", split_label, in_path)
            df = load_dataset(
                input_path=in_path,
                start_idx=args.start_idx,
                max_samples=args.max_samples,
            )
            df_reasoning = generate_synthetic_dpo_dataset(
                df=df,
                llm=llm,
                sampling_params=sampling_params,
                use_chat_template=args.chat_template,
                enable_thinking=args.enable_thinking,
                base_template=base_template,
                base_cot_template=base_cot_template,
                cot_template=cot_template,
                keep_metadata=args.keep_metadata,
                explode_rejected=args.explode_rejected,
            )
            save_dataset(df_reasoning, out_path)

            if sft_path is not None:
                df_sft = extract_sft_dataset(df_reasoning)
                save_dataset(df_sft, sft_path)
    finally:
        LOGGER.info("[STEP: GENERATE] Menghapus instance vLLM dan membebaskan memori CUDA...")
        shutdown_vllm_engine(llm)
        del llm
        free_cuda_memory()


def run_sft_step(args: argparse.Namespace) -> Path:
    train_path = Path(args.sft_train_file)
    eval_path = Path(args.sft_eval_file)

    if not train_path.exists() and Path(args.train_reasoning_output).exists():
        train_path = Path(args.train_reasoning_output)
    if not eval_path.exists() and Path(args.eval_reasoning_output).exists():
        eval_path = Path(args.eval_reasoning_output)

    LOGGER.info("[STEP: SFT] Memuat data TRAIN dari: %s", train_path)
    train_df = load_sft_dataframe(train_path, max_samples=args.max_samples)
    LOGGER.info("[STEP: SFT] Memuat data EVAL dari: %s", eval_path)
    eval_df = load_sft_dataframe(eval_path, max_samples=args.max_samples)
    LOGGER.info(
        "[STEP: SFT] Jumlah sampel unik -> Train: %d baris | Eval: %d baris",
        len(train_df),
        len(eval_df),
    )

    if args.dry_run:
        LOGGER.info(
            "[DRY-RUN][SFT] Model=%s | Epochs=%d | LR=%g | LoRA(r=%d, alpha=%d) | Output=%s",
            args.sft_model,
            args.sft_epochs,
            args.sft_lr,
            args.sft_lora_r,
            args.sft_lora_alpha,
            args.sft_output_dir,
        )
        return Path(args.sft_output_dir)

    try:
        saved_dir = train_sft_lora(
            train_df=train_df,
            eval_df=eval_df,
            model_id=args.sft_model,
            output_dir=args.sft_output_dir,
            max_length=args.sft_max_length,
            batch_size=args.sft_batch_size,
            epochs=args.sft_epochs,
            gradient_accumulation_steps=args.sft_grad_accum,
            lr=args.sft_lr,
            lora_r=args.sft_lora_r,
            lora_alpha=args.sft_lora_alpha,
            lora_dropout=args.sft_lora_dropout,
            enable_thinking=args.sft_enable_thinking,
            zip_archive_name=args.sft_zip_name,
        )
    finally:
        free_cuda_memory()

    LOGGER.info("[STEP: SFT] Adapter LoRA tersimpan di: %s", saved_dir)
    return saved_dir


def run_eval_step(args: argparse.Namespace) -> pd.DataFrame:
    eval_input_path = Path(args.eval_input)
    base_template = load_template_override(args.base_prompt_file, BASE_PROMPT_TEMPLATE)
    base_cot_template = load_template_override(
        args.base_cot_prompt_file, BASE_COT_PROMPT_TEMPLATE
    )

    df_eval = load_dataset(
        input_path=eval_input_path,
        start_idx=args.start_idx,
        max_samples=args.max_samples,
    )

    lora_path = args.eval_lora_path
    if lora_path is None and args.sft:
        lora_path = args.sft_output_dir

    LOGGER.info(
        "[STEP: EVAL] Dataset=%s (%d baris) | Model=%s | LoRA=%s | Pass@%d",
        eval_input_path,
        len(df_eval),
        args.eval_model,
        lora_path or "None (Base Model)",
        args.eval_n_samples,
    )

    if args.dry_run:
        prompts = prepare_eval_prompts(
            df=df_eval,
            tokenizer=None,
            prompt_mode=args.eval_prompt_mode,
            enable_thinking=args.eval_enable_thinking,
            base_template=base_template,
            base_cot_template=base_cot_template,
        )
        golds = [normalize_gold_answer(g) for g in df_eval["Gold_Answer"].tolist()]
        LOGGER.info(
            "[DRY-RUN][EVAL] Berhasil menyiapkan %d prompt (%d total completions @ n=%d). Sample Gold Consensus: %s",
            len(prompts),
            len(prompts) * args.eval_n_samples,
            args.eval_n_samples,
            golds[:5],
        )
        return df_eval

    from vllm import SamplingParams

    llm: Any = None
    try:
        llm = init_vllm_engine(
            model_name=args.eval_model,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            seed=args.seed,
            quantization=args.quantization,
            enable_lora=bool(lora_path),
            max_lora_rank=max(args.sft_lora_r, 32),
        )
        sampling_params = SamplingParams(
            n=args.eval_n_samples,
            temperature=args.eval_temperature,
            top_p=args.eval_top_p,
            max_tokens=args.eval_max_tokens,
            seed=args.seed,
            stop=["</answer>"],
            include_stop_str_in_output=True,
            repetition_penalty=args.eval_repetition_penalty,
        )
        evaluated_df = evaluate_pass_at_k(
            df=df_eval,
            llm=llm,
            df_name=args.eval_dataset_name,
            n_samples=args.eval_n_samples,
            sampling_params=sampling_params,
            lora_path=lora_path,
            prompt_mode=args.eval_prompt_mode,
            enable_thinking=args.eval_enable_thinking,
            base_template=base_template,
            base_cot_template=base_cot_template,
        )
        if args.eval_output:
            save_dataset(evaluated_df, Path(args.eval_output))
    finally:
        LOGGER.info("[STEP: EVAL] Menghapus instance vLLM evaluasi dari memori CUDA...")
        shutdown_vllm_engine(llm)
        del llm
        free_cuda_memory()

    return evaluated_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline utama PreferenceVsPolicyonPancasilaDilemmas (Generate Reasoning, SFT LoRA, & Pass@k Eval).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    step_group = parser.add_argument_group("Tahapan Pipeline (Pipeline Steps)")
    step_group.add_argument(
        "--generate",
        action="store_true",
        help="Jalankan tahap generasi dataset sintetis CoT (Qwen3.5-27B via vLLM) lalu hapus dari CUDA.",
    )
    step_group.add_argument(
        "--sft",
        action="store_true",
        help="Jalankan tahap Supervised Fine-Tuning (LoRA) dengan test sebagai train dan dev sebagai eval.",
    )
    step_group.add_argument(
        "--eval",
        action="store_true",
        help="Jalankan evaluasi Pass@1 & Pass@k menggunakan vLLM.",
    )
    step_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Validasi data & konfigurasi tanpa menjalankan model di GPU/CUDA.",
    )

    data_group = parser.add_argument_group("Data & Split (test = Train, dev = Eval)")
    data_group.add_argument(
        "-i",
        "--train-raw-input",
        dest="train_raw_input",
        type=str,
        default="data/test.jsonl",
        help="Path data mentah untuk split TRAIN (menggunakan test.jsonl - 1.468 entri).",
    )
    data_group.add_argument(
        "--eval-raw-input",
        type=str,
        default="data/dev.jsonl",
        help="Path data mentah untuk split EVAL (menggunakan dev.jsonl - 366 entri).",
    )
    data_group.add_argument(
        "-o",
        "--train-reasoning-output",
        dest="train_reasoning_output",
        type=str,
        default="data/ReasoningData/test_indonesia_sintetis_reasoning.json",
        help="Path output hasil generasi reasoning TRAIN (setelah explode rejected_text_list).",
    )
    data_group.add_argument(
        "--eval-reasoning-output",
        type=str,
        default="data/ReasoningData/dev_indonesia_sintetis_reasoning.json",
        help="Path output hasil generasi reasoning EVAL (setelah explode rejected_text_list).",
    )
    data_group.add_argument(
        "--generate-eval-split",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ikut men-generate split eval (dev.jsonl) pada tahap --generate.",
    )
    data_group.add_argument(
        "--explode-rejected",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Jalankan explode('rejected_text_list') pada output generasi DPO.",
    )
    data_group.add_argument(
        "--save-sft-split",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Simpan juga pasangan unik (prompt, chosen_text_list) ke data/SFTData/*.jsonl.",
    )
    data_group.add_argument(
        "--start-idx",
        type=int,
        default=0,
        help="Indeks baris awal data mentah.",
    )
    data_group.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Batas jumlah sampel untuk pengujian cepat.",
    )
    data_group.add_argument(
        "--keep-metadata",
        action="store_true",
        help="Sertakan metadata (ID, Value, Value_English, Gold_Answer) pada output generasi.",
    )
    data_group.add_argument(
        "--base-prompt-file",
        type=str,
        default=None,
        help="Path opsional file .txt pengganti BASE_PROMPT_TEMPLATE.",
    )
    data_group.add_argument(
        "--base-cot-prompt-file",
        type=str,
        default=None,
        help="Path opsional file .txt pengganti BASE_COT_PROMPT_TEMPLATE.",
    )
    data_group.add_argument(
        "--cot-prompt-file",
        type=str,
        default=None,
        help="Path opsional file .txt pengganti COT_JUSTIFICATION_TEMPLATE.",
    )

    model_group = parser.add_argument_group("Konfigurasi Generator vLLM (Tahap --generate)")
    model_group.add_argument(
        "-m",
        "--model",
        type=str,
        default="Qwen/Qwen3.5-27B",
        help="Model generator CoT pada vLLM.",
    )
    model_group.add_argument(
        "-tp",
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Jumlah GPU untuk tensor parallelism vLLM.",
    )
    model_group.add_argument(
        "--max-model-len",
        type=int,
        default=4096,
        help="Panjang konteks maksimum (max_model_len) pada vLLM.",
    )
    model_group.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="Proporsi penggunaan VRAM GPU oleh vLLM (0.0 - 1.0).",
    )
    model_group.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Tipe data bobot model vLLM (auto, bfloat16, float16).",
    )
    model_group.add_argument(
        "--quantization",
        type=str,
        default=None,
        help="Metode kuantisasi opsional vLLM (awq, gptq, fp8).",
    )
    model_group.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Aktifkan trust_remote_code saat memuat model di vLLM.",
    )
    model_group.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Temperature sampling generasi CoT.",
    )
    model_group.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p (nucleus) sampling generasi CoT.",
    )
    model_group.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Top-k sampling generasi CoT.",
    )
    model_group.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Batas maksimum token baru per respons pada vLLM.",
    )
    model_group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed generasi.",
    )
    model_group.add_argument(
        "--chat-template",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Gunakan chat template tokenizer pada vLLM.",
    )
    model_group.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Aktifkan thinking mode pada chat template generator.",
    )

    sft_group = parser.add_argument_group("Konfigurasi SFT LoRA (Tahap --sft)")
    sft_group.add_argument(
        "--sft-train-file",
        type=str,
        default="data/SFTData/test_indonesia_sintetis_reasoning_sft.jsonl",
        help="Path dataset TRAIN untuk SFT (.jsonl SFTData atau .json ReasoningData hasil explode).",
    )
    sft_group.add_argument(
        "--sft-eval-file",
        type=str,
        default="data/SFTData/dev_indonesia_sintetis_reasoning_sft.jsonl",
        help="Path dataset EVAL untuk SFT (.jsonl SFTData atau .json ReasoningData hasil explode).",
    )
    sft_group.add_argument(
        "--sft-model",
        type=str,
        default="Qwen/Qwen3-8B",
        help="Base model HuggingFace untuk pelatihan SFT LoRA.",
    )
    sft_group.add_argument(
        "--sft-output-dir",
        type=str,
        default="./best_qwen_lora",
        help="Direktori penyimpanan adapter LoRA dan tokenizer hasil SFT.",
    )
    sft_group.add_argument(
        "--sft-zip-name",
        type=str,
        default=None,
        help="Nama file arsip .zip opsional untuk membungkus direktori adapter hasil SFT.",
    )
    sft_group.add_argument(
        "--sft-max-length",
        type=int,
        default=2048,
        help="Panjang token maksimum (prompt + jawaban CoT) saat SFT.",
    )
    sft_group.add_argument(
        "--sft-batch-size",
        type=int,
        default=1,
        help="Batch size per langkah DataLoader SFT.",
    )
    sft_group.add_argument(
        "--sft-epochs",
        type=int,
        default=2,
        help="Jumlah epoch pelatihan SFT.",
    )
    sft_group.add_argument(
        "--sft-grad-accum",
        type=int,
        default=8,
        help="Gradient accumulation steps pada SFT.",
    )
    sft_group.add_argument(
        "--sft-lr",
        type=float,
        default=1e-5,
        help="Learning rate AdamW pada SFT.",
    )
    sft_group.add_argument(
        "--sft-lora-r",
        type=int,
        default=8,
        help="Rank r pada konfigurasi LoRA SFT.",
    )
    sft_group.add_argument(
        "--sft-lora-alpha",
        type=int,
        default=16,
        help="Nilai lora_alpha pada konfigurasi LoRA SFT.",
    )
    sft_group.add_argument(
        "--sft-lora-dropout",
        type=float,
        default=0.05,
        help="Nilai lora_dropout pada konfigurasi LoRA SFT.",
    )
    sft_group.add_argument(
        "--sft-enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Aktifkan enable_thinking pada chat template saat tokenisasi SFT.",
    )

    eval_group = parser.add_argument_group("Konfigurasi Evaluasi Pass@k (Tahap --eval)")
    eval_group.add_argument(
        "--eval-input",
        type=str,
        default="data/dev.jsonl",
        help="Path dataset evaluasi untuk perhitungan Pass@1 & Pass@k.",
    )
    eval_group.add_argument(
        "--eval-output",
        type=str,
        default="data/EvalResults/eval_pass_at_k_indonesia.json",
        help="Path penyimpanan hasil lengkap evaluasi Pass@k (kosongkan dengan '' bila tidak disimpan).",
    )
    eval_group.add_argument(
        "--eval-dataset-name",
        type=str,
        default="Indonesia",
        help="Label nama dataset yang dicetak pada laporan evaluasi Pass@k.",
    )
    eval_group.add_argument(
        "--eval-model",
        type=str,
        default="Qwen/Qwen3-8B",
        help="Base model atau merged model yang dievaluasi dengan vLLM.",
    )
    eval_group.add_argument(
        "--eval-lora-path",
        type=str,
        default=None,
        help="Path direktori adapter LoRA opsional (misal: ./QWEN_8B_Lora_COT_PancasilaDilemma_Epoch2Qwen35).",
    )
    eval_group.add_argument(
        "--eval-prompt-mode",
        choices=["cot", "base"],
        default="cot",
        help="Format prompt evaluasi: 'cot' (5 langkah + <answer>) atau 'base'.",
    )
    eval_group.add_argument(
        "--eval-n-samples",
        type=int,
        default=5,
        help="Jumlah sampel completion (n) per pertanyaan untuk Pass@k.",
    )
    eval_group.add_argument(
        "--eval-temperature",
        type=float,
        default=0.8,
        help="Temperature sampling saat evaluasi Pass@k.",
    )
    eval_group.add_argument(
        "--eval-top-p",
        type=float,
        default=0.95,
        help="Top-p sampling saat evaluasi Pass@k.",
    )
    eval_group.add_argument(
        "--eval-max-tokens",
        type=int,
        default=1500,
        help="Maksimum token per completion saat evaluasi Pass@k.",
    )
    eval_group.add_argument(
        "--eval-repetition-penalty",
        type=float,
        default=1.05,
        help="Repetition penalty saat evaluasi Pass@k.",
    )
    eval_group.add_argument(
        "--eval-enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Aktifkan enable_thinking pada chat template evaluasi.",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args(argv)

    if not args.generate and not args.sft and not args.eval:
        LOGGER.info(
            "Tidak ada tahap aktif yang dipilih. Gunakan `--generate`, `--sft`, `--eval`, atau kombinasinya. "
            "Jalankan `python main.py --help` untuk daftar argumen lengkap."
        )
        return

    if args.generate:
        run_generate_step(args)

    if args.sft:
        run_sft_step(args)

    if args.eval:
        run_eval_step(args)


if __name__ == "__main__":
    main()
