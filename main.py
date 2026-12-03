"""Entry point utama pipeline PreferenceVsPolicyonPancasilaDilemmas."""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts.generating_reasoning import (
    generate_synthetic_dpo_dataset,
    load_dataset,
    load_template_override,
    prepare_batch_prompts,
    save_dataset,
)
from scripts.prompt_templates import (
    BASE_PROMPT_TEMPLATE,
    COT_JUSTIFICATION_TEMPLATE,
    cot_instruction
)

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams

LOGGER = logging.getLogger(__name__)


def init_vllm_engine(args: argparse.Namespace) -> tuple[LLM, SamplingParams]:
    """Menginisialisasi instance LLM dan SamplingParams dari vLLM."""
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise ImportError(
            "Paket 'vllm' belum terpasang di environment ini. "
            "Jalankan `pip install -r requirements.txt` pada mesin dengan GPU CUDA, "
            "atau tambahkan `--dry-run` untuk menguji pembuatan prompt."
        ) from exc

    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "tensor_parallel_size": args.tensor_parallel_size,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "dtype": args.dtype,
        "trust_remote_code": args.trust_remote_code,
        "seed": args.seed,
    }
    if args.quantization:
        llm_kwargs["quantization"] = args.quantization

    LOGGER.info("Menginisialisasi model vLLM: %s", args.model)
    llm = LLM(**llm_kwargs)

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        seed=args.seed,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )
    return llm, sampling_params


def shutdown_vllm_engine(llm: Any) -> None:
    """Menutup worker/executor internal pada objek LLM sebelum objek dihapus."""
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
    """Membersihkan process group paralel vLLM, garbage collector, dan cache VRAM CUDA."""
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
                "Model vLLM telah dihapus dari CUDA (allocated: %.1f MB, reserved: %.1f MB).",
                allocated_mb,
                reserved_mb,
            )
    except ImportError:
        pass


def run_generate_step(args: argparse.Namespace) -> Path:
    """Menjalankan tahap generasi dataset sintetis DPO lalu membebaskan VRAM CUDA."""
    input_path = Path(args.input)
    output_path = Path(args.output)

    LOGGER.info("[STEP: GENERATE] Memuat dataset dari: %s", input_path)
    df = load_dataset(
        input_path=input_path,
        start_idx=args.start_idx,
        max_samples=args.max_samples,
    )
    LOGGER.info("[STEP: GENERATE] Jumlah sampel yang diproses: %d baris", len(df))

    base_template = load_template_override(args.base_prompt_file, BASE_PROMPT_TEMPLATE)
    cot_template = load_template_override(args.cot_prompt_file, COT_JUSTIFICATION_TEMPLATE)

    if args.dry_run:
        hasil_awal, batch_prompts, metadata_mapping = prepare_batch_prompts(
            df=df,
            tokenizer=None,
            use_chat_template=False,
            enable_thinking=args.enable_thinking,
            base_template=base_template,
            cot_template=cot_template,
            keep_metadata=args.keep_metadata,
        )
        LOGGER.info(
            "[DRY-RUN] Berhasil menyiapkan %d prompt dari %d baris data.",
            len(batch_prompts),
            len(hasil_awal),
        )
        if batch_prompts:
            row_idx, tipe, opsi = metadata_mapping[0]
            LOGGER.info(
                "[DRY-RUN] Contoh prompt pertama (baris=%d, tipe=%s, opsi=%s):\n%s",
                row_idx,
                tipe,
                opsi,
                batch_prompts[0],
            )
        return output_path

    llm: Any = None
    try:
        llm, sampling_params = init_vllm_engine(args)
        df_siap_dpo = generate_synthetic_dpo_dataset(
            df=df,
            llm=llm,
            sampling_params=sampling_params,
            use_chat_template=args.chat_template,
            enable_thinking=args.enable_thinking,
            base_template=base_template,
            cot_template=cot_template,
            keep_metadata=args.keep_metadata,
        )
        if not df_siap_dpo.empty:
            LOGGER.info(
                "[STEP: GENERATE] Ringkasan baris pertama: chosen=%d, rejected=%d",
                len(df_siap_dpo.iloc[0]["chosen_text_list"]),
                len(df_siap_dpo.iloc[0]["rejected_text_list"]),
            )
        save_dataset(df_siap_dpo, output_path)
    finally:
        LOGGER.info("[STEP: GENERATE] Menghapus instance vLLM dan membebaskan memori CUDA...")
        shutdown_vllm_engine(llm)
        del llm
        free_cuda_memory()

    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Membuat parser argumen CLI untuk pipeline utama."""
    parser = argparse.ArgumentParser(
        description="Pipeline utama PreferenceVsPolicyonPancasilaDilemmas.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Grup Tahapan Pipeline
    step_group = parser.add_argument_group("Tahapan Pipeline (Pipeline Steps)")
    step_group.add_argument(
        "--generate",
        action="store_true",
        help="Jalankan tahap pembuatan dataset sintetis CoT DPO menggunakan vLLM.",
    )
    step_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Validasi data & tampilkan contoh prompt tanpa menginisialisasi vLLM/GPU.",
    )

    # Grup Data & Prompt Template
    data_group = parser.add_argument_group("Data & Prompt Template")
    data_group.add_argument(
        "-i",
        "--input",
        type=str,
        default="data/dev.jsonl",
        help="Path ke file dataset input (.jsonl, .json, atau .csv) untuk tahap --generate.",
    )
    data_group.add_argument(
        "-o",
        "--output",
        type=str,
        default="data/ReasoningData/dataset_indonesia_sintetis_dpo_dev.json",
        help="Path file dataset sintetis DPO (hasil --generate atau input tahap berikutnya).",
    )
    data_group.add_argument(
        "--start-idx",
        type=int,
        default=0,
        help="Indeks baris awal dataset yang diproses pada tahap --generate.",
    )
    data_group.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Batas maksimum jumlah baris yang diproses pada tahap --generate.",
    )
    data_group.add_argument(
        "--keep-metadata",
        action="store_true",
        help="Sertakan kolom metadata (ID, Value, Value_English, Gold_Answer) pada output generasi.",
    )
    data_group.add_argument(
        "--base-prompt-file",
        type=str,
        default=None,
        help="Path opsional ke file .txt pengganti BASE_PROMPT_TEMPLATE.",
    )
    data_group.add_argument(
        "--cot-prompt-file",
        type=str,
        default=None,
        help="Path opsional ke file .txt pengganti COT_JUSTIFICATION_TEMPLATE.",
    )

    # Grup Konfigurasi Model vLLM
    model_group = parser.add_argument_group("Konfigurasi Model & vLLM (Tahap --generate)")
    model_group.add_argument(
        "-m",
        "--model",
        type=str,
        default="aisingapore/Qwen-SEA-LION-v5-27B",
        help="Nama model HuggingFace atau path model lokal untuk generasi.",
    )
    model_group.add_argument(
        "-tp",
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Jumlah GPU untuk tensor parallelism.",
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
        help="Tipe data bobot model (misal: auto, bfloat16, float16).",
    )
    model_group.add_argument(
        "--quantization",
        type=str,
        default=None,
        help="Metode kuantisasi model jika digunakan (misal: awq, gptq, fp8).",
    )
    model_group.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Aktifkan trust_remote_code saat memuat model/tokenizer dari HuggingFace.",
    )

    # Grup Sampling & Chat Template
    gen_group = parser.add_argument_group("Sampling & Chat Template (Tahap --generate)")
    gen_group.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Temperature sampling generasi teks.",
    )
    gen_group.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p (nucleus) sampling.",
    )
    gen_group.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Top-k sampling.",
    )
    gen_group.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Batas maksimum token baru yang dihasilkan per prompt.",
    )
    gen_group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed untuk reprodusibilitas.",
    )
    gen_group.add_argument(
        "--chat-template",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Gunakan chat template bawaan tokenizer model.",
    )
    gen_group.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Aktifkan mode thinking pada chat template (khusus model Qwen3/SEA-LION).",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Menjalankan pipeline sesuai tahapan yang diminta lewat argparse."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args(argv)

    if args.generate:
        synthetic_dataset_path = run_generate_step(args)
        LOGGER.info("Tahap --generate selesai. Dataset: %s", synthetic_dataset_path)
    else:
        LOGGER.info(
            "Tahap --generate dilewati (flag `--generate` tidak diaktifkan). "
            "Gunakan `python main.py --generate` untuk menjalankan generasi dataset sintetis."
        )

    # TODO: Tambahkan tahapan pipeline berikutnya di sini (misal: --train-dpo, --train-policy, --eval)
    # Pada titik ini, objek LLM dari vLLM sudah dihapus sepenuhnya dari VRAM CUDA.


if __name__ == "__main__":
    main()
