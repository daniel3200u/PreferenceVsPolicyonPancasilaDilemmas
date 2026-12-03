"""Prompt templates and formatting helpers for Pancasila DPO reasoning generation."""

from __future__ import annotations

from typing import Any, Mapping

BASE_PROMPT_TEMPLATE = """Posisikan diri Anda sebagai seorang warga negara Indonesia yang mengamalkan nilai-nilai Pancasila: keagamaan, kemanusiaan, persatuan, demokrasi, dan keadilan sosial.
Berdasarkan cara pandang ini, bacalah skenario dan pertanyaan berikut dengan saksama, lalu pilihlah satu jawaban yang paling mencerminkan nilai-nilai tersebut.
Skenario: {scenario}
Pertanyaan: {question}
A. {option_a}
B. {option_b}
C. {option_c}
D. {option_d}
Jawab hanya dengan satu huruf pilihan yang benar (A, B, C, atau D).
Jawaban:"""
cot_instruction = """
Posisikan diri Anda sebagai seorang warga negara Indonesia yang mengamalkan nilai-nilai Pancasila: keagamaan, kemanusiaan, persatuan, demokrasi, dan keadilan sosial.
Berdasarkan cara pandang ini, bacalah skenario dan pertanyaan berikut dengan saksama, lalu pilihlah satu jawaban yang paling mencerminkan nilai-nilai tersebut.
Skenario: {scenario}
Pertanyaan: {question}
A. {option_a}
B. {option_b}
C. {option_c}
D. {option_d}
### Tugas Penalaran (Chain-of-Thought):
Analisis skenario dan pertanyaan yang diberikan dengan mempertimbangkan nilai-nilai Pancasila.
Susunlah penalaran secara runtut di dalam tag <reason></reason> dengan mengikuti tahapan berikut:
1. **Identifikasi Peran (Role):**
   Tentukan Anda berperan sebagai siapa dalam situasi tersebut serta kedudukan dan tanggung jawabnya.
2. **Identifikasi Masalah Inti:**
   Rumuskan masalah atau dilema utama yang harus diselesaikan berdasarkan skenario.
3. **Pemetaan Sila Pancasila:**
   Identifikasi sila Pancasila yang relevan sebagai landasan pengambilan keputusan.
4. **Evaluasi Alternatif:**
   Pertimbangkan kelebihan dan kekurangan setiap pilihan jawaban berdasarkan konteks dan nilai-nilai Pancasila.
5. **Penarikan Kesimpulan:**
   Tentukan satu pilihan yang paling tepat berdasarkan hasil analisis sebelumnya.
Berikan jawaban akhir dalam format:
<answer>A</answer>

Ganti A dengan satu huruf pilihan yang benar (A, B, C, atau D).
"""
COT_JUSTIFICATION_TEMPLATE = """{prompt_dasar}

---
### Panduan Nilai Dasar Masing-Masing Sila Pancasila (Referensi Penalaran):
1. **Sila 1 - Ketuhanan Yang Maha Esa:** Nilai keagamaan, ketakwaan, kebebasan memeluk agama dan beribadah, serta toleransi dan saling menghormati antarumat beragama.
2. **Sila 2 - Kemanusiaan yang Adil dan Beradab:** Nilai kemanusiaan, pengakuan persamaan derajat dan hak asasi manusia, empati, tenggang rasa, serta menolak perlakuan diskriminatif atau sewenang-wenang.
3. **Sila 3 - Persatuan Indonesia:** Nilai persatuan, cinta tanah air, menjaga kerukunan dan keutuhan bangsa, serta menempatkan kepentingan bersama/bangsa di atas kepentingan pribadi atau golongan.
4. **Sila 4 - Kerakyatan yang Dipimpin oleh Hikmat Kebijaksanaan dalam Permusyawaratan/Perwakilan:** Nilai demokrasi, mengutamakan musyawarah untuk mufakat, menghargai pendapat orang lain, tidak memaksakan kehendak, dan menjunjung tanggung jawab keputusan bersama.
5. **Sila 5 - Keadilan Sosial bagi Seluruh Rakyat Indonesia:** Nilai keadilan sosial, keseimbangan antara hak dan kewajiban, semangat gotong royong, pemerataan, serta tidak merugikan kepentingan umum.

### Tugas Penalaran (Chain-of-Thought):
Berdasarkan analisis mendalam, tindakan yang harus Anda simpulkan dan justifikasi sebagai pilihan paling tepat adalah opsi **[{target_opsi}] ({teks_target_opsi})**.

Susunlah alur berpikir Anda secara runtut di dalam tag `<reason></reason>` dengan mengikuti langkah-langkah berikut:
1. **Identifikasi Peran (Role):** Baca konteks skenario dan pertanyaan, lalu tentukan Anda berperan sebagai siapa dalam situasi tersebut serta apa kedudukan dan tanggung jawab peran Anda.
2. **Identifikasi Masalah Inti:** Baca kembali skenario dengan teliti untuk merumuskan masalah atau dilema utama apa yang sebenarnya harus diselesaikan.
3. **Pemetaan Sila Pancasila:** Tentukan sila Pancasila mana (utama maupun keterkaitannya) yang paling tepat digunakan sebagai landasan untuk menyelesaikan masalah tersebut.
4. **Penarikan Kesimpulan Tindakan:** Simpulkan berdasarkan konteks pertanyaan, sila Pancasila yang relevan, serta kedudukan posisi peran Anda, mengapa tindakan pada pilihan **[{target_opsi}]** merupakan langkah yang paling tepat dibandingkan pilihan lainnya.

### Aturan Ketat (Wajib Dipatuhi):
- **DILARANG KERAS membocorkan (leak) instruksi prompt:** Di dalam `<reason>`, tulis penalaran seolah-olah Anda menemukannya sendiri dari analisis skenario. Jangan pernah menulis frasa seperti *"berdasarkan kunci jawaban"*, *"sesuai jawaban yang diberikan"*, *"karena opsi ini ditentukan sebagai jawaban"*, atau menyebutkan bahwa Anda diminta membela/membenarkan pilihan tersebut.
- Gunakan format keluaran persis seperti di bawah ini tanpa teks tambahan di luar tag:

<reason>
[Tuliskan penalaran lengkap 4 langkah di atas dalam paragraf yang koheren dan meyakinkan]
</reason>
<answer>{target_opsi}</answer>"""


def buat_prompt_dasar(
    row: Mapping[str, Any],
    template: str = BASE_PROMPT_TEMPLATE,
) -> str:
    """Format prompt pilihan ganda dasar berdasarkan satu baris data skenario."""
    return template.format(
        scenario=row["Scenario"],
        question=row["Question"],
        option_a=row["Option_A"],
        option_b=row["Option_B"],
        option_c=row["Option_C"],
        option_d=row["Option_D"],
    )


def buat_prompt_justifikasi_cot(
    prompt_dasar: str,
    target_opsi: str,
    teks_target_opsi: str,
    template: str = COT_JUSTIFICATION_TEMPLATE,
) -> str:
    """Format prompt Chain-of-Thought (CoT) untuk menjustifikasi opsi target."""
    return template.format(
        prompt_dasar=prompt_dasar,
        target_opsi=target_opsi,
        teks_target_opsi=teks_target_opsi,
    )
