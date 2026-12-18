
import re
import subprocess
import tempfile
from pathlib import Path

import gradio as gr
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from transformers import AutoModelForSeq2SeqLM, T5Tokenizer


# Названия моделей
WHISPER_MODEL = "base"
SUMMARY_MODEL = "cointegrated/rut5-base-absum"

print("Загружаем Whisper...")
whisper = WhisperModel(
    WHISPER_MODEL,
    device="cpu",
    compute_type="int8"
)

print("Загружаем ruT5...")
tokenizer = T5Tokenizer.from_pretrained(SUMMARY_MODEL)
summary_model = AutoModelForSeq2SeqLM.from_pretrained(
    SUMMARY_MODEL
)
summary_model.eval()

print("Модели успешно загружены!")


def convert_audio(audio_path):
    """Преобразование аудио в WAV 16 kHz mono."""
    if not audio_path:
        raise ValueError("Сначала запишите или загрузите аудио.")

    wav_path = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ).name

    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(audio_path),
            "-ar", "16000",
            "-ac", "1",
            wav_path
        ],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Не удалось преобразовать аудио. "
            + result.stderr[-1000:]
        )

    return wav_path


def transcribe_audio(audio_path):
    """Расшифровка аудио с помощью Faster-Whisper."""
    wav_path = convert_audio(audio_path)

    audio_array, sample_rate = sf.read(
        wav_path,
        dtype="float32"
    )

    if sample_rate != 16000:
        raise ValueError("Не удалось подготовить аудио с частотой 16 kHz.")

    segments, info = whisper.transcribe(
        audio_array,
        language="ru"
    )

    transcript = "\n".join(
        segment.text.strip()
        for segment in segments
        if segment.text.strip()
    )

    if not transcript.strip():
        raise ValueError("Не удалось распознать речь в аудиозаписи.")

    return transcript


def split_into_chunks(text, max_tokens=400):
    """Разделение текста на части по границам предложений."""
    sentences = re.split(r"(?<=[.!?…])\s+", text.strip())

    chunks = []
    current_sentences = []
    current_length = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        ids = tokenizer.encode(
            sentence,
            add_special_tokens=False
        )

        if not ids:
            continue

        # Если одно предложение слишком длинное,
        # делим его на части по токенам.
        if len(ids) > max_tokens:
            if current_sentences:
                chunks.append(" ".join(current_sentences))
                current_sentences = []
                current_length = 0

            for start in range(0, len(ids), max_tokens):
                part_ids = ids[start:start + max_tokens]
                chunks.append(
                    tokenizer.decode(
                        part_ids,
                        skip_special_tokens=True
                    )
                )
            continue

        if current_length + len(ids) > max_tokens:
            chunks.append(" ".join(current_sentences))
            current_sentences = []
            current_length = 0

        current_sentences.append(sentence)
        current_length += len(ids)

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks


def summarize_text(text):
    """Создание конспекта из частей полной расшифровки."""
    chunks = split_into_chunks(text)
    summaries = []

    for i, chunk in enumerate(chunks, start=1):
        print(f"Суммаризация части {i} из {len(chunks)}")

        inputs = tokenizer(
            chunk,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            output = summary_model.generate(
                **inputs,
                max_new_tokens=120,
                num_beams=4,
                no_repeat_ngram_size=3
            )

        summary = tokenizer.decode(
            output[0],
            skip_special_tokens=True
        )

        if summary.strip():
            summaries.append(summary.strip())

    return "\n\n".join(summaries)


def process_audio(audio_path):
    """Полная обработка аудиозаписи."""
    try:
        transcript = transcribe_audio(audio_path)
        summary = summarize_text(transcript)

        if not summary.strip():
            raise ValueError("Не удалось создать конспект.")

        # Для каждой записи создаётся отдельный TXT-файл.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".txt",
            prefix="konspekt_",
            delete=False
        ) as file:
            file.write(summary)
            file_path = file.name

        return transcript, summary, file_path

    except Exception as error:
        raise gr.Error(str(error))


# Интерфейс приложения
with gr.Blocks(title="ИИ-конспектировщик") as demo:
    gr.Markdown("# ИИ-конспектировщик")
    gr.Markdown(
        "Загрузите аудиофайл или запишите лекцию "
        "с помощью микрофона."
    )

    audio_input = gr.Audio(
        sources=["microphone", "upload"],
        type="filepath",
        label="Аудиозапись"
    )

    process_button = gr.Button("Сделать конспект")

    transcript_output = gr.Textbox(
        label="Расшифровка",
        lines=12
    )

    summary_output = gr.Textbox(
        label="Конспект",
        lines=12
    )

    file_output = gr.File(
        label="Скачать конспект (.txt)"
    )

    process_button.click(
        fn=process_audio,
        inputs=audio_input,
        outputs=[
            transcript_output,
            summary_output,
            file_output
        ]
    )


if __name__ == "__main__":
    demo.queue().launch()
