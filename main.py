
import re
import subprocess
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager

import gradio
import soundfile as sf
import torch

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from faster_whisper import WhisperModel
from transformers import AutoModelForSeq2SeqLM, T5Tokenizer


SUMMARY_MODEL = "cointegrated/rut5-base-absum"

whisper = None
tokenizer = None
summary_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global whisper, tokenizer, summary_model

    print("Загружаем Whisper...")
    whisper = WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )

    print("Загружаем ruT5...")
    tokenizer = T5Tokenizer.from_pretrained(SUMMARY_MODEL)
    summary_model = AutoModelForSeq2SeqLM.from_pretrained(
        SUMMARY_MODEL
    )
    summary_model.eval()

    print("Модели загружены!")

    yield


app = FastAPI(
    title="ИИ-конспектировщик",
    lifespan=lifespan
)


HTML_PAGE = """
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ИИ-конспектировщик</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 850px;
            margin: 35px auto;
            padding: 20px;
            background: #f4f6f9;
            color: #222;
        }
        .container {
            background: white;
            padding: 25px;
            border-radius: 12px;
        }
        button {
            padding: 12px 18px;
            margin: 5px;
            border: none;
            border-radius: 7px;
            background: #315fce;
            color: white;
            cursor: pointer;
        }
        button:disabled {
            background: #999;
            cursor: not-allowed;
        }
        textarea {
            width: 100%;
            min-height: 150px;
            margin-top: 8px;
            padding: 10px;
            box-sizing: border-box;
        }
        .section {
            margin-top: 22px;
        }
        #status {
            margin-top: 15px;
            color: #315fce;
        }
    </style>
</head>
<body>
<div class="container">
    <h1>ИИ-конспектировщик</h1>
    <p>Запишите лекцию или загрузите аудиофайл.</p>

    <div class="section">
        <h3>Запись с микрофона</h3>
        <button id="start">Начать запись</button>
        <button id="stop" disabled>Остановить запись</button>
    </div>

    <div class="section">
        <h3>Или загрузите аудио</h3>
        <input type="file" id="audioFile" accept="audio/*">
    </div>

    <div class="section">
        <button id="process">Сделать конспект</button>
        <p id="status"></p>
    </div>

    <div class="section">
        <h3>Расшифровка</h3>
        <textarea id="transcript" readonly></textarea>
    </div>

    <div class="section">
        <h3>Конспект</h3>
        <textarea id="summary" readonly></textarea>
        <p><a id="download" style="display:none">Скачать конспект (.txt)</a></p>
    </div>
</div>

<script>
let recorder;
let recordedBlob = null;
let audioChunks = [];

const startButton = document.getElementById("start");
const stopButton = document.getElementById("stop");
const processButton = document.getElementById("process");
const statusText = document.getElementById("status");

startButton.onclick = async () => {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            audio: true
        });

        recorder = new MediaRecorder(stream);
        audioChunks = [];

        recorder.ondataavailable = event => {
            if (event.data.size > 0) {
                audioChunks.push(event.data);
            }
        };

        recorder.onstop = () => {
            recordedBlob = new Blob(audioChunks, {
                type: recorder.mimeType
            });
            stream.getTracks().forEach(track => track.stop());
            statusText.textContent = "Запись завершена!";
        };

        recorder.start();
        startButton.disabled = true;
        stopButton.disabled = false;
        statusText.textContent = "Идёт запись...";
    } catch (error) {
        statusText.textContent = "Не удалось получить доступ к микрофону.";
    }
};

stopButton.onclick = () => {
    if (recorder && recorder.state === "recording") {
        recorder.stop();
    }
    startButton.disabled = false;
    stopButton.disabled = true;
};

processButton.onclick = async () => {
    const fileInput = document.getElementById("audioFile");
    let audioFile = fileInput.files[0];

    if (!audioFile && recordedBlob) {
        audioFile = new File(
            [recordedBlob],
            "recording.webm",
            {type: recordedBlob.type}
        );
    }

    if (!audioFile) {
        statusText.textContent = "Сначала запишите или загрузите аудио.";
        return;
    }

    const formData = new FormData();
    formData.append("file", audioFile);

    processButton.disabled = true;
    statusText.textContent = "Обрабатываем аудио. Это может занять время...";

    try {
        const response = await fetch("/process", {
            method: "POST",
            body: formData
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || "Ошибка обработки.");
        }

        document.getElementById("transcript").value = result.transcript;
        document.getElementById("summary").value = result.summary;

        const download = document.getElementById("download");
        download.href = result.download_url;
        download.style.display = "inline";
        download.textContent = "Скачать конспект (.txt)";

        statusText.textContent = "Конспект успешно создан!";
    } catch (error) {
        statusText.textContent = "Ошибка: " + error.message;
    } finally {
        processButton.disabled = false;
    }
};
</script>
</body>
</html>
"""


def split_into_chunks(text, max_tokens=400):
    sentences = re.split(r"(?<=[.!?…])\s+", text.strip())

    chunks = []
    current = []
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

        if len(ids) > max_tokens:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_length = 0

            for start in range(0, len(ids), max_tokens):
                part = ids[start:start + max_tokens]
                chunks.append(
                    tokenizer.decode(
                        part,
                        skip_special_tokens=True
                    )
                )
            continue

        if current_length + len(ids) > max_tokens:
            chunks.append(" ".join(current))
            current = []
            current_length = 0

        current.append(sentence)
        current_length += len(ids)

    if current:
        chunks.append(" ".join(current))

    return chunks


def transcribe_audio(audio_path):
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
            "Ошибка преобразования аудио: " +
            result.stderr[-1000:]
        )

    audio_array, sample_rate = sf.read(
        wav_path,
        dtype="float32"
    )

    if sample_rate != 16000:
        raise RuntimeError("Неверная частота аудио.")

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
        raise ValueError("Не удалось распознать речь.")

    return transcript


def summarize_text(text):
    chunks = split_into_chunks(text)
    summaries = []

    for i, chunk in enumerate(chunks, start=1):
        print(f"Обрабатываем часть {i} из {len(chunks)}")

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


@app.get("/", response_class=HTMLResponse)
async def home():
    return HTML_PAGE


@app.post("/process")
async def process_audio(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Не выбран аудиофайл."
        )

    audio_path = None

    try:
        suffix = Path(file.filename).suffix or ".audio"

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp:
            temp.write(await file.read())
            audio_path = temp.name

        transcript = transcribe_audio(audio_path)
        summary = summarize_text(transcript)

        if not summary.strip():
            raise ValueError("Не удалось создать конспект.")

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".txt",
            prefix="konspekt_",
            delete=False
        ) as output_file:
            output_file.write(summary)
            output_path = output_file.name

        return {
            "transcript": transcript,
            "summary": summary,
            "download_url": f"/download/{Path(output_path).name}"
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:
        if audio_path and Path(audio_path).exists():
            Path(audio_path).unlink()


@app.get("/download/{filename}")
async def download_summary(filename: str):
    if not filename.startswith("konspekt_") or not filename.endswith(".txt"):
        raise HTTPException(
            status_code=400,
            detail="Некорректное имя файла."
        )

    file_path = Path(tempfile.gettempdir()) / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Файл не найден."
        )

    return FileResponse(
        file_path,
        media_type="text/plain",
        filename="konspekt.txt"
    )
