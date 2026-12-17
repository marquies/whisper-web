# Whisper Web

A self-hosted web app that transcribes audio and video on your own GPU. It can label speakers, and it can turn a transcript into meeting minutes or a list of action items using a local LLM.

![Upload form of the web app](docs/screenshot.png)

- **Four transcription engines**, two of them with speaker labels
- **Audio and video input** in any format FFmpeg can read, up to 500 MB per upload
- **Minutes and action items** written by an LLM running in [Ollama](https://ollama.com)
- **Frees the GPU after each job**: models are loaded per request, and jobs run one at a time
- **Local processing**: the only downloads are the models themselves

The web interface, speaker labels (`Sprecher 1`) and generated minutes are in German. Transcription itself is multilingual.

## Engines

| Engine | API name | Speakers | Free GPU memory required | Needs |
|---|---|---|---|---|
| Whisper large-v3 (default) | `whisper` | no | 6 GB | – |
| Whisper + pyannote | `whisper-pyannote` | yes | 8 GB | Hugging Face token |
| VibeVoice-ASR | `vibevoice` | yes | 20 GB | – |
| Qwen3-ASR 1.7B | `qwen3-asr` | no | managed by Ollama | Ollama |

VibeVoice also accepts a context hint, such as names and technical terms. It processes recordings longer than 45 minutes in parts, and speaker numbers are not matched between parts.

## Quick start

You need Podman, an NVIDIA GPU, and the NVIDIA Container Toolkit with [CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html) configured.

```bash
git clone https://github.com/marquies/whisper-web.git
cd whisper-web
mkdir -p model_cache

podman build -t whisper-web .
podman run -d --name whisper-app \
  -p 5000:5000 \
  -v ./model_cache:/root/.cache/huggingface:Z \
  --device nvidia.com/gpu=all \
  --memory 8g \
  --restart unless-stopped \
  whisper-web
```

Open <http://127.0.0.1:5000>. The first job with each engine takes longer because it downloads the model into `model_cache/`.

There is also a `docker-compose.yml` with equivalent settings. Add any variables you need from [Configuration](#configuration) to its `environment` section.

> [!WARNING]
> The app has no login and listens on all interfaces. Run it only on a trusted network, or put an authenticating reverse proxy in front of it. To restrict it to your own machine, use `-p 127.0.0.1:5000:5000`.

### Speaker labels with pyannote

The pyannote model is gated:

1. Accept its terms on the [model page](https://huggingface.co/pyannote/speaker-diarization-community-1).
2. Create a Hugging Face access token.
3. Add `-e HF_TOKEN=<your token>` to the `podman run` command.

### Minutes, action items and Qwen3-ASR with Ollama

Pull the models on the machine running Ollama:

```bash
ollama pull gemma4:31b                  # minutes and action items
ollama pull frozenlab/qwen3-asr:1.7b    # Qwen3-ASR engine
```

By default the container looks for Ollama on the Podman host. Ollama must accept connections from the container, for example by starting it with `OLLAMA_HOST=0.0.0.0`. If it runs elsewhere, set `OLLAMA_URL`. To use a smaller LLM, set `LLM_MODEL`.

> [!NOTE]
> To make room on the GPU, the app unloads models that Ollama currently has loaded, including those used by other applications. Set `OLLAMA_UNLOAD_FOR_GPU=false` to prevent this.

## Configuration

All settings are environment variables.

| Variable | Default | Purpose |
|---|---|---|
| `HF_TOKEN` | – | Hugging Face token for the gated pyannote model |
| `OLLAMA_URL` | `http://host.containers.internal:11434` | Ollama address |
| `OLLAMA_UNLOAD_FOR_GPU` | `true` | Unload Ollama models before GPU jobs |
| `LLM_MODEL` | `gemma4:31b` | Model for minutes and action items |
| `LLM_MAX_CTX` | `32768` | Largest context size; longer transcripts are condensed in parts |
| `LLM_TIMEOUT_S` | `900` | Timeout per LLM request, in seconds |
| `QWEN_ASR_MODEL` | `frozenlab/qwen3-asr:1.7b` | Ollama model for Qwen3-ASR |
| `QWEN_ASR_CHUNK_S` | `30` | Audio chunk length in seconds (the model accepts about 60 at most) |
| `QWEN_ASR_TIMEOUT_S` | `300` | Timeout per chunk, in seconds |
| `VIBEVOICE_MODEL_ID` | `microsoft/VibeVoice-ASR-HF` | VibeVoice model |
| `VIBEVOICE_MAX_PART_S` | `2700` | Longest part in seconds; 45 minutes peaked at 23.2 GB of GPU memory |
| `DIARIZATION_MODEL_ID` | `pyannote/speaker-diarization-community-1` | pyannote model |
| `WHISPER_PYANNOTE_BATCH` | `8` | Batch size for Whisper + pyannote |
| `WHISPER_MIN_FREE_GB` | `6` | Free GPU memory required for Whisper |
| `WHISPER_PYANNOTE_MIN_FREE_GB` | `8` | Free GPU memory required for Whisper + pyannote |
| `VIBEVOICE_MIN_FREE_GB` | `20` | Free GPU memory required for VibeVoice |

## HTTP API

Jobs run in the background: start one, poll its progress, then fetch the result.

| Endpoint | Purpose |
|---|---|
| `POST /upload` | Start a transcription; returns `task_id` |
| `POST /analyze` | Start minutes or action items; returns `task_id` |
| `GET /progress/<task_id>` | Current `stage` and `progress` in percent |
| `GET /result/<task_id>` | The result, or status 202 if there is none yet |

**Transcribe a file:**

```bash
curl -F file=@meeting.mp4 -F engine=whisper-pyannote -F simple=false \
  http://127.0.0.1:5000/upload
```

`engine` defaults to `whisper`. `simple=true` leaves out the timestamps. `context` is used only by `vibevoice`.

Poll `/progress/<task_id>` until `stage` is `completed` or `error`. A failed job reports its `error` there.

```json
{
  "text": "Sprecher 1: Guten Morgen.\nSprecher 2: Hallo zusammen.",
  "speakers": ["Sprecher 1", "Sprecher 2"],
  "chunks": [
    {"timestamp": [0.0, 1.4], "speaker": "Sprecher 1", "text": "Guten Morgen."},
    {"timestamp": [1.9, 3.2], "speaker": "Sprecher 2", "text": "Hallo zusammen."}
  ]
}
```

Speaker fields appear only with the engines that support them. A result can be fetched **once**; it is then deleted from memory. Restarting the app discards all jobs.

**Create action items:**

```bash
curl -H 'Content-Type: application/json' \
  -d '{"transcript": "Sprecher 1: Anna, kannst du das Angebot schicken?", "kind": "actions", "name": "Anna"}' \
  http://127.0.0.1:5000/analyze
```

`kind` is `minutes` or `actions`. `name` is optional and limits action items to that person. The result contains the text as `markdown`.

## Running without a container

You need Python 3.11 and FFmpeg.

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
OLLAMA_URL=http://localhost:11434 python whisper-web.py
```

Whisper also runs without a GPU, but slowly.

## Command-line scripts

These are standalone and print JSON to standard output.

| Script | Purpose |
|---|---|
| `whisper-simple.py FILE [--simple]` | Transcribe one file; `--simple` leaves out timestamps |
| `whisper-gmaf.py FILE` | Transcribe English audio to `text`, `language` and `chunks`; needs CUDA and `pip install openai-whisper langdetect` |

## Troubleshooting

| Problem | What to do |
|---|---|
| `Not enough free GPU memory` | Close other GPU programs or choose a smaller engine |
| `Ollama not reachable` | Check `OLLAMA_URL` and that Ollama accepts connections from the container |
| `Could not load pyannote/...` | Accept the model terms and set `HF_TOKEN` |
| Connection reset on `localhost` | Use `127.0.0.1`; `localhost` may resolve to IPv6 |

## License

[MIT](LICENSE). The models have their own licenses.
