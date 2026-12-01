# OpenClaw NVIDIA Parakeet (`openclaw-parakeet`)

Plug-and-play local **NVIDIA Parakeet** speech-to-text for OpenClaw on **macOS, Windows, and Linux** (including Apple Silicon, NVIDIA RTX laptops and desktops, and NVIDIA DGX Spark).

## About the NVIDIA Parakeet Models

This plugin runs NVIDIA's open **FastConformer-TDT** automatic speech recognition models locally on your device, with zero cloud audio.

- **[nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)** (default) is a 600-million-parameter multilingual ASR model trained on NVIDIA's [Granary](https://huggingface.co/datasets/nvidia/Granary) corpus. It automatically detects and transcribes **25 European languages** without language prompting: Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Slovak, Slovenian, Spanish, Swedish, Russian, and Ukrainian.
- **[nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)** (selectable in Dictation Settings) is the English-only 600-million-parameter predecessor, also available as an [NVIDIA NIM microservice](https://build.nvidia.com/nvidia/parakeet-tdt-0_6b-v2).

### Model highlights

- **Automatic punctuation and capitalization** out of the box
- **High-throughput, low-latency transcription** on local GPU or CPU
- **Permissive [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en) license**, ready for commercial and non-commercial use
- Try NVIDIA's hosted demo on [Hugging Face Spaces](https://huggingface.co/spaces/nvidia/parakeet-tdt-0.6b-v3) or read the [Technical Report](https://arxiv.org/abs/2509.14128)

### What gets downloaded

Depending on your hardware, the plugin automatically downloads the matching pre-exported weights from Hugging Face (or loads a local model directory you choose):

| Platform / Hardware | Runtime Backend | Default Model Weights | Approx. Download |
| --- | --- | --- | --- |
| macOS Apple Silicon (`arm64`) | `parakeet-mlx` (Apple Silicon GPU) | [`mlx-community/parakeet-tdt-0.6b-v3`](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3) | ~2.5 GB |
| Windows & Linux with NVIDIA GPU (RTX / DGX Spark) | `onnx-asr` (ONNX Runtime CUDA, CPU fallback) | [`istupakov/parakeet-tdt-0.6b-v3-onnx`](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) (`int8`) | ~640 MB |
| Windows, Linux & Intel Mac (CPU) | `onnx-asr` (ONNX Runtime CPU) | [`istupakov/parakeet-tdt-0.6b-v3-onnx`](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) (`int8`) | ~640 MB |

## What this plugin does

1. **Zero-prerequisite 1-click setup.** No Homebrew, system Python, `uv`, or `ffmpeg` required. On first run, the plugin verifies hardware, RAM, and free disk space, discloses the exact footprint upfront, downloads Astral's standalone `uv` binary for your OS and architecture into its isolated folder, creates a private Python 3.12 environment, installs the matching backend and bundled `ffmpeg` (`imageio-ffmpeg`), downloads the model, and activates dictation.
2. **Shared across OpenClaw gateways.** Multiple gateways on the same machine share one model download on disk and automatically attach to the single resident local worker in RAM via `~/.openclaw-local-dictation/worker.json`.
3. **Power-user local model paths.** Pick **Custom local path…** under Dictation Settings to point directly at a local Parakeet model directory on disk without re-downloading.
4. **100% local privacy.** All speech stays on your device and never falls back silently to cloud STT. Switch between Parakeet and any other configured transcription provider directly from the plugin page.

## Requirements

- **macOS** (Apple Silicon or Intel), **Windows** (`x64` or `arm64`), or **Linux** (`x64` or `arm64`, including NVIDIA DGX Spark)
- 8 GB+ RAM / 5 GB+ free disk on Apple Silicon MLX, or 4 GB+ RAM / 2 GB+ free disk on ONNX (CUDA or CPU)
- OpenClaw `>= 2026.11.0`

## Install

```bash
openclaw plugins install git:https://github.com/hannesrudolph/openclaw-parakeet
```

Then open **NVIDIA Parakeet** in OpenClaw Control UI and click **Download & Activate**.

## Explore more from NVIDIA

For documentation, deployment guides, enterprise-ready APIs, and the latest open models — including Nemotron and other speech, translation, and generative AI models — visit the [NVIDIA Developer Portal](https://developer.nvidia.com).

- [What is NVIDIA Nemotron?](https://www.nvidia.com/en-us/ai-data-science/foundation-models/nemotron/)
- [NVIDIA Developer · Nemotron](https://developer.nvidia.com/nemotron)
- [NVIDIA Riva Speech](https://developer.nvidia.com/riva)
- [NVIDIA NeMo ASR Documentation](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html)

## License

- Plugin code: MIT
- NVIDIA Parakeet TDT 0.6B v2 & v3 model weights: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en)
