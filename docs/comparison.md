# Landscape Comparison: Open-Source Live Captioning & Transcription

How SubsVibe compares to existing open-source projects and OS built-in solutions.

*Last updated: 2026-12. Star counts, maintenance status and feature claims for other projects were re-checked on 2026-12-05 and are approximate.*

---

## Quick Comparison Matrix

| Project | System Audio | Real-Time | VAD | LLM Refinement | Cross-Platform | Stars |
|---|---|---|---|---|---|---|
| **SubsVibe** | Yes (SoundCard loopback) | Yes (commit-on-silence, provisional previews) | Silero VAD (+ webrtcvad recovery and early split) | Yes (batched correction + translation over committed history) | Win/Linux/macOS* | -- |
| [Buzz](https://github.com/chidiwilliams/buzz) | No (virtual-cable workaround only) | Mic only | No dedicated (volume threshold) | No | Win/Linux/macOS (Apple Silicon) | ~23.3k |
| [WhisperLive](https://github.com/collabora/WhisperLive) | Browser tabs only (+ RTSP/HLS streams) | Yes (WebSocket) | Silero VAD | No (NMT translation via SMaLL-100) | Linux/macOS (server); iOS client | ~4.4k |
| [LiveCaptions](https://github.com/abb128/LiveCaptions) | Yes (PulseAudio monitor) | Yes | Amplitude-based | No | Linux only | ~1.8k |
| [Vibe](https://github.com/thewh1teagle/vibe) | Yes (macOS/Windows/Linux loopback) | Realtime preview while recording | Not documented | Post-transcription summaries only | Win/Linux/macOS | ~8.3k |
| [SubsAI](https://github.com/absadiki/subsai) | No | No (file-based) | Optional (via faster-whisper) | No | Win/Linux/macOS | ~1.7k |
| [RealtimeSTT](https://github.com/KoljaB/RealtimeSTT) | No (custom feed possible) | Yes (library; fast preview + final model) | Dual: WebRTCVAD + Silero | No | Win/Linux/macOS | ~10.3k |
| [whisper_streaming](https://github.com/ufal/whisper_streaming) | No | Yes (~3.3s latency) | Silero VAD (optional) | No | Linux/macOS | ~3.7k |
| [SimulStreaming](https://github.com/ufal/SimulStreaming) | No (audio over TCP) | Yes (AlignAtt) | Silero VAC (optional) | Yes (EuroLLM cascade translation, prompt context) | Linux/macOS | ~0.7k |
| [whisper.cpp stream](https://github.com/ggml-org/whisper.cpp) | No | Yes (mic only) | Basic energy (stream); Silero in `whisper-cli` | No | All major | ~55.9k |
| [speech-to-text](https://github.com/reriiasu/speech-to-text) | No | Yes (mic via WebSocket) | Silero VAD | Yes (OpenAI API proofreading) | Win/Linux/macOS | ~611 |
| [LocalVocal](https://github.com/royshil/obs-localvocal) | Yes (via OBS desktop audio) | Yes | Silero VAD (ONNX) | No (LLM for translation only, not correction) | Win/Linux/macOS | ~1.7k |
| [FunASR](https://github.com/modelscope/FunASR) | No (server/toolkit) | Yes (streaming + 2pass) | FSMN-VAD (neural) | No (2pass self-correction) | Linux primarily | ~21.2k |
| [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) | No (mic via browser; Chrome extension for tab audio) | Yes (SimulStreaming / LocalAgreement) | Silero VAD | No (NLLB translation; experimental LLM translation sidecar) | Win/Linux/macOS | ~11.3k |
| [Kyutai STT](https://github.com/kyutai-labs/delayed-streams-modeling) | No (model + server) | Yes (native streaming, 0.5s / 2.5s delay) | Semantic VAD (1B model) | No | Linux (Rust server); macOS/iOS (MLX) | ~3.1k |
| [LiveCaptions-Translator](https://github.com/SakiRinn/LiveCaptions-Translator) | Yes (via Windows Live Captions) | Yes | Proprietary (Windows Live Captions) | Yes (translation; optional context-aware mode) | Windows 11 only | ~4.2k |
| [LiveTranslate](https://github.com/TheDeathDragon/LiveTranslate) | Yes (WASAPI loopback + optional mic) | Yes (streamed translation) | Silero VAD (or energy) | Yes (translation + ASR-error correction prompt, optional N-turn history) | Windows only | ~0.9k |
| [TMSpeech](https://github.com/jxlpzqc/TMSpeech) | Yes (WASAPI loopback) | Yes (streaming transducer) | Streaming model (Silero in Fun-ASR-Nano mode) | No | Windows only | ~1.5k |
| [My Translator](https://github.com/phuc-nt/my-translator) | Yes (ScreenCaptureKit / WASAPI) | Yes | Cloud-side | Cloud speech-translation APIs; experimental local Whisper + Gemma | macOS/Windows | ~1.3k |
| [Meetily](https://github.com/Zackriya-Solutions/meetily) | Yes (system audio + mic) | Yes (live meeting transcript) | Not documented | Post-meeting summaries only | Win/Linux/macOS | ~33.3k |
| Windows Live Captions | Yes (OS-level) | Yes | Proprietary | No (on-device translation to English / Simplified Chinese on Copilot+ PCs) | Windows 11 only | Closed |
| Google Live Caption | Yes (OS-level on Android; in-browser on Chrome) | Yes | Proprietary | No (Chrome Live Translate sends captions to Google) | Android / Chrome (Win/Mac/Linux/ChromeOS) | Closed |
| macOS Live Captions | Yes (OS-level) | Yes | Neural (on-device) | No | macOS only (Apple Silicon) | Closed |

\* macOS requires BlackHole virtual audio device for loopback.

The matrix above describes SubsVibe's **live** path (its main differentiator). SubsVibe also has a **file mode** (`--input <file>`) that transcribes an existing audio or video file to an `.srt` — onset-aware chunking (including hour-long requests for long-form remote models), transcription and SRT timing, but no LLM refinement or translation (those are live-only). See `specifications.md` for the full behaviour.

---

## Detailed Project Profiles

### Buzz

**GitHub**: [chidiwilliams/buzz](https://github.com/chidiwilliams/buzz) | **License**: MIT | **Language**: Python (PyQt GUI) | **Stars**: ~23.3k

The most popular open-source Whisper desktop app, still actively released (1.4.x line through 2026). Supports multiple STT backends (Whisper, whisper.cpp with CUDA/Apple Silicon/Vulkan acceleration, Hugging Face Transformers Whisper models), file transcription, YouTube URL import, and live mic transcription with a presentation window. Offers speaker identification, speech separation for noisy audio, a watch folder, CLI, a plugin system, and export to SRT/VTT/TXT. Live mode skips quiet sentences using an average-volume threshold (since 1.4.4). New macOS builds require Apple Silicon (1.4.5 is the last Intel release).

**Key difference from SubsVibe**: No built-in system audio loopback -- the docs describe routing system audio through BlackHole (macOS), VB-CABLE (Windows) or PulseAudio (Linux) and selecting it as the microphone. No LLM post-processing; translation is Whisper's built-in translate-to-English. Targets a different use case: transcribing your own voice or pre-recorded files, not captioning audio already playing on your system.

---

### WhisperLive

**GitHub**: [collabora/WhisperLive](https://github.com/collabora/WhisperLive) | **License**: MIT | **Language**: Python + JS + Swift | **Stars**: ~4.4k

Client-server architecture with Silero VAD and a choice of backends: faster-whisper (default, also on AMD ROCm), TensorRT-LLM, and OpenVINO. Chrome/Firefox extensions route browser tab audio to the server via WebSocket; also accepts mic, files, RTSP/HLS streams and raw PCM, and ships a native iOS client and an OpenAI-compatible REST interface. Newer additions include a server-side translation thread (SMaLL-100 / M2M100 NMT), hotwords, word-level timestamps with confidence, optional pyannote diarization, and batch inference. Docker-first deployment; actively maintained.

**Key difference from SubsVibe**: System audio capture is limited to browser tabs via extensions -- desktop apps, games, and video players are not captured. Client-server model adds deployment complexity and network latency. Translation is a small NMT model, not an LLM, and there is no LLM refinement.

---

### LiveCaptions

**GitHub**: [abb128/LiveCaptions](https://github.com/abb128/LiveCaptions) | **License**: GPL-3.0 | **Language**: C + GTK | **Stars**: ~1.8k

Linux desktop app (distributed on Flathub) that captions system audio via PulseAudio monitor sources. Uses AprilASR (LSTM transducer, ONNX) instead of Whisper. Includes token-level confidence fading, profanity filter, and D-Bus text stream for external apps. Development appears dormant: the last commit is from February 2025 (not archived).

**Key difference from SubsVibe**: Linux-only (PulseAudio). Uses AprilASR not Whisper -- the README states only English is supported. Amplitude-based silence detection instead of neural VAD. No LLM refinement. Tightly coupled C architecture.

---

### Vibe

**GitHub**: [thewh1teagle/vibe](https://github.com/thewh1teagle/vibe) | **License**: MIT | **Language**: TypeScript + Rust (Tauri v2) | **Stars**: ~8.3k

Cross-platform desktop app for private, offline transcription, now supporting Whisper, NVIDIA Nemotron and Parakeet TDT v3 models. Records the microphone and **system audio on all three desktop OSes** (CoreAudio loopback with the System Audio Recording permission on macOS, sink monitors via PulseAudio/PipeWire on Linux, loopback on Windows) and shows a **realtime preview** while recording. Polished GUI with batch file processing, many export formats (SRT, VTT, TXT, HTML, PDF, JSON, DOCX), Vulkan/CoreML GPU acceleration, speaker diarization, translate-to-English, a CLI and an HTTP API. Optional Claude API or Ollama integration for post-transcription summaries.

**Key difference from SubsVibe**: Still recording-centric -- the realtime preview accompanies a recording that is then transcribed, rather than a commit-on-silence subtitle stream. VAD is not documented. LLM is used only for post-transcription summaries, not real-time correction or translation into arbitrary target languages.

---

### SubsAI

**GitHub**: [absadiki/subsai](https://github.com/absadiki/subsai) | **License**: GPL-3.0 | **Language**: Python (Streamlit UI) | **Stars**: ~1.7k

Multi-engine subtitle generator supporting 8 Whisper backends through a unified interface. Offers Web UI, CLI, and Python API. Includes subtitle translation (NLLB-200, M2M100, mBART), auto-sync via ffsubsync, interactive subtitle editor, and video embedding. Activity has slowed (last commit April 2026).

**Key difference from SubsVibe**: Entirely file-based -- no real-time capability, no audio capture. VAD is optional and delegated to faster-whisper. No LLM refinement. Synchronous single-pass architecture.

---

### RealtimeSTT

**GitHub**: [KoljaB/RealtimeSTT](https://github.com/KoljaB/RealtimeSTT) | **License**: Apache-2.0 (MIT up to 1.1.2) | **Language**: Python | **Stars**: ~10.3k

A library (not application) for real-time speech-to-text. Notable for its **dual VAD system**: WebRTCVAD for fast initial speech detection, then SileroVAD for verification -- reduces false positives. Supports wake word activation (Porcupine, OpenWakeWord) and callback-based recording events. Accepts custom audio chunk feeding. Development has resumed: the 1.x line (1.2.0, November 2026) moved beyond faster-whisper to many engines (whisper.cpp, Moonshine, sherpa-onnx Parakeet/Nemotron, Parakeet NeMo, Qwen/Granite Transformers, FunASR and others), with a fast streaming "preview" model plus a separate final model -- e.g. Nemotron for live text and Parakeet TDT for the committed transcript on CPU.

**Key difference from SubsVibe**: A library, not a complete pipeline. No system audio capture (though custom chunk feeding makes integration possible). No LLM refinement. No subtitle output or display.

---

### whisper_streaming

**GitHub**: [ufal/whisper_streaming](https://github.com/ufal/whisper_streaming) | **License**: MIT | **Language**: Python | **Stars**: ~3.7k

Research-grade streaming transcription with a "**local agreement**" policy: output is only emitted when consecutive Whisper runs agree on the same text, providing stability without an LLM. Supports faster-whisper, whisper-timestamped, OpenAI API, and Whisper MLX backends. Optional Silero VAD. ~3.3 second latency.

**Key difference from SubsVibe**: No system audio capture (mic via ALSA only). The local agreement approach solves output instability differently from SubsVibe's LLM context window -- no additional model required, but limited to acoustic-level corrections. The README now marks it as outdated and replaced by the authors' SimulStreaming (below).

---

### SimulStreaming

**GitHub**: [ufal/SimulStreaming](https://github.com/ufal/SimulStreaming) | **License**: MIT | **Language**: Python | **Stars**: ~0.7k

Successor to whisper_streaming from the same group, merging Simul-Whisper and Whisper-Streaming. Whisper large-v3 runs under the **AlignAtt** policy (stop decoding where encoder-decoder attention nears the end of the buffer), and an optional **EuroLLM** cascade translates into 35 languages under LocalAgreement, with system/init prompts, a static terminology prompt that never scrolls out, and a max-context-token budget. Optional Silero voice activity controller. Claims ~5x speedup over whisper_streaming and was the top system in the IWSLT 2025 simultaneous speech translation task. Also the default streaming policy inside WhisperLiveKit.

**Key difference from SubsVibe**: A research server fed audio over TCP -- no system audio capture, no overlay. Its LLM stage is a simultaneous translation policy over a rolling context rather than correction over committed subtitle history.

---

### whisper.cpp (stream example)

**GitHub**: [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) (moved from `ggerganov/whisper.cpp`) | **License**: MIT | **Language**: C/C++ | **Stars**: ~55.9k

The gold standard for raw Whisper inference performance. Zero-dependency C/C++ implementation with massive hardware acceleration support (NEON, AVX, Metal, CoreML, CUDA, Vulkan, OpenVINO). The `whisper-stream` example provides basic continuous mic transcription at ~500ms intervals. Silero VAD (GGML-converted) is now built in for `whisper-cli --vad` and the Node addon, but not used by the stream example.

**Key difference from SubsVibe**: The stream example is a demo, not a production solution. No system audio. Basic energy-based VAD in the stream example. No LLM, no subtitle formatting. Python bindings available but the stream example itself is C++ only.

---

### speech-to-text (reriiasu)

**GitHub**: [reriiasu/speech-to-text](https://github.com/reriiasu/speech-to-text) | **License**: MIT | **Language**: Python + HTML/JS | **Stars**: ~611

Web-based GUI with real-time mic transcription via WebSocket. Uses Silero VAD + faster-whisper -- the same core stack as SubsVibe. **Includes OpenAI API integration for text proofreading** -- one of the earliest open-source projects with LLM-based correction (LiveTranslate and LiveCaptions-Translator, below, now also feed LLMs live). Inactive since July 2024.

**Key difference from SubsVibe**: No system audio capture (mic only). LLM proofreading is simple per-segment correction via cloud OpenAI API, not SubsVibe's committed-history context with provisional previews. No local LLM support (Ollama, vLLM, etc.). Web UI only, no subtitle overlay.

---

### LocalVocal

**GitHub**: [royshil/obs-localvocal](https://github.com/royshil/obs-localvocal) (formerly `occ-ai` / `locaal-ai`) | **License**: GPL-2.0 | **Language**: C++ | **Stars**: ~1.7k

OBS Studio plug-in that adds real-time transcription, translation, and captioning as an audio filter. Uses whisper.cpp for inference with GGML-format models (any fine-tuned GGML Whisper model can be loaded), with partial transcriptions for a streaming-caption feel. Supports 100+ languages, captions displayed via OBS text sources, file output (.txt/.srt), RTMP stream caption embedding, caption filtering/replacement, and synchronized recording timestamps. The most feature-rich translation stack of any open-source captioning tool: Whisper's built-in translator, local NMT via CTranslate2 (M2M100, NLLB, T5), 7 cloud providers (AWS, Azure, Claude, DeepL, Google Cloud, OpenAI, Papago), and a custom API option with configurable endpoint URL (can point to Ollama or other local servers with manual setup). Extensive hardware acceleration: CUDA, Vulkan, hipBLAS/ROCm, Metal, CoreML, OpenCL, OpenBLAS, AVX/SSE/AVX2/AVX512, with backends loaded dynamically at startup. Extremely practical for the large OBS user base -- streamers get production-ready captioning with zero additional tooling.

**Key difference from SubsVibe**: Integrated with OBS as an audio filter applicable to any source -- desktop audio, application audio, WASAPI -- leveraging OBS's mature audio routing for robust system audio access. Has Silero VAD via ONNX Runtime (active/hybrid/disabled modes). LLM APIs (OpenAI, Claude, custom endpoints) are used as translation backends; each segment is translated independently without cross-segment context. SubsVibe adds LLM refinement with committed-history context across segments and could serve as a foundation for an OBS plugin in the future, bringing context-aware correction into the OBS ecosystem.

---

### FunASR

**GitHub**: [modelscope/FunASR](https://github.com/modelscope/FunASR) | **License**: MIT | **Language**: Python/C++ | **Stars**: ~21.2k

Comprehensive end-to-end speech recognition toolkit from Alibaba (Tongyi / DAMO Academy), still actively released. Flagship streaming model is **Paraformer** (non-autoregressive ASR); since December 2025 it also ships the LLM-based **Fun-ASR-Nano** (offline, Chinese/English/Japanese plus dialects; an MLT variant covers 31 languages) and hosts SenseVoice. Provides ASR, VAD (FSMN-VAD), punctuation restoration (CT-Transformer), speaker diarization, and multi-talker ASR. Notable **2pass mode**: real-time streaming via Paraformer-streaming for immediate results, then offline Paraformer-large corrects errors at sentence boundaries. Docker-deployable server with WebSocket support.

**Key difference from SubsVibe**: A server/toolkit, not a desktop application -- no system audio capture. The 2pass architecture achieves a similar goal to SubsVibe's LLM refinement (correcting first-pass errors with broader context) but uses a dedicated ASR model rather than a general-purpose LLM, so it cannot correct domain-specific proper nouns, acronyms, or technical terminology. Strongest for Chinese/Mandarin; SubsVibe with Whisper may be better for English and European languages.

---

### WhisperLiveKit

**GitHub**: [QuentinFuxa/WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) | **License**: Apache-2.0 | **Language**: Python + JS + Swift | **Stars**: ~11.3k

Local, low-latency real-time speech transcription with speaker diarization and web UI. Streaming policies: SimulStreaming (**AlignAtt**, default) or LocalAgreement, plus Voxtral's native streaming. Backends have grown well beyond Whisper (faster-whisper, MLX, OpenAI API): Voxtral (MLX/HF), SenseVoiceSmall, NVIDIA Canary-1b-v2, and Qwen3-ASR (vLLM/HF streaming). Translation via NLLB (~200 languages) with an experimental decoder-only LLM translation sidecar (AlignAtt4LLM). Sortformer diarization. Multi-user server exposing a native WebSocket, an OpenAI-compatible `/v1/audio/transcriptions` and a Deepgram-compatible WebSocket; ships a browser UI, a Chrome extension for web-page audio, a native SwiftUI macOS client, SRT generation via CLI, and Docker images.

**Key difference from SubsVibe**: No system-wide audio capture -- microphone via browser, web-page audio via the Chrome extension, or raw PCM. No LLM refinement of committed lines; translation is NLLB per segment (the LLM sidecar is experimental). Client-server architecture (WebSocket) with multi-user support.

---

### Kyutai STT (delayed-streams-modeling)

**GitHub**: [kyutai-labs/delayed-streams-modeling](https://github.com/kyutai-labs/delayed-streams-modeling) | **License**: MIT (Python) / Apache-2.0 (Rust); weights CC-BY 4.0 | **Language**: Python + Rust | **Stars**: ~3.1k

Natively streaming speech-to-text models (2025) built on Kyutai's Delayed Streams Modeling: `stt-1b-en_fr` (English/French, 0.5 s delay, with a **semantic VAD** head that predicts end of turn) and `stt-2.6b-en` (English, 2.5 s delay), both with word-level timestamps. Ships a production Rust WebSocket server (64 concurrent streams on an L40S; ~400 real-time streams claimed on an H100), PyTorch and MLX (Mac/iPhone) implementations. Powers Kyutai's Unmute voice stack. Representative of the 2025–2026 shift to natively streaming ASR models (see also Mistral's Voxtral Realtime and NVIDIA's Nemotron streaming models) rather than chunked Whisper.

**Key difference from SubsVibe**: A model plus serving stack, not a captioning app -- no audio capture, no subtitle rendering, no LLM stage. Narrow language coverage (English/French).

---

### LiveCaptions-Translator

**GitHub**: [SakiRinn/LiveCaptions-Translator](https://github.com/SakiRinn/LiveCaptions-Translator) | **License**: Apache-2.0 | **Language**: C# (WPF, .NET 8) | **Stars**: ~4.2k

Windows 11 app that launches and hides the built-in **Windows Live Captions** window, reads its text through UI Automation, and translates it in real time. Translation engines: Ollama, any OpenAI-compatible API, OpenRouter, Google Translate, DeepL, Youdao, Baidu, and self-hosted MTranServer / LibreTranslate. A **context-aware** option prepends recent source/translation pairs to the LLM request; prompts are user-editable. Borderless, transparent overlay window with configurable sentence count, log cards of recent lines, and CSV export of history.

**Key difference from SubsVibe**: ASR is outsourced to Windows Live Captions -- it inherits that engine's on-device quality and language list, with no choice of ASR model, and it is Windows 11 only. LLM context is a short window of recent pairs driven by the Live Captions text stream (which itself revises in place), rather than strictly committed lines.

---

### LiveTranslate

**GitHub**: [TheDeathDragon/LiveTranslate](https://github.com/TheDeathDragon/LiveTranslate) | **License**: MIT | **Language**: Python | **Stars**: ~0.9k

Windows tool (created March 2026) whose pipeline closely mirrors a live system-audio subtitle design: **WASAPI loopback** (plus optional mic mix-in) -> **Silero VAD** on 32 ms chunks with adaptive silence detection (energy mode as fallback) -> pluggable ASR (faster-whisper, SenseVoice, FunASR Nano, Anime-Whisper, or a remote ASR server over HTTP) -> translation through any OpenAI-compatible API (DeepSeek, Qwen, GPT, Ollama, vLLM, ...). Built-in scenario prompts ask the LLM to auto-correct likely ASR errors, a per-model setting feeds the last N source/translation turns as context, and translations stream character-by-character into a transparent, click-through, always-on-top overlay. Optional transcript logging.

**Key difference from SubsVibe**: Windows only, no file mode. Context history is an optional fixed number of recent turns; no provisional/committed split is documented.

---

### TMSpeech

**GitHub**: [jxlpzqc/TMSpeech](https://github.com/jxlpzqc/TMSpeech) | **License**: MIT | **Language**: C# | **Stars**: ~1.5k

Windows live-caption tool aimed at Chinese meetings: captures system audio via WASAPI loopback (works even when the PC is muted) and shows lyric-style subtitles in a borderless window, with copyable history and dated transcript logs. Built-in recognizer uses sherpa-onnx streaming transducer models (e.g. Zipformer); a "command-line recognizer" can plug in any external program, documented for Fun-ASR-Nano + Silero VAD (segment-level output).

**Key difference from SubsVibe**: Windows only, Chinese-focused, no translation or LLM stage.

---

### My Translator

**GitHub**: [phuc-nt/my-translator](https://github.com/phuc-nt/my-translator) | **License**: MIT | **Language**: Tauri app (Rust + JavaScript, Python helpers) | **Stars**: ~1.3k

Desktop live-translation overlay (2026) for macOS and Windows that captures system audio (ScreenCaptureKit / WASAPI), mic, or both, and sends it straight to user-keyed cloud speech-translation services: Soniox, OpenAI Realtime (`gpt-realtime-translate`), or Qwen LiveTranslate Flash. An experimental local mode on Apple Silicon runs Whisper + Gemma via MLX. Single or side-by-side source/translation overlay, optional TTS read-out.

**Key difference from SubsVibe**: Cloud-first -- ASR and translation are typically a single end-to-end paid API, so there is no local ASR choice or local LLM refinement outside the experimental MLX mode.

---

### Meetily

**GitHub**: [Zackriya-Solutions/meetily](https://github.com/Zackriya-Solutions/meetily) | **License**: MIT (Community Edition) | **Stars**: ~33.3k

The largest of the 2025–2026 wave of privacy-first, bot-free meeting note takers. Captures microphone and system audio simultaneously (with ducking and clipping prevention) and produces a live transcript locally with Whisper or Parakeet (ONNX), on Windows, macOS and Linux. LLM summaries via Ollama (recommended), Claude, Groq, OpenRouter, OpenAI or a custom OpenAI-compatible endpoint. A paid PRO tier adds speaker identification, templates and exports. Similar projects include [fastrepl/anarlog](https://github.com/fastrepl/anarlog) (formerly Hyprnote, ~10.1k).

**Key difference from SubsVibe**: A notes product, not a subtitle tool -- the LLM summarises after the meeting rather than correcting or translating each line live, and there is no subtitle overlay or translation.

---

### OS Built-in Solutions (Closed Source)

**Windows Live Captions** (Windows 11 22H2+), **Google Live Caption** (Android 10+ / Chrome), and **macOS Live Captions** (Apple Silicon; introduced in macOS Ventura 13) provide the "north star" user experience: seamless OS-level system audio capture, highly optimized on-device models, polished caption overlay, and zero configuration. Apple's implementation runs on the Neural Engine and exposes a `SpeechAnalyzer` API (WWDC 2025) with `SpeechTranscriber` (STT) and `SpeechDetector` (VAD) modules, supporting provisional "volatile results" that refine over time -- conceptually similar to SubsVibe's provisional subtitles.

Current status (2026-12):

- **Windows Live Captions** recognises 21 language variants on any Windows 11 22H2+ PC, fully offline, with an optional "include microphone audio" toggle. **Real-time translation** is limited to Copilot+ PCs on 24H2 or later: from 40+ languages into English (US) and from 27 languages into Simplified Chinese. Third-party tools such as LiveCaptions-Translator build on top of it.
- **Google Live Caption** on Android captions any media and calls on-device, with Expressive Captions (tone/emphasis, English) on Android 14/15+ and caption translation via Live Translate on Pixel 6+. **Chrome Live Caption** runs on Windows, macOS, Linux and ChromeOS for audio played in the browser, processed locally; Chrome's Live Translate translates captions from ~19 source languages into 100+ targets but sends caption text to Google.
- **macOS Live Captions** (macOS 26 guide) captions audio from all apps or the microphone, on-device, on Apple Silicon only; language/region availability is restricted and listed on Apple's feature-availability page. It has no translation option of its own -- Apple Intelligence's separate **Live Translation** covers Messages, FaceTime and Phone in a limited set of languages.

**SubsVibe's advantages over OS built-ins**:
- Open-source and auditable
- Cross-platform (not locked to one OS)
- User choice of STT backend, per request: Faster Whisper (CPU-friendly), Qwen3-ASR (GPU, auto detection across 30 languages + 22 Chinese dialects), Anime Whisper (Japanese anime/game speech), or remote long-form models through OpenRouter (e.g. MAI-Transcribe) — and optionally a different backend for committed lines than for previews
- LLM-based contextual refinement for proper nouns, technical terms, acronyms
- Configurable target language and translation via any OpenAI-compatible LLM endpoint
- Works with local LLMs (Ollama, vLLM, LM Studio) for full privacy

---

## What Makes SubsVibe Unique

The landscape has caught up on individual pieces: several Windows tools now pair loopback capture with LLM translation (LiveTranslate, LiveCaptions-Translator), and Vibe, TMSpeech, My Translator and Meetily all capture system audio. LiveTranslate is the closest match — WASAPI loopback, Silero VAD, pluggable ASR and OpenAI-compatible LLM translation with optional recent-turn history. SubsVibe's distinguishing combination is:

1. **Cross-platform standalone system audio capture** -- SoundCard provides WASAPI (Windows) and PulseAudio (Linux) loopback capture, with BlackHole on macOS, as a small dependency rather than a platform-specific capture stack. Most of the newer loopback-capable tools are Windows-only (LiveTranslate, TMSpeech, LiveCaptions-Translator) or macOS/Windows (My Translator).

2. **Strict provisional/committed split all the way through** -- In-progress speech renders as provisional previews but never enters any model context; only committed lines feed the ASR prompt history and the translator's history. Committed lines go to the LLM in batches as timed entries, and the LLM returns corrected source text plus translation per entry (it may merge or split lines). Other LLM-backed tools (LiveTranslate, LiveCaptions-Translator, reriiasu/speech-to-text) translate or proofread per segment with an optional window of recent turns, without this split.

3. **Decoupled client-server pipeline with per-request backends** -- Capture -> VAD -> Transcribe -> LLM -> render, each stage on its own thread with queue-based hand-off and stale-preview dropping that never drops a committed line. The transcription server serves every backend at once and each request names the one it wants, so a session can preview on a fast local model and commit on a stronger or remote one ("hybrid live"). The same server and segmentation logic drive a file mode that writes `.srt`.

4. **Local-first LLM flexibility** -- OpenAI SDK with configurable `base_url` works with Ollama, vLLM, LM Studio, OpenRouter or any OpenAI-compatible endpoint, with separate routes for previews, committed lines and the Japanese romaji correction. Full privacy is possible without any cloud dependency.

---

## Ideas from the Landscape

Patterns from other projects worth considering:

| Idea | Source | Description |
|---|---|---|
| Dual VAD | RealtimeSTT | WebRTCVAD for fast initial detection + SileroVAD for confirmation reduces false positives (SubsVibe uses webrtcvad the other way round, as a recovery pass for quiet speech Silero misses) |
| Fast preview + accurate final model | RealtimeSTT | Cheap streaming model (e.g. Nemotron) for live text, a stronger model (e.g. Parakeet TDT) for the committed transcript (SubsVibe's hybrid live already does this per backend) |
| Local agreement | whisper_streaming | Emit output only when consecutive Whisper runs agree -- complementary to LLM refinement |
| Simultaneous LLM translation | SimulStreaming | LocalAgreement over LLM translation outputs, with a static terminology prompt that never scrolls out of context |
| Multiple STT backends | Buzz, SubsAI | Supporting whisper.cpp alongside faster-whisper gives users more performance options |
| SRT/VTT export | Buzz, Vibe | Save caption history to subtitle file formats |
| Browser extension | WhisperLive, WhisperLiveKit | Alternative audio source for browser-only use cases |
| Speaker diarization | Vibe, Buzz, WhisperX, WhisperLiveKit (Sortformer) | Identify different speakers in the audio |
| 2pass correction | FunASR | Streaming model for instant results + offline model for sentence-boundary error correction |
| FSMN-VAD | FunASR | Industrial-scale neural VAD; potentially superior to Silero for Chinese/Asian languages |
| AlignAtt streaming | WhisperLiveKit, SimulStreaming | State-of-the-art streaming policy for lower-latency simultaneous transcription |
| Natively streaming ASR | Kyutai STT, Voxtral Realtime, Qwen3-ASR (vLLM streaming) | Models that transcribe audio as it arrives instead of re-decoding chunks; Kyutai's semantic VAD predicts end of turn |
| OpenAI/Deepgram-compatible APIs | WhisperLiveKit | Expose the live stream through widely supported client protocols |
| Ride on the OS captioner | LiveCaptions-Translator | Use Windows Live Captions as a zero-setup ASR source and add LLM translation on top |
| Variable-length ASR | Moonshine | Compute scales with input length (unlike Whisper's fixed 30s chunks) -- ideal for VAD-segmented pipelines |
| Audio event detection | SenseVoice | Detect [laughter], [applause], speaker emotion alongside transcription |
| Cloud translation providers | LocalVocal, LiveCaptions-Translator | DeepL, Google Cloud, Azure, AWS, Papago as translation backends beyond LLM |
| ONNX inference runtime | Sherpa-ONNX | Unified runtime supporting Whisper, Paraformer, SenseVoice, transducer models via ONNX |
