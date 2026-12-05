"""Download ASR (and forced aligner, when applicable) models before first request."""
import argparse

import model as _model
from backends.config import ALIGNER_ID
from utils.backend import DEFAULT_BACKEND
from utils.env import env_str

# Backends with nothing on disk to fetch: they take the model per request.
_REMOTE_BACKENDS = ("openrouter",)
# Backends whose timestamps come from the ASR model itself, not an aligner.
_NO_ALIGNER_BACKENDS = ("faster-whisper", *_REMOTE_BACKENDS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SubsVibe transcription models")
    parser.add_argument("--timestamps", action="store_true", help="Also download the forced aligner model (backends that use one)")
    args = parser.parse_args()

    backend = _model.resolve(env_str("TRANSCRIPT_BACKEND", DEFAULT_BACKEND))
    print(f"Backend: {backend}")

    if backend in _REMOTE_BACKENDS:
        print(f"{backend} is a remote backend; no model to download.")
        return

    print(f"Downloading ASR model: {_model.resolved_model_id(backend)}")
    try:
        _model.load_model(backend)
    finally:
        # Local models load in a worker child; stop it so the script exits.
        _model.unload_model(backend)
    print("ASR model ready.")

    if not args.timestamps:
        return
    if backend in _NO_ALIGNER_BACKENDS:
        print(f"{backend} backend has built-in word/segment timestamps; no separate aligner to download.")
        return
    print(f"Downloading forced aligner: {ALIGNER_ID}")
    try:
        _model.load_aligner(backend)
    finally:
        _model.unload_secondary(backend)
    print("Forced aligner ready.")


if __name__ == "__main__":
    main()
