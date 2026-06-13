# app/cli.py
"""Offline synthesis CLI: turn a text file into an audio file (no HTTP server).

    uv run python -m app.cli sample.txt sample.wav     # PCM16 WAV
    uv run python -m app.cli sample.txt sample.opus    # Ogg Opus (~10x smaller)

Output format is inferred from the extension (.opus/.ogg -> opus, else wav). Reuses the
same VieNeuEngine the API uses, so output and model_version match the service exactly.
Reads runtime config from TTS_-prefixed env / .env (see app.config).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import Settings
from app.engine import VieNeuEngine


def synth_file(
    input_path: Path,
    output_path: Path,
    voice_id: str | None,
    speed: float,
    settings: Settings | None = None,
) -> Path:
    """Read text from ``input_path``, synthesize, write audio to ``output_path``.

    Format is inferred from ``output_path``'s suffix: .opus/.ogg -> Ogg Opus, else WAV.
    """
    text = input_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{input_path} is empty")
    fmt = "opus" if output_path.suffix.lower() in (".opus", ".ogg") else "wav"
    engine = VieNeuEngine(settings or Settings())
    audio = engine.synth(text, voice_id, speed, fmt)
    output_path.write_bytes(audio)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="app.cli", description="Synthesize a text file to a WAV or Ogg Opus file."
    )
    parser.add_argument("input", type=Path, help="input .txt file")
    parser.add_argument("output", type=Path, help="output file (.wav, or .opus/.ogg for Opus)")
    parser.add_argument("--voice", default=None, help="preset voice id (default: model default)")
    parser.add_argument("--speed", type=float, default=1.0, help="speed multiplier (>0, default 1.0)")
    args = parser.parse_args(argv)

    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")
    if args.speed <= 0:
        parser.error(f"speed must be > 0, got {args.speed}")

    out = synth_file(args.input, args.output, args.voice, args.speed)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
