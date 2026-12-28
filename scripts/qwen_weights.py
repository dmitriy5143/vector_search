"""Verify or recover one specific model file. Does not remove or overwrite files."""

import hashlib
import shutil
from argparse import ArgumentParser
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

MODELS = {
    "qwen3-8b": (
        "Qwen/Qwen3-8B-GGUF",
        "7c41481f57cb95916b40956ab2f0b139b296d974",
        "Qwen3-8B-Q8_0.gguf",
        8709518112,
        "408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6",
    ),
    "qwen3.6-27b": (
        "ggml-org/Qwen3.6-27B-GGUF",
        "8a7ee08e8b9bfb857107ecc25a5599d2f38b76f8",
        "Qwen3.6-27B-Q4_K_M.gguf",
        19095766304,
        "65b753ea835627f7b511143c6ceb976525c7f21f5df8c664bc0a9c23d1c49921",
    ),
    "qwen3.8-27b": (
        "unsloth/Qwen3.8-27B-GGUF",
        "4af51b3542f775b0a8e4b310bfb3f17e01c306c9",
        "Qwen3.8-27B-UD-IQ3_S.gguf",
        12040883104,
        "d847e2c1e4aa276e4b7b8e9ad7628050e61e165d49ab995407bc36677a6f3864",
    ),
}


def verify(file, size, expected):
    if file.stat().st_size != size:
        raise ValueError(f"Incorrect size for {file}")
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Incorrect SHA-256 for {file}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--directory", type=Path, default=Path(".cache/llm"))
    parser.add_argument("--download", action="store_true", help="Download only if missing")
    args = parser.parse_args()
    source, rev, filename, size, digest = MODELS[args.model]
    target = args.directory / filename
    if not target.exists() and args.download:
        args.directory.mkdir(exist_ok=True, parents=True)
        if shutil.disk_usage(args.directory).free <= size:
            raise OSError("Not enough disk space")
        url = f"https://huggingface.co/{source}/resolve/{rev}/{filename}"
        # Unique temporary name. Never overwrite another download in progress.
        with NamedTemporaryFile(dir=args.directory, suffix=".gguf.part") as file:
            tmp = Path(file.name)
            with requests.get(url, timeout=180, stream=True) as resp:
                resp.raise_for_status()
                for block in resp.iter_content(2**20):
                    file.write(block)
            file.flush()
            verify(tmp, size, digest)
            target.hardlink_to(tmp)
    else:
        verify(target, size, digest)
    print(target.resolve())


if __name__ == "__main__":
    main()
