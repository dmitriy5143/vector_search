"""Warm single-request GPU experiment, changing only the trained GDN implementation."""

import concurrent.futures
import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import requests
import torch

E5 = "intfloat/multilingual-e5-small"
QWEN = "Qwen/Qwen3-0.6B"
REVISIONS = {
    E5: "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    QWEN: "c1899de289a04d12100db370d81485cdf75e47ca",
}
WEIGHTS = {
    E5: "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    QWEN: "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
}
SEED = 20261230
N = 16
EXTENDED = 128
NEW_TOKENS = 12
ORDER = ("native", "scan")
STAGES = ("search", "features", "reader", "rank", "qwen", "total")


def get_model_file(cache, model, name):
    """Pinned public model files, never transmit cached Hugging Face credentials."""
    directory = cache / REVISIONS[model]
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / name
    checksum = WEIGHTS[model] if name == "model.safetensors" else None
    if (
        file.exists()
        and file.stat().st_size > 0
        and (not checksum or hashlib.sha256(file.read_bytes()).hexdigest() == checksum)
    ):
        return
    url = f"https://huggingface.co/{model}/resolve/{REVISIONS[model]}/{name}"
    for suffix in ("", "?download=true"):
        try:
            digest = hashlib.sha256()
            tmp = file.with_suffix(file.suffix + ".part")
            with requests.get(url + suffix, stream=True, timeout=(10, 30)) as response:
                response.raise_for_status()
                with tmp.open("wb") as stream:
                    for part in response.iter_content(chunk_size=4 * 1024 * 1024):
                        digest.update(part)
                        stream.write(part)
            if checksum and digest.hexdigest() != checksum:
                raise ValueError(f"{model} weight checksum mismatch")
            tmp.replace(file)
            if checksum:
                print("Verified", model, flush=True)
            return
        except (requests.RequestException, ValueError) as err:
            if suffix:
                raise RuntimeError(
                    f"Failed to load {model} {name} ({type(err).__name__})"
                ) from None


def prepare(cache):
    common = ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"]
    files = {E5: common + ["special_tokens_map.json"], QWEN: common + ["vocab.json", "merges.txt"]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        downloads = [pool.submit(get_model_file, cache, m, k) for k in common for m in files]
        downloads.extend(
            pool.submit(get_model_file, cache, m, k)
            for m in files
            for k in files[m]
            if k not in common
        )
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        from experiments.colab import benchmark

        corpus = benchmark.download("corpus")
        queries = benchmark.download("queries")
        for f in downloads:
            f.result()

    def load(name, model_class):
        path = cache / REVISIONS[name]
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        model = (
            model_class.from_pretrained(path, local_files_only=True, torch_dtype=torch.float16)
            .half()
            .eval()
            .to("cuda")
        )
        return SimpleNamespace(model=model, tokenizer=tokenizer, device="cuda")

    enc = load(E5, AutoModel)
    llm = load(QWEN, AutoModelForCausalLM)
    llm.config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        use_cache=True,
        min_new_tokens=NEW_TOKENS,
        max_new_tokens=NEW_TOKENS,
        eos_token_id=llm.tokenizer.eos_token_id,
        pad_token_id=llm.tokenizer.pad_token_id,
    )
    return enc, llm, corpus, queries


def dense(enc, role, texts):
    batch = enc.tokenizer(
        [f"{role}: {t}" for t in texts],
        max_length=512,
        truncation=True,
        padding=True,
        return_tensors="pt",
    ).to(enc.device)
    hidden = enc.model(**batch).last_hidden_state.float()
    mask = batch["attention_mask"].unsqueeze(-1)
    return torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)


def shortlist(logits, bounds, cosine, choose):
    """Re-rank by mean of min-max scaled E5 and legal start/end joint log probability."""
    valid = bounds[..., 1] > bounds[..., 0]
    if not valid.any(1).all() or not np.isfinite(logits).all():
        raise ValueError("Malformed word features")
    z = np.where(valid[..., None], logits, -1e9)
    z -= np.logaddexp.reduce(z, axis=1, keepdims=True)
    spans = choose(z)
    a, b = spans.T
    i = np.arange(len(a))
    joint = z[i, a, 0] + z[i, b, 1]

    def scale(x):
        return (x - x.min()) / max(float(np.ptp(x)), 1e-8)

    winner = int(np.argmax(scale(cosine) + scale(joint)))
    start = int(bounds[winner, a[winner], 0])
    stop = int(bounds[winner, b[winner], 1])
    if not start < stop:
        raise ValueError("Empty reader span")
    return winner, start, stop


def prompt(q, doc, start, stop):
    context = doc[max(0, start - 240) : stop + 240]
    quote = doc[start:stop]
    return (
        f"<|im_start|>system\nОтветь на русском одной короткой фразой по фрагменту.<|im_end|>\n"
        f"<|im_start|>user\nВопрос: {q}\nФрагмент: {context}\nВозможная цитата: {quote}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def request(q, reader, enc, llm, corpus, index, ids, features):
    clock = time.perf_counter_ns
    torch.cuda.synchronize()
    start = clock()
    query = dense(enc, "query", [q])
    values, positions = torch.topk((query @ index.T)[0], k=5)
    keys = [ids[i] for i in positions.tolist()]
    cos = values.cpu().numpy()
    docs = [corpus[k] for k in keys]
    searched = clock()
    x, bounds = features.inputs(enc, [q] * 5, docs, 128)
    x = torch.from_numpy(x).to(device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    encoded = clock()
    y = reader(x)
    torch.cuda.synchronize()
    read = clock()
    z = y.cpu().numpy()
    j, a, b = shortlist(z, bounds, cos, features.select)
    text = prompt(q, docs[j], a, b)
    ranked = clock()
    tokens = llm.tokenizer(
        text, add_special_tokens=False, return_tensors="pt", return_token_type_ids=False
    ).to(llm.device)
    size = tokens.input_ids.shape[1]
    generated = llm.model.generate(**tokens, generation_config=llm.config)
    answer_ids = generated[0, size:].tolist()
    answer = llm.tokenizer.decode(answer_ids, skip_special_tokens=True)
    torch.cuda.synchronize()
    completed = clock()
    if len(answer_ids) != NEW_TOKENS:
        raise ValueError("Decoder length differs")
    clocks = (start, searched, encoded, read, ranked, completed)
    ms = [(stop - begin) / 1e6 for begin, stop in itertools.pairwise(clocks)]
    metadata = {
        "top5": keys,
        "doc": keys[j],
        "span": [a, b],
        "prompt_sha256": digest(text.encode()),
        "tokens": size,
        "output_sha256": digest(np.array(answer_ids, dtype="<i4").tobytes()),
        "answer_sha256": digest(answer.encode()),
        "new_tokens": len(answer_ids),
    }
    return dict(zip(STAGES, [*ms, (completed - start) / 1e6], strict=True)), metadata, z


def summary(rows):
    a, b = [np.array([[r[k][s] for s in STAGES] for r in rows]) for k in ORDER]
    if not (np.isfinite(a).all() and np.isfinite(b).all() and a.min() > 0 and b.min() > 0):
        raise ValueError("Invalid elapsed time")
    for x in (a, b):
        np.testing.assert_allclose(x[:, :-1].sum(1), x[:, -1])
    samples = np.random.default_rng(SEED).integers(len(rows), size=(4000, len(rows)))
    output = {}
    for col, name in enumerate(STAGES):
        x, y = a[:, col], b[:, col]
        ratio = x / y
        output[name] = {
            "native_ms": float(np.median(x)),
            "scan_ms": float(np.median(y)),
            "paired_speedup": float(np.median(ratio)),
            "paired_ci95": np.quantile(np.median(ratio[samples], axis=1), [0.025, 0.975]).tolist(),
            "paired_saved_ms": float(np.median(x - y)),
        }
    return output


@torch.inference_mode()
def run(path, *, extended=False):
    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA GPU required")
    print("Joint GPU run", torch.cuda.get_device_name(), flush=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    from experiments.colab import benchmark
    from experiments.colab import joint_features as features
    from experiments.colab.gdn_scan import variant
    from experiments.colab.qa_gpu import load_payload
    from experiments.colab.scan_kernel import scan

    model, _, manifest = load_payload(Path(__file__).with_name("payload.npz"))
    readers = {"native": model.cuda(), "scan": variant(model, scan)}
    enc, llm, corpus, queries = prepare(path.parent / "gpu_joint_models")
    import transformers
    import triton

    ids = sorted(corpus)
    index = torch.cat(
        [
            dense(enc, "passage", [corpus[k] for k in ids[i : i + 24]])
            for i in range(0, len(ids), 24)
        ]
    )
    if not torch.isfinite(index).all() or index.shape != (240, 384):
        raise ValueError("Unexpected E5 index")
    offset, count = (N + 2, EXTENDED) if extended else (0, N)
    keys = (
        np.random.default_rng(SEED)
        .permutation(sorted(queries))[offset : offset + count + 2]
        .tolist()
    )
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "models": REVISIONS,
        "gdn_checkpoint": manifest["checkpoint_sha256"],
        "revision": benchmark.REVISION,
        "index_shape": list(index.shape),
        "warmup": 2,
        "qwen_tokens": NEW_TOKENS,
        "seed": SEED,
        "e5_qwen_dtype": "float16",
        "gdn_dtype": "float32",
        "rows": [],
    }
    report.update(offset=offset, count=count)
    print("Index built, warming both readers", flush=True)
    for i, k in enumerate(keys, start=-2):
        order = ORDER[:: (-1 if i % 2 else 1)]
        row = {"qid": k, "order": order}
        outputs = {}
        for name in order:
            row[name], info, outputs[name] = request(
                queries[k], readers[name], enc, llm, corpus, index, ids, features
            )
            if row.setdefault("match", info) != info:
                raise AssertionError(f"Changed retrieval, span, prompt or generated answer for {k}")
        error = float(np.abs(outputs["native"] - outputs["scan"]).max())
        if error > 1e-3:
            raise AssertionError(f"GDN logits differ by {error}")
        row["max_abs_logit_error"] = error
        if i >= 0:
            report["rows"].append(row)
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if (i + 1) % 4 == 0:
            print("Measured", i + 1, "/", count, flush=True)
    report["summary"] = summary(report["rows"])
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("stage native_ms scan_ms paired_ratio CI95_low CI95_high", flush=True)
    for name, v in report["summary"].items():
        print(
            name,
            *(
                round(x, 4)
                for x in (v["native_ms"], v["scan_ms"], v["paired_speedup"], *v["paired_ci95"])
            ),
            flush=True,
        )
    print("JOINT_OK", count, "identical prompts and outputs", path, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), extended="--extended" in sys.argv[2:])
