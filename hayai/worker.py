"""Isolated OCR process. Manifest and results are UTF-8 JSONL, one record per line image."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(os.environ.get("VIDEOCR_HAYAI_HOME", Path(__file__).resolve().parent))
MODEL = ROOT / "model"


def verify():
    hashes = json.loads(Path(__file__).with_name("model.json").read_text("utf8"))["sha256"]
    if set(p.name for p in MODEL.iterdir() if p.suffix in (".py", ".json", ".safetensors")) != set(hashes):
        raise RuntimeError("Unexpected or missing Hayai files. Run prepare.py.")
    for name, digest in hashes.items():
        with (MODEL / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise RuntimeError(f"Unexpected Hayai file checksum: {name}")


class Recognizer:
    def __init__(self, gpu):
        verify()
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HAYAI_DISABLE_COMPILE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
        )
        rev = "b53b807d3a2d5e2b3911292f2d69e5341cdc064c"
        data = Path(__file__).with_name("siglip.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != "c0b8c2e7f0527b0bea1b1d9abe0381c0f294352df92439c54590b8420e539118":
            raise ValueError("SigLIP2 config checksum mismatch")
        repo = Path(os.environ["HF_HOME"]) / "hub/models--google--siglip2-base-patch16-naflex"
        (repo / "refs").mkdir(parents=True, exist_ok=True)
        (repo / "refs/main").write_text(rev)
        (repo / "snapshots" / rev).mkdir(parents=True, exist_ok=True)
        (repo / "snapshots" / rev / "config.json").write_bytes(data)
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = torch.device("cuda" if gpu else "cpu")
        self.dtype = torch.float16 if gpu else torch.float32
        if gpu and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable for Hayai. Check GPU drivers or select CPU.")
        torch.set_num_threads(min(6, os.cpu_count() or 1))
        opts = dict(local_files_only=True, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(str(MODEL), **opts)
        self.model = AutoModel.from_pretrained(str(MODEL), use_safetensors=True, **opts)
        self.model.to(device=self.device, dtype=self.dtype).eval()
        self.batches = 0

    def decode(self, images):
        torch = self.torch
        tok = self.processor.tokenizer
        bos, eos, pad = tok.bos_token_id, tok.eos_token_id, tok.pad_token_id
        special = set(tok.all_special_ids) | {bos, eos, pad}
        steps = []

        def observe(module, args, output):
            # The pinned decoder greedily selects the last position, including step 1 after BOS.
            lp = output[:, -1].float().log_softmax(-1)
            steps.append(lp)

        with torch.inference_mode():
            batch = self.processor(images=images, max_patches="auto", device=self.device, dtype=self.dtype)
            order = list(batch["valid_indices"])
            if sorted(order) != list(range(len(images))):
                raise ValueError("Processor rejected an input crop")
            hook = self.model.decoder.output_head.register_forward_hook(observe)
            try:
                sequences = self.model._reference_generate(
                    batch["pixel_values"],
                    batch["pixel_attention_mask"],
                    batch["spatial_shapes"],
                    bos,
                    eos,
                    pad,
                    256,
                    self.device,
                )
            finally:
                hook.remove()
            self.batches += 1
            generated = sequences[:, 1:len(steps) + 1].to(self.device)
            # Use the actual decoder choice, including ties. Ignore forced padding after EOS.
            scores = torch.stack([lp.gather(1, ids[:, None]).squeeze(1)
                                  for lp, ids in zip(steps, generated.T)], 1)
            margins = torch.stack([lp.amax(-1) for lp in steps], 1) - scores
            logs, gaps = torch.stack((scores, margins)).tolist()
        decoded = {}
        for j, index in enumerate(order):
            seq = sequences[j].tolist()
            if seq[0] != bos:
                raise ValueError("Missing BOS")
            tokens, scores, unusual = [], [], []
            status = "truncated"
            for k, token in enumerate(seq[1:]):
                if gaps[j][k] >= 1e-3 or not math.isfinite(logs[j][k]):
                    raise ValueError(f"Hayai token/logit mismatch at {k}")
                if token in (eos, pad):
                    status = "eos" if token == eos else "pad"
                    break
                if token in special:
                    unusual.append(token)
                    continue
                tokens.append(token)
                scores.append(logs[j][k])
            raw = tok.decode(tokens, skip_special_tokens=True)
            if raw != tok.decode(seq[1:], skip_special_tokens=True):
                raise ValueError("Text/token alignment failed")
            decoded[index] = dict(
                text=raw,
                tokens=tokens,
                logp=scores,
                length=len(tokens),
                mean_logp=sum(scores) / len(tokens) if tokens else None,
                p10_logp=sorted(scores)[(len(tokens) - 1) // 10] if tokens else None,
                special=unusual,
                stop=status,
                repetitive=bool(re.search(r"(.{2,12})\1{5,}", raw)),
            )
        return decoded

    def recognize(self, records, size=16):
        if size < 1:
            raise ValueError("Invalid batch size")
        # Header-only planning keeps memory bounded even for long videos.
        headers = [{"path": item["path"]} for item in records]
        started = False
        for _, indices, _ in self.processor.plan_batches(headers, batch_size=size):
            if not started:
                print("HAYAI_STAGE:ocr_started", flush=True)
                started = True
            yield from self._recognize_batch([records[i] for i in indices], size)

    def _recognize_batch(self, records, size):
        from PIL import Image

        cursor = 0
        while cursor < len(records):
            chunk = records[cursor : cursor + size]
            images = []
            for item in chunk:
                with Image.open(item["path"]) as im:
                    images.append(im.convert("RGB"))
            try:
                results = self.decode(images)
            except self.torch.cuda.OutOfMemoryError:
                if len(chunk) == 1:
                    raise RuntimeError(f"Hayai GPU out of memory for {chunk[0]['id']}") from None
                size = max(1, len(chunk) // 2)
            else:
                for index, result in results.items():
                    yield dict(id=chunk[index]["id"], **result)
                cursor += len(chunk)
                continue
            self.torch.cuda.empty_cache()


def main():
    job = Path(sys.argv[1])
    os.environ["HF_HOME"] = str(job / "cache")
    started = time.monotonic()
    records = [json.loads(line) for line in (job / "requests.jsonl").read_text("utf8").splitlines()]
    engine = Recognizer(sys.argv[2] == "cuda")
    print("HAYAI_STAGE:planning_batches", flush=True)
    with (job / "results.jsonl").open("x", encoding="utf8") as output:
        for i, result in enumerate(engine.recognize(records), 1):
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=output, flush=True)
            if i % 64 == 0:
                print(i, len(records), flush=True)
    stats = dict(
        images=len(records),
        batches=engine.batches,
        seconds=time.monotonic() - started,
        peak_cuda=engine.torch.cuda.max_memory_allocated() if engine.device.type == "cuda" else 0,
    )
    (job / "stats.json").write_text(json.dumps(stats), "utf8")


if __name__ == "__main__":
    main()
