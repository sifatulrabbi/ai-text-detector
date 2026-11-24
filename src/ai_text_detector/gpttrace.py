import importlib.util
from pathlib import Path
from typing import Sequence

REPO = "nakas/gpttrace-v8s-1b"
REVISION = "ac748e32ca8c90bb8858fadc427757728e27b063"
MAX_TOKENS = 7999


def pick_device(requested: str | None) -> str:
    import torch

    if requested:
        return requested
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_normalizer(snapshot: Path):
    spec = importlib.util.spec_from_file_location("gpttrace_normalize", snapshot / "normalize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.normalize_text


class GPTTraceScorer:
    def __init__(self, device: str | None = None, batch_size: int = 8, typography: bool = True, max_tokens: int = MAX_TOKENS):
        import torch
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import disable_progress_bars
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers.utils import logging as transformers_logging

        disable_progress_bars()
        transformers_logging.disable_progress_bar()
        snapshot = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=["model/*", "normalize.py"]))
        self.torch = torch
        self.device = pick_device(device)
        self.batch_size = batch_size
        self.typography = typography
        self.normalize = load_normalizer(snapshot)
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot / "model")
        self.model = AutoModelForSequenceClassification.from_pretrained(snapshot / "model").to(self.device).eval()
        self.max_tokens = max_tokens
        self.truncated = 0

    def score(self, texts: Sequence[str]) -> list[float]:
        prepared = [self.normalize(t, typography=self.typography) for t in texts]
        order = sorted(range(len(prepared)), key=lambda i: len(prepared[i]))
        results = [0.0] * len(prepared)
        for start in range(0, len(order), self.batch_size):
            batch = order[start : start + self.batch_size]
            encoded = self.tokenizer(
                [prepared[i] for i in batch],
                truncation=True,
                max_length=self.max_tokens,
                padding=True,
                return_tensors="pt",
                return_overflowing_tokens=False,
            )
            self.truncated += int((encoded["attention_mask"].sum(dim=1) >= self.max_tokens).sum())
            with self.torch.no_grad():
                logits = self.model(**{k: v.to(self.device) for k, v in encoded.items()}).logits.float().cpu()
            for i, row in zip(batch, logits):
                results[i] = (row[1] - row[0]).item()
        return results
