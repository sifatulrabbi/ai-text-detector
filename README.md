# ai-text-detector

A local command-line AI-text detector built on [GPTTrace v8s](https://huggingface.co/nakas/gpttrace-v8s-1b), an open-weight 1B classifier. It scores a Markdown or plain-text file and shows which bullets and paragraphs read as machine-written, without a word limit or an upload.

## Setup

```sh
uv sync
```

The first run downloads the model, about 4 GB, into the Hugging Face cache at a pinned revision. It runs on the Apple Silicon GPU (`mps`) when available, otherwise on the CPU.

## Use

```sh
uv run ai-text-detector score resume.md
uv run ai-text-detector score resume.md --split headings
uv run ai-text-detector score - --json < draft.md
uv run ai-text-detector eval --ai polished.md --human mine.md
uv run ai-text-detector eval eval-set.jsonl
```

`score` splits the document into sections at `---` rules, or at headings when the document has no rules (`--split` overrides this), and splits each section into bullets and paragraphs. Each section is scored whole, up to the model's 7,999 tokens. Only sections longer than `--max-words` (default 4000) are cut into smaller windows. Scores are logits, where higher means more AI-like, and the default verdict threshold is 0:

- **window**: the section's verdict. Sections under `--min-words` (default 100) are marked with `?`, because the model can't judge short text reliably.
- **alone**: one bullet scored by itself. Treat it as a hint only.
- **occl**: how much the section's score drops when the bullet is removed. Treat it as a hint only.

`eval` measures how well each signal separates AI from human text, using whole labelled documents (`--ai`, `--human`) or JSONL rows with `version`, `label`, `section` and `text`. Prefer whole documents: date and location lines move the score a lot, and a JSONL set built without them doesn't match what `score` sees.

Measured on 2026-11-23 against three versions of one resume (two AI-written, one in the author's own words), on the role sections with 100+ words: AUROC 0.978. 8 of 9 AI sections and 0 of 5 human sections were flagged. Per-bullet signals were much weaker (AUROC 0.58 to 0.69). Keyword lists such as a skills section read as AI regardless of who wrote them.

## Tests

```sh
uv run pytest           # fast tests with a fake scorer
uv run pytest -m model  # loads the real model
```

## Licence

The code is yours. The model weights are CC BY-SA 4.0, and `normalize.py` is loaded from the model snapshot rather than copied here.
