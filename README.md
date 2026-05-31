# Djezzy Customer-Support Chatbot — Training & Inference Pipeline

End-to-end, **fully local**, multilingual (FR / AR / EN / Darija) LLM pipeline for the Master 2 graduation project _**Enhancing Customer Experience through an AI Chatbot — The Case of Djezzy**_.

The repo is one notebook plus one requirements file. Run it top to bottom and it will: load your datasets, fine-tune a 4-bit-quantized base model with LoRA adapters, evaluate it, build a FAISS retrieval index, and ship a self-contained `export/` folder with a CLI chat script.

---

## 1. Hardware target

| Resource | Spec |
|---|---|
| GPU | RTX 4050 Laptop, **6 GB VRAM** |
| CPU | Intel i7 13th gen |
| RAM | 16 GB |
| OS  | Windows 11 (with WSL2 recommended) or Linux |

Every defaultin the notebook (model size, sequence length, batch size, optimizer, attention impl, embedder size) is tuned to fit this envelope without OOM.

---

## 2. Files

```
.
├── djezzy_chatbot_pipeline.ipynb      # the entire pipeline (25 sections)
├── requirements.txt                   # pinned package versions
└── README.md                          # this file
```

You also need a `data/` folder next to the notebook, containing whichever of these you have:

```
data/
├── train.jsonl                  # Alpaca {instruction, input, output, ...}
├── val.jsonl                    # Alpaca
├── train_chatml.jsonl           # ChatML {messages: [{role, content}, ...]}    ← preferred
├── val_chatml.jsonl
├── train_sharegpt.jsonl         # ShareGPT {conversations: [{from, value}, ...]}
├── val_sharegpt.jsonl
├── instruction_dataset.jsonl    # extra Alpaca rows (auto-merged)
├── conversation_dataset.jsonl   # extra ChatML rows (auto-merged)
├── faq_dataset.jsonl            # {question, answer, ...} (auto-merged)
├── clean_dataset.jsonl          # raw scraped pages (RAG fallback source)
└── rag_chunks.jsonl             # {chunk_id, chunk_text, source_url, ...}
```

The pipeline is robust to any subset being absent — it logs `[skip]` and moves on. The minimum to train is `train_chatml.jsonl` _or_ `train.jsonl` _or_ `train_sharegpt.jsonl`. The minimum to build RAG is `rag_chunks.jsonl` _or_ `clean_dataset.jsonl`.

---

## 3. Setup

### 3.1 Create the env

```bash
# WSL2 / Linux
python -m venv .venv
source .venv/bin/activate

# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3.2 Install PyTorch first (CUDA 12.1 build)

```bash
pip install --index-url https://download.pytorch.org/whl/cu121 \
            torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1
```

### 3.3 Install everything else

```bash
pip install -r requirements.txt
```

### 3.4 Sanity check the GPU

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected: `True NVIDIA GeForce RTX 4050 Laptop GPU`.

---

## 4. Running the pipeline

Open the notebook in JupyterLab / VS Code and run cells **in order**. The headers below match the section numbers in the notebook.

| # | Section | What it does |
|---|---|---|
| 1 | Environment Setup     | Defines folder layout under `outputs/<run>/` |
| 2 | Install Dependencies  | Optional convenience cell (skip if you ran `pip install -r requirements.txt`) |
| 3 | Imports               | One central import block |
| 4 | GPU Detection         | Determines a "capacity tier" used downstream |
| 5 | VRAM Optimization     | TF32, expandable segments, `CAP` profile (seq_len, batch, LoRA r) |
| 6 | Dataset Loading       | Loads each JSONL if present |
| 7 | Dataset Validation    | Schema checks, language stats, drops bad rows |
| 8 | Data Formatting       | Converts everything to canonical ChatML |
| 9 | Tokenizer Setup       | Loads the Qwen2.5 tokenizer + completion-only loss masking |
| 10 + 11 | Model + Quantization | Loads `Qwen/Qwen2.5-3B-Instruct` in 4-bit NF4 |
| 12 | LoRA                 | r=16, α=32, targets q/k/v/o + gate/up/down |
| 13 | Training Args        | paged AdamW 8-bit, cosine LR, bf16, gradient checkpointing |
| 14 | Trainer              | Builds HF dataset + custom dynamic-pad collator |
| 15 | Fine-Tuning          | `trainer.train()` with auto-resume from latest checkpoint |
| 16 | Evaluation           | Perplexity + 10 multilingual prompts + OOD redirect rate |
| 17 | Save Adapter         | Writes LoRA + tokenizer + run-config metadata |
| 18 | Merge LoRA           | Optional CPU-side merge into a standalone fp16 model |
| 19 | Inference Pipeline   | Reloads in 4-bit, exposes `chat_generate()` |
| 20 | Interactive Chat     | CLI loop with `/temp`, `/sys`, `/rag on`, `/reset`, `/quit` |
| 21 | RAG Preparation      | Loads/cleans `rag_chunks.jsonl` (fallback: chunks `clean_dataset.jsonl`) |
| 22 | Embeddings           | `paraphrase-multilingual-MiniLM-L12-v2` on CPU |
| 23 | FAISS Indexing       | `IndexFlatIP` on normalized embeddings |
| 24 | Retrieval Testing    | `rag_search()` + `rag_chat()` end-to-end |
| 25 | Final Export         | Bundles adapter / merged / rag / `inference.py` into `export/` |

### Quick smoke test before the real run

```bash
# Train on 200 examples for ~5 min so you know the wiring works
DJEZZY_SMOKE=1 jupyter nbconvert --execute djezzy_chatbot_pipeline.ipynb \
    --to notebook --output djezzy_smoke_run.ipynb
```

### Real run

Just run the notebook normally. Expected wall-clock with `train.jsonl` (~45 k rows), seq_len=1024, effective batch=16, 1 epoch, on RTX 4050: **~6–9 hours**. The trainer auto-saves every quarter-epoch and resumes from the latest checkpoint if you Ctrl-C and re-run.

---

## 5. Why these design choices

### 5.1 Base model: `Qwen/Qwen2.5-3B-Instruct`

| Candidate | AR/FR | Instruct | 6 GB QLoRA | License | Decision |
|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct  | strong AR + FR + EN | yes | ~1.8 GB 4-bit | Apache-2.0 | **chosen** |
| Qwen2.5-1.5B-Instruct| strong              | yes | ~0.9 GB 4-bit | Apache-2.0 | fallback if OOM |
| Gemma-2-2b-it        | weak Arabic         | yes | ~1.4 GB 4-bit | Gemma      | rejected (Arabic) |
| Phi-3.5-mini         | limited Arabic      | yes | ~2.3 GB 4-bit | MIT        | rejected (Arabic) |
| TinyLlama-1.1B       | very weak           | partial | ~0.7 GB 4-bit | Apache-2.0 | rejected (capacity) |

Qwen2.5's tokenizer handles Arabic script natively (no character-level fallback), and its instruction-tuned variant gives a strong starting point so we don't have to teach the model both Djezzy domain knowledge _and_ chat behavior from scratch.

To switch to 1.5B, set the env var **before** running Section 9:

```python
import os; os.environ["DJEZZY_MODEL_ID"] = "Qwen/Qwen2.5-1.5B-Instruct"
```

### 5.2 Quantization: 4-bit NF4 + double quant + bf16 compute

Standard QLoRA recipe. Effective ~3.6 bits/param, quality ≈ fp16 in practice. We do compute in **bf16** (not fp16) because Ada (RTX 4050) supports it natively and it eliminates the softmax-overflow class of bugs you hit in long Arabic sequences.

### 5.3 LoRA: r=16, α=32, attention + MLP

Targeting both attention (q/k/v/o) and MLP (gate/up/down) catches ~95 % of the trainable signal for Llama-style architectures. r=16 is the published QLoRA default and what we'd recommend cite in the thesis. Trainable parameters: ~25 M out of 3 B (~0.8 %).

### 5.4 Sequence length: 1024 on 6 GB

The dominant VRAM cost during training isn't the weights (~1.8 GB in 4-bit) — it's the activations, which scale linearly with `seq_len × batch`. At seq_len=1024, micro_bs=1 with gradient checkpointing, peak training VRAM lands around 4.5–5 GB on the RTX 4050, leaving headroom for the optimizer paging spikes. If you push seq_len=2048 you will OOM.

If your dataset has very few long examples (which is typical for support FAQs), you can drop to seq_len=768 or 512 and gain ~30 % speed at no quality cost.

### 5.5 Optimizer: paged AdamW 8-bit

`paged_adamw_8bit` keeps optimizer state in 8-bit on GPU and pages it to CPU RAM on transient pressure. Saves ~1 GB vs. fp32 Adam and removes the optimizer as the OOM trigger.

### 5.6 RAG: MiniLM-L12-v2 + FlatIP

For ~2 k chunks, `IndexFlatIP` on cosine-normalized vectors gives sub-ms search and zero tuning. `paraphrase-multilingual-MiniLM-L12-v2` embeds 50+ languages at 384-dim — small enough to live entirely on CPU and leave the GPU free for the LLM.

If retrieval recall ever becomes the bottleneck, swap to `BAAI/bge-m3` — change one env var (`DJEZZY_EMB_MODEL`) and rebuild the index.

---

## 6. Outputs

After a full run:

```
outputs/qwen25-3b-djezzy-qlora-v1/
├── adapter/                  # LoRA weights (~50–200 MB)
│   ├── adapter_model.safetensors
│   ├── adapter_config.json
│   ├── tokenizer.* (kept here for traceability)
│   └── djezzy_run_meta.json
├── checkpoints/              # training checkpoints (auto-pruned to 2 latest)
├── merged/                   # merged fp16 model (~6 GB) — standalone
├── logs/                     # tensorboard logs
├── rag/                      # FAISS index + chunks + embeddings
└── export/                   # everything you need to ship the bot
    ├── adapter/
    ├── merged/
    ├── rag/
    ├── inference.py          # standalone CLI chatbot
    ├── run_meta.json
    └── README.md
```

To chat **without the notebook**:

```bash
cd outputs/qwen25-3b-djezzy-qlora-v1/export
python inference.py            # plain chat
python inference.py --rag      # with retrieval injected
python inference.py --no-merged --rag    # if you didn't merge
```

Expected inference VRAM (Qwen2.5-3B in 4-bit): **~2.0–2.5 GB** including KV cache for 2 k context.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA out of memory` during training | Restart kernel. Lower `CAP["max_seq_len"]` to 768 or 512. If still OOM: switch base model to `Qwen2.5-1.5B-Instruct`. |
| `bitsandbytes` import error on Windows | Either install via `pip install bitsandbytes==0.44.1` (works on recent versions) or use WSL2. |
| `torch` reports `False` for CUDA | Re-install PyTorch with the explicit CUDA wheel index (Section 3.2). The default `pip install torch` pulls a CPU-only build. |
| Loss is `nan` after a few steps | You're on fp16 with no bf16 fallback — most often happens on Pascal/Turing. Set `USE_BF16 = False` and try smaller LR (`1e-4`). |
| Training is very slow | Check `attn_implementation` is `"sdpa"` (Section 5). Check no other process is holding VRAM (`nvidia-smi`). |
| Model parrots the user prompt back | Loss masking is broken for your data shape — re-render one example via `tokenizer.apply_chat_template(...)` and confirm `<\|im_start\|>assistant` markers appear. |
| OOD prompts hallucinate Djezzy offers | Increase `repetition_penalty` to 1.1, drop temperature to 0.1, and add more redirect-style examples to the SFT data. |

---

## 8. Notes for the thesis

Useful numbers to cite:

* **Architecture**: Qwen2.5-3B-Instruct + QLoRA NF4 + double-quant + LoRA(r=16, α=32) on q/k/v/o + gate/up/down; trainable params ≈ 25 M / 3 B.
* **Compute**: RTX 4050 6 GB; bf16 compute; paged AdamW 8-bit; gradient checkpointing; effective batch = 16; seq_len = 1024.
* **Quality**: report final eval loss + perplexity (Section 16) and side-by-side qualitative samples in FR / AR / Darija / EN.
* **RAG**: ~2 k chunks; 384-dim multilingual MiniLM embeddings; FAISS Flat-IP; sub-ms retrieval; redirect-rate on OOD probes (Section 16.3).

---

## License

The pipeline code is yours to use for the graduation project. The base model (Qwen2.5) is Apache-2.0. Verify any redistributable artifacts (the `merged/` model especially) against the Qwen2.5 license terms before public release.
=======
# local-llm-chatbot
An enterprise-grade local AI assistant developed as a final-year engineering project and internship at Djezzy. The system integrates Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), PDF knowledge extraction, semantic search, and conversational AI capabilities while operating entirely offline to ensure data privacy and security.
>>>>>>> 0857429e6056f63df640c01f6f1d4ce05feab685
