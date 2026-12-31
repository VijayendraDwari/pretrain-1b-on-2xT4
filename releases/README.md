# Anvaya-1B checkpoint releases

The original run reached `1.5B` at update 11,445. Seven further checkpoints cover the D2O continuation. Hugging Face `main` now serves the `3.04B` weights at update 23,228 (3,044,540,416 input tokens).

[Hugging Face model and loading instructions](https://huggingface.co/Vijayendra/Anvaya-1B#load-a-checkpoint)

## Public training lineage

The 17 tags approximate cumulative model-input tokens. Each update processes 131,072 tokens. Repeated samples count toward this total.

| Revision | Update | Exact model-input tokens | Validation NLL | PPL | Token accuracy |
|---|---:|---:|---:|---:|---:|
| [`160M`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/160M) | 1,225 | 160,563,200 | 4.75070 | 115.67 | 25.21% |
| [`240M`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/240M) | 1,829 | 239,730,688 | 4.26552 | 71.20 | 30.09% |
| [`320M`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/320M) | 2,436 | 319,291,392 | 3.98411 | 53.74 | 32.38% |
| [`400M`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/400M) | 3,031 | 397,279,232 | 3.81320 | 45.30 | 33.69% |
| [`560M`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/560M) | 4,269 | 559,546,368 | 3.58536 | 36.07 | 35.71% |
| [`800M`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/800M) | 6,042 | 791,937,024 | 3.41344 | 30.37 | 37.31% |
| [`1B`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/1B) | 7,879 | 1,032,716,288 | 3.30334 | 27.20 | 38.32% |
| [`1.2B`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/1.2B) | 9,090 | 1,191,444,480 | 3.25586 | 25.94 | 38.92% |
| [`1.35B`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/1.35B) | 10,282 | 1,347,682,304 | 3.22915 | 25.26 | 39.13% |
| [`1.5B`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/1.5B) | 11,445 | 1,500,119,040 | 3.21237 | 24.84 | 39.36% |
| [`1.57B`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/1.57B) | 11,979 | 1,570,111,488 | 3.20340 | 24.62 | 39.45% |
| [`1.73B`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/1.73B) | 13,209 | 1,731,330,048 | 3.19028 | 24.30 | 39.63% |
| [`1.96B`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/1.96B) | 14,990 | 1,964,769,280 | 3.17405 | 23.90 | 39.76% |
| [`2.27B`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/2.27B) | 17,313 | 2,269,249,536 | 3.15485 | 23.45 | 40.03% |
| [`2.50B`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/2.50B) | 19,083 | 2,501,246,976 | 3.14254 | 23.16 | 40.08% |
| [`2.73B`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/2.73B) | 20,863 | 2,734,555,136 | 3.13160 | 22.91 | 40.18% |
| [`3.04B`](https://huggingface.co/Vijayendra/Anvaya-1B/tree/3.04B) | 23,228 | 3,044,540,416 | 3.11608 | 22.56 | 40.44% |

On the fixed 131,072-token D1 validation sample, perplexity fell from 24.84 to 22.56 during the continuation (about 9.2%). The seven continuation evaluations used the saved training states on restart, before FP16 export. These measurements do not quantify export error or downstream task performance.

## Download a specific checkpoint

```python
from huggingface_hub import snapshot_download

path = snapshot_download("Vijayendra/Anvaya-1B", revision="1.5B")
```

Use `3.04B` for the latest listed checkpoint. For reproducible experiments, record the resolved commit hash. The original run's `1.5B` tag resolves to `f042ff01dc876b90b035b0d35c23bdfd4adf3a4b`.

## Export and resume

Each public release contains FP16 Safetensors reconstructed from two FSDP ranks, the model configuration, reference code, tokenizer and provenance files. For the continuation exports, the exporter compared FP16 slices with the source tensors, reloaded the weights and checked for finite CPU logits.

To resume the training trajectory, use the [two-rank training checkpoints](../docs/07_resume_across_sessions.md). Public exports omit optimizer and GradScaler state.
