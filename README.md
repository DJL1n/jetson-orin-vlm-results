# Qwen3.5-0.8B on Jetson Orin Nano 8GB

[中文](README.zh-CN.md) · **On-device inference** · December 26, 2026 · Results only

How quickly can an 8 GB edge device respond to a question, interpret an image and produce a structured tool call? This independent project measures those capabilities on a Jetson Orin Nano. The goal is to reduce waiting time while preserving model outputs and staying within the board’s memory budget.

| W4 text TTFT | W4 image TTFT | W4 decode |
| :--- | :--- | :--- |
| **163.31 ms** | **156.92 ms** | **99.57 tokens/s** |
| 512 input tokens | 640 × 480, 326 input positions | 256 output tokens |

## What runs on the board

- **Text** · BF16, 8-bit and 4-bit weights. Up to 8,192 tokens including generation.
- **Vision** · Single-image input at 640 × 480. Switching between red and blue test images passed the response checks.
- **Tool calls** · A single weather tool schema with argument checks. The test stops at structured output and makes no external calls.
- **Repeated requests** · Fixed-prefix reuse and recovery after invalid requests passed functional checks.

## Same-board comparison with TensorRT Edge-LLM

**The project led on all six medians for these fixed inputs.** Image time to first token (TTFT) fell by 20.93% at W8 and 21.67% at W4 versus the previous project build. The percentages in the table use Edge-LLM as the baseline.

| Weights | Metric | This project | Edge-LLM | Difference |
| :--- | :--- | ---: | ---: | ---: |
| W8 | Text TTFT ↓ ms | 163.287 | 195.336 | 16.41% lower |
| W8 | Image TTFT ↓ ms | 158.546 | 174.320 | 9.05% lower |
| W8 | Decode ↑ tokens/s | 89.241 | 73.266 | 21.80% higher |
| W4 | Text TTFT ↓ ms | 163.308 | 228.490 | 28.53% lower |
| W4 | Image TTFT ↓ ms | 156.918 | 188.104 | 16.58% lower |
| W4 | Decode ↑ tokens/s | 99.569 | 91.823 | 8.44% higher |

Both engines ran sequentially on one Orin Nano 8GB in the same MAXN_SUPER window with a 1020 MHz GPU and 3199 MHz memory clock. Each configuration used a resident model, one request at a time, no cross-request cache hits, two warmups and ten measured requests. Text used identical 512-token prompts and 256 forced outputs. Decode covers the last 255 intervals. The image prompt has 326 positions, so subtracting the two TTFT values would give a misleading estimate of vision cost.

The [TensorRT Edge-LLM v0.10.0](https://github.com/NVIDIA/TensorRT-Edge-LLM/tree/71dd1bae032e70771265917ec74d3ff4cad07a10) build includes compatibility changes for CUDA 12.6 and per-token timing. Once inputs are ready, timing ends at the first returned ID for this project and the first token callback for Edge-LLM. Both include vision preprocessing and encoding and exclude model loading and image file decoding. Vision precision differs (BF16 here, FP16 for Edge-LLM), as do weight formats and generated sequences. These results apply to the tested builds and inputs.

## Long-context results from an earlier build


Each pair shows **this project / llama.cpp**. Lower time to first token (TTFT) and higher decode throughput are better. Percentages are relative to llama.cpp. All six rows use one engine build and the same board.

| Budget | Weights | TTFT ↓ ms | Time saved | Decode ↑ tokens/s | Gain |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 2K | W8 | 527.954 / 706.492 | 25.27% | 87.856 / 82.232 | 6.84% |
| 2K | W4 | 526.704 / 726.489 | 27.50% | 97.862 / 90.419 | 8.23% |
| 4K | W8 | 1213.852 / 1492.752 | 18.68% | 84.134 / 80.590 | 4.40% |
| 4K | W4 | 1209.892 / 1535.273 | 21.19% | 93.225 / 88.360 | 5.51% |
| 8K | W8 | 3122.895 / 3139.966 | 0.54% | 77.498 / 77.347 | 0.20% |
| 8K | W4 | 3117.918 / 3228.845 | 3.44% | 85.133 / 84.517 | 0.73% |

**The clearest advantage is at 2K and 4K.** At 4K with W4, the first token arrived in 1.210 s versus 1.535 s. Generating all 256 tokens took 3.946 s versus 4.421 s.

### How much changed at 8K?

| Weights | Previous TTFT | Current TTFT | Time saved | Change in decode speed |
| :--- | ---: | ---: | ---: | ---: |
| W8 | 3422.166 ms | 3122.895 ms | 299.271 ms | −0.02% |
| W4 | 3420.029 ms | 3117.918 ms | 302.111 ms | −0.07% |

A separate llama.cpp run put the first-token lead at 17.6 ms for W8 and 110.9 ms for W4. The same W8 build varied by 33.8 ms across runs, more than its lead. The strongest 8K result is the **roughly 300 ms improvement over the previous build**. A consistent W8 lead over llama.cpp remains unproven.

## Output quality

**Jetson.** On eight fixed cases with 130 reference token decisions, this project matched 130 at W8 and 113 at W4, unchanged after the performance work. The model returned the correct color when switching between two test images. Token agreement and task accuracy measure different outcomes.

**RTX 3090 development machine.** We split 90 synthetic questions evenly between development and held-out sets. Only held-out results appear below. A response had to finish within 24 greedy steps and match the target exactly after trimming surrounding whitespace. Extra explanation counted as a miss.

| Weights | Long-context color lookup | Addition | Chinese ID extraction | Total |
| :--- | ---: | ---: | ---: | ---: |
| BF16 | 26/27 | 9/9 | 1/9 | 36/45 |
| W8 | 26/27 | 9/9 | 0/9 | 35/45 |
| W4 | 24/27 | 5/9 | 0/9 | 29/45 |

All nine W8 extraction responses included the target digits, yet all failed the strict response requirement. W4 also lost ground in addition and retrieval. The sample is small, and multiple lookup questions share a register. These results cannot establish general accuracy or equal quality across engines.

## Memory use

A later build was measured separately at 25 W. Peak device buffers requested by the engine, including cached buffers, fell from **621.41 to 411.30 MiB** during W4 text loading. The same process went on to test images, tool prefixes and image changes. Its full-run peak fell from 790.77 to 774.95 MiB at W4 and from 1126.89 to 1111.07 MiB at W8.

Loading and full-run peaks occurred at different stages, so the savings cannot be added. These figures exclude system, driver, library-internal and host memory. The speed comparisons above predate this memory update.

## Next measurements

1. Expand unseen inputs and report content errors, format violations and truncation separately.
2. Interleave engine runs and vary text and images to test repeatability.
3. Compare system memory, energy per token and sustained performance at 25 W and MAXN_SUPER.

## Long-context comparison protocol

| Setting | Protocol |
| :--- | :--- |
| Device | Jetson Orin Nano 8GB, MAXN_SUPER, GPU 1020 MHz, memory clock 3199 MHz |
| Workload | One request at a time, model resident, identical pretokenized prompts, no cross-request cache hits |
| Token budget | 1,792 / 3,840 / 7,936 input tokens plus 256 greedy outputs each |
| Sampling | Two warmups and ten measured requests per configuration. Tables show medians from separate measurement windows. |
| Baseline | [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee), Q8_0 and Q4_0, GPU offload, Flash Attention, batch and microbatch 512. Server capacity 8,448 to avoid truncation. |
| Timing | In-process session creation to first token ID versus local HTTP to first streamed event. Decode spans the remaining 255 arrival intervals. Model loading excluded. |

Quantization formats, timing boundaries and generated continuations can differ. The long-context table covers single-request text only. Concurrent serving remains untested.

This repository publishes project milestones and benchmark summaries. The implementation, weights, private traces and build artifacts are excluded.
