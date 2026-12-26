# Qwen3.5-0.8B on Jetson Orin Nano 8GB

[中文](README.zh-CN.md) · **On-device inference** · December 26, 2026 · Results only

How quickly can an 8 GB edge device respond to a question, interpret an image and produce a structured tool call? This independent project measures those capabilities on a Jetson Orin Nano. The goal is to reduce waiting time while preserving model outputs and staying within the board’s memory budget.

| 2K text · W4 | 4K text · W4 | 8K text · W4 |
| :--- | :--- | :--- |
| **97.86 tokens/s** | **325 ms saved** | **302 ms saved** |
| Decode throughput | First token vs. llama.cpp | First token vs. previous build |

## What runs on the board

- **Text** · BF16, 8-bit and 4-bit weights. Up to 8,192 tokens including generation.
- **Vision** · Single-image input at 640 × 480. Switching between red and blue test images passed the response checks.
- **Tool calls** · A single weather tool schema with argument checks. The test stops at structured output and makes no external calls.
- **Repeated requests** · Fixed-prefix reuse and recovery after invalid requests passed functional checks.

## Text benchmarks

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

## Quality checks

On both the Jetson and an RTX 3090, generated token IDs and full-vocabulary score digests matched the previous build on all six long-text cases, compared separately per device. On the Jetson, 2,048 short-text output tokens also matched.

A nine-question long-context lookup test on the RTX 3090 scored **9/9 BF16 · 9/9 W8 · 8/9 W4**. The existing W4 error remains. These checks cover regression on fixed inputs. They cannot establish general model accuracy or quality equivalence to llama.cpp.

## Next measurements

1. **Repeatability** · Alternate the two engines in randomized order, vary prompts and report run-to-run variation, especially at 8K.
2. **Vision and tools** · Measure image latency, tool argument accuracy and behavior after image changes on the same build.
3. **Quality and deployment** · Expand long-context retrieval tests, investigate the W4 miss and compare memory and energy per token at 25 W and MAXN_SUPER.

## Measurement notes

| Setting | Protocol |
| :--- | :--- |
| Device | Jetson Orin Nano 8GB, MAXN_SUPER, GPU 1020 MHz, memory clock 3199 MHz |
| Workload | One request at a time, model resident, identical pretokenized prompts, no cross-request cache hits |
| Token budget | 1,792 / 3,840 / 7,936 input tokens plus 256 greedy outputs each |
| Sampling | Two warmups and ten measured requests per configuration. Tables show medians from separate measurement windows. |
| Baseline | [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee), Q8_0 and Q4_0, GPU offload, Flash Attention, batch and microbatch 512. Server capacity 8,448 to avoid truncation. |
| Timing | In-process session creation to first token ID versus local HTTP to first streamed event. Decode spans the remaining 255 arrival intervals. Model loading excluded. |

Quantization formats, timing boundaries and generated continuations can differ. The table covers single-request text only. Vision, tool use and concurrent traffic need separate measurements.

This repository publishes project milestones and benchmark summaries. The implementation, weights, private traces and build artifacts are excluded.
