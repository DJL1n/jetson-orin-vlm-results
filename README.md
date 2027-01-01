# Qwen3.5-0.8B on Jetson Orin Nano 8GB

[简体中文](README.zh-CN.md) · **Rust + CUDA C++** · On-device multimodal inference · Results only

**120.39 tokens/s with a 512-token prompt. 99.72 tokens/s at an 8K total context.** This independent inference engine ran on a Jetson Orin Nano 8GB in 25 W mode with automatic clock scaling. With 7,936 tokens in the prompt, the engine delivered the 256th token in **5.89 s**, compared with **6.84 s** for llama.cpp on the same board.

## Text generation at 25 W

**December 30, 2026** · W4 weights · One request at a time · 256 output tokens · Median of four runs per engine and input length

```text
Input    Engine       Decode (tokens/s)
512      Ours         ██████████████████████████████▏ 120.39
         llama.cpp    █████████████████████▏           84.39

4,088    Ours         ███████████████████████████▋    110.55
         llama.cpp    ████████████████████▏            80.40

7,936    Ours         ████████████████████████▉        99.72
         llama.cpp    ███████████████████▎             77.12
```

| Input tokens | Decode gain vs. llama.cpp | First token (ms) | 256th token (ms) |
| ---: | ---: | ---: | ---: |
| 512 | **+42.66%** | 154.90 / 250.52 | 2273.25 / 3274.18 |
| 4,088 | **+37.50%** | 1295.44 / 1796.18 | 3601.92 / 4967.01 |
| 7,936 | **+29.31%** | 3332.65 / 3534.26 | 5889.17 / 6841.22 |

Times are **ours / llama.cpp**, measured from the start of each request. Both engines processed the full prompt. Decode speed covers the 255 intervals after the first token. At 8K, both engines spent over three seconds processing the prompt. Including that time, the **29.31%** decode advantage and shorter time to first token together brought the final token forward by **952 ms**.

**What the comparison covers.** Our engine ran first, followed by [llama.cpp Q4_0](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee) with all 25 layers on the GPU. The prompts were identical, but quantization formats and generated tokens differed. Our timer started inside the process as soon as input IDs were ready. We measured llama.cpp through a local streaming HTTP client. First-token and completion times include that interface difference. Server-side llama.cpp decode rates matched the client rates to two decimal places.

**8K repeatability.** In a separate run, we rotated the execution order of three builds. The featured build produced **99.70 tokens/s** across six requests (median, range 99.66–99.74). All six measurements cover the full decode.

## Engine overview

| Component | Role on the board |
| :--- | :--- |
| Rust runtime | Manages requests, tensors and reusable prefix state. Tested recovery after invalid input. |
| CUDA C++ and cuBLAS | Run the 24-layer text model with BF16, W8 or W4 weights. Text inputs and outputs share an 8,192-token budget. |
| Vision | A 12-layer BF16 encoder processes one 640 × 480 image. Switching between red and blue test images passed the response checks. |
| Tool calls | Generates a structured weather query. Tests check the tool name and city argument without calling an external service. |

## Earlier benchmarks at locked clocks

The results published on December 26, 2026 used earlier builds and MAXN_SUPER with fixed clocks. Compare engines **within each test**. The changes in power mode, builds and input lengths prevent a direct speedup calculation against the 25 W run.

### TensorRT Edge-LLM on the same board

**The project led on all six medians for these fixed inputs.** Image time to first token (TTFT) fell by 20.93% at W8 and 21.67% at W4 versus the previous project build. The percentages in the table use Edge-LLM as the baseline.

| Weights | Metric | This project | Edge-LLM | Difference |
| :--- | :--- | ---: | ---: | ---: |
| W8 | Text TTFT ↓ ms | 163.287 | 195.336 | 16.41% lower |
| W8 | Image TTFT ↓ ms | 158.546 | 174.320 | 9.05% lower |
| W8 | Decode ↑ tokens/s | 89.241 | 73.266 | 21.80% higher |
| W4 | Text TTFT ↓ ms | 163.308 | 228.490 | 28.53% lower |
| W4 | Image TTFT ↓ ms | 156.918 | 188.104 | 16.58% lower |
| W4 | Decode ↑ tokens/s | 99.569 | 91.823 | 8.44% higher |

Both engines ran sequentially on one Orin Nano 8GB in the same MAXN_SUPER window with a 1020 MHz GPU and 3199 MHz memory clock. Each configuration used a resident model, one request at a time, no cross-request cache hits, two warmups and ten measured requests. Text used identical 512-token prompts and 256 forced outputs. Decode covers the last 255 intervals. The 640 × 480 image prompt has 326 positions, so subtracting the two TTFT values would give a misleading estimate of vision cost.

The [TensorRT Edge-LLM v0.10.0](https://github.com/NVIDIA/TensorRT-Edge-LLM/tree/71dd1bae032e70771265917ec74d3ff4cad07a10) build includes compatibility changes for CUDA 12.6 and per-token timing. Once inputs are ready, timing ends at the first returned ID for this project and the first token callback for Edge-LLM. Both include vision preprocessing and encoding and exclude model loading and image file decoding. Vision precision differs (BF16 here, FP16 for Edge-LLM), as do weight formats and generated sequences. These results apply to the tested builds and inputs.

<details>
<summary>Earlier llama.cpp comparison and test protocol at locked clocks (2K, 4K, 8K)</summary>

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

| Weights | Previous TTFT | Revised TTFT | Time saved | Change in decode speed |
| :--- | ---: | ---: | ---: | ---: |
| W8 | 3422.166 ms | 3122.895 ms | 299.271 ms | −0.02% |
| W4 | 3420.029 ms | 3117.918 ms | 302.111 ms | −0.07% |

A separate llama.cpp run put the first-token lead at 17.6 ms for W8 and 110.9 ms for W4. The same W8 build varied by 33.8 ms across runs, more than its lead. The strongest 8K result is the **roughly 300 ms improvement over the previous build**. A consistent W8 lead over llama.cpp remains unproven.

### Long-context comparison protocol

| Setting | Protocol |
| :--- | :--- |
| Device | Jetson Orin Nano 8GB, MAXN_SUPER, GPU 1020 MHz, memory clock 3199 MHz |
| Workload | One request at a time, model resident, identical pretokenized prompts, no cross-request cache hits |
| Token budget | 1,792 / 3,840 / 7,936 input tokens plus 256 greedy outputs each |
| Sampling | Two warmups and ten measured requests per configuration. Tables show medians from separate measurement windows. |
| Baseline | [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee), Q8_0 and Q4_0, GPU offload, Flash Attention, batch and microbatch 512. Server capacity 8,448 to avoid truncation. |
| Timing | In-process session creation to first token ID versus local HTTP to first streamed event. Decode spans the remaining 255 arrival intervals. Model loading excluded. |

Quantization formats, timing boundaries and generated continuations can differ. The long-context table covers single-request text only. Concurrent serving remains untested.

</details>

## Output quality

**Jetson, 25 W.** Across four input lengths, full-vocabulary output hashes and generated token IDs matched the pre-optimization W4 reference for all 256 steps. On eight fixed cases with 130 Hugging Face reference token decisions, this project matched 130 at W8 and 113 at W4, unchanged after the performance work. The model returned the correct color when switching between two test images. Token agreement and task accuracy measure different outcomes.

**RTX 3090 development machine.** We split 90 synthetic questions evenly between development and held-out sets. Only held-out results appear below. A response had to finish within 24 greedy steps and match the target exactly after trimming surrounding whitespace. Extra explanation counted as a miss.

| Weights | Long-context color lookup | Addition | Chinese ID extraction | Total |
| :--- | ---: | ---: | ---: | ---: |
| BF16 | 26/27 | 9/9 | 1/9 | 36/45 |
| W8 | 26/27 | 9/9 | 0/9 | 35/45 |
| W4 | 24/27 | 5/9 | 0/9 | 29/45 |

All nine W8 extraction responses included the target digits, yet all failed the strict response requirement. W4 also lost ground in addition and retrieval. The sample is small, and multiple lookup questions share a register. These results cannot establish general accuracy or equal quality across engines.

## Memory use

A separate 25 W test measured memory during loading and repeated requests. Peak device buffers requested by the engine, including cached buffers, fell from **621.41 to 411.30 MiB** during W4 text loading. The same process went on to test images, tool prefixes and image changes. Its full-run peak fell from 790.77 to 774.95 MiB at W4 and from 1126.89 to 1111.07 MiB at W8.

Loading and full-run peaks occurred at different stages, so the savings cannot be added. These figures exclude system, driver, library-internal and host memory. The headline throughput results use a different build.

## Next measurements

1. Expand unseen inputs and report content errors, format violations and truncation separately.
2. Interleave engine runs and vary text and images to test repeatability.
3. Compare system memory, energy per token and sustained performance at 25 W and MAXN_SUPER.

---

This repository publishes project milestones and benchmark summaries. The implementation, weights, private traces and build artifacts are excluded.
