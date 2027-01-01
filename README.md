# Qwen3.5-0.8B on Jetson Orin Nano 8GB

[简体中文](README.zh-CN.md) · **Rust + CUDA C++** · On-device multimodal inference · Results only

**120.39 tokens/s with a 512-token prompt. 99.72 tokens/s at an 8K total context.** This independent inference engine ran on a Jetson Orin Nano 8GB in 25 W mode with automatic clock scaling. With 7,936 tokens in the prompt, the engine delivered the 256th token in **5.89 s**, compared with **6.84 s** for llama.cpp on the same board.

**[Six-engine benchmarks](#six-engines-on-one-orin-nano)** · llama.cpp · TensorRT Edge-LLM · MLC LLM · vLLM · mistral.rs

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

## Six engines on one Orin Nano

**December 27, 2026 · MAXN_SUPER · GPU 1020 MHz · Memory 3199 MHz.** All six engines ran text and single-image inference on the same 8GB board. In the three-engine run, our W4 and W8 builds led both llama.cpp and TensorRT Edge-LLM on all six medians. **The closest BF16 decode result was mistral.rs** at 53.940 tokens/s versus our 54.593.

**Read each cell as ours / baseline.** A letter identifies a measurement window. Each row uses the build and clocks measured alongside that baseline. The newer 25 W numbers above belong to a separate experiment. TTFT means time to first token.

| Run · Precision · Baseline | Text TTFT ↓ ms | Image TTFT ↓ ms | Decode ↑ tokens/s |
| :--- | ---: | ---: | ---: |
| A · W4 · llama.cpp Q4_0 | 163.191 / 221.124 | 158.748 / 296.979 | 99.213 / 91.947 |
| A · W4 · TensorRT Edge-LLM | 163.191 / 227.922 | 158.748 / 190.037 | 99.213 / 91.854 |
| A · W8 · llama.cpp Q8_0 | 163.489 / 216.179 | 158.257 / 297.499 | 89.183 / 83.538 |
| A · W8 · TensorRT Edge-LLM | 163.489 / 195.349 | 158.257 / 173.790 | 89.183 / 73.410 |
| B · W4 · MLC O0 | 161.816 / 965.872 | 156.898 / 755.689 | 99.296 / 39.394 |
| C · BF16 · mistral.rs | 147.704 / 193.009 | 142.686 / 507.735 | 54.593 / 53.940 |
| D · BF16 · vLLM Decode Graph | 148.051 / 150.571 | 143.586 / 193.406 | 54.658 / 51.305 |
| D · BF16 · vLLM eager | 148.051 / 231.121 | 143.586 / 188.922 | 54.658 / 11.736 |
| E · BF16 · vLLM eager | 147.346 / 229.732 | 142.399 / 189.573 | 54.464 / 11.830 |

One request at a time, two warmups and ten timed requests per configuration. Each value is a median. Text uses 512 input IDs and 256 forced outputs. Decode spans the last 255 intervals. The image task asks for the color of the left square in the same 640 × 480 image.

- **A · Quantized inference.** [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee) uses Q4_0 or Q8_0 with a Q8_0 vision projector. The CUDA 12.6 adaptation of TensorRT Edge-LLM v0.10.0 uses FP16 vision. We use BF16 vision. Quantization formats and generated text differ.
- **B · MLC LLM.** [MLC](https://github.com/mlc-ai/mlc-llm/tree/f84d991c7da97a210af740e670f451b01662f5e1) used q4f16_1 at O0 with CUDA Graph, FlashInfer and CUTLASS disabled. It resized the image to 448 × 448 and processed 222 positions including 196 visual positions. Other engines processed 326 including 300 visual positions. The image task is shared, but the amount of work differs.
- **C · mistral.rs 0.9.5.** We alternated images to avoid vision cache hits. In a separate run, default decode throughput changed from 54.011 to 53.290 tokens/s between two measurements. That 1.33% variation is comparable to the 1.21% gap in C. We treat BF16 decode as a close result.
- **D and E · vLLM 0.20.0+cu126.** D compares decode-only CUDA Graph with eager execution. E is an earlier eager run. Both used the Jetson build with torch.compile disabled. The first asynchronous callback can include work submitted for later tokens, so text TTFT includes scheduling effects.

**Timing boundaries.** Our engine takes in-process token IDs or RGB pixels. llama.cpp and mistral.rs include local HTTP streaming and PNG decoding for images. Edge-LLM and MLC use callbacks, and vLLM returns IDs through its Python interface. These measurements describe the tested configurations. Different interfaces, precision and response content limit comparisons across rows.

<details>
<summary>How execution mode changed decode throughput</summary>

| Engine | Mode change | Decode before → after (tokens/s) |
| :--- | :--- | ---: |
| vLLM BF16 | Eager → decode-only CUDA Graph | 11.736 → 51.305 |
| MLC W4 | CUDA Graph off → on | 39.415 → 41.729 |
| mistral.rs BF16 | CUDA Graph off → default with FlashInfer | 42.881 → 54.011 |
| mistral.rs BF16 | FlashInfer off → default with CUDA Graph | 52.076 → 54.011 |

vLLM decode sped up **4.37×** in D, while image TTFT increased from 188.922 to 193.406 ms. MLC and mistral.rs used separate text runs. The MLC switch preserved the output IDs. Disabling FlashInfer in mistral.rs changed the third generated token. Each row compares settings, independent of test order.

</details>

### Output agreement across six engines

Each engine received the same reference history at each step. The table counts matches to the Hugging Face Transformers next-token ID across **130 positions** in eight examples, including 54 positions from two tool calls. A dash means no result for that precision. FP16 vLLM appears only in this quality check.

| Engine | BF16 | FP16 | W8 | W4 |
| :--- | ---: | ---: | ---: | ---: |
| Ours | 130 | — | 130 | 113 |
| llama.cpp | — | — | 129 | 112 |
| TensorRT Edge-LLM | — | — | 96 | 112 |
| MLC LLM | — | — | — | 110 |
| mistral.rs | 129 | — | — | — |
| vLLM | 128 | 130 | — | — |

This measures next-token agreement under a supplied history. It does not establish free-generation accuracy or equal quality across engines.

## Engine overview

| Component | Role on the board |
| :--- | :--- |
| Rust runtime | Manages requests, tensors and reusable prefix state. Tested recovery after invalid input. |
| CUDA C++ and cuBLAS | Run the 24-layer text model with BF16, W8 or W4 weights. Text inputs and outputs share an 8,192-token budget. |
| Vision | A 12-layer BF16 encoder processes one 640 × 480 image. Switching between red and blue test images passed the response checks. |
| Tool calls | Generates a structured weather query. Tests check the tool name and city argument without calling an external service. |

## Earlier benchmarks at locked clocks

The results published on December 26, 2026 used earlier builds and MAXN_SUPER with fixed clocks. Compare engines **within each test**. The changes in power mode, builds and input lengths prevent a direct speedup calculation against the 25 W run.

<details>
<summary>December 26 · Earlier TensorRT Edge-LLM comparison</summary>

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

</details>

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

**Matched requests at 25 W.** Each process ran 12 text requests followed by 12 image requests. Values show first sample → peak for the entire board in MiB, sampled every 100 ms. Differences are our peak minus the llama.cpp peak.

| Precision · First engine | Ours | llama.cpp | Peak difference |
| :--- | ---: | ---: | ---: |
| W8 ·  llama.cpp | 1760 → 2312 | 1156 → 2792 | −480 |
| W8 · ours | 1763 → 2365 | 1768 → 2847 | −482 |
| W4 ·  llama.cpp | 1768 → 2130 | 1779 → 2710 | −580 |
| W4 · ours | 1777 → 2170 | 1775 → 2784 | −614 |

The board peaked lower with our engine in both orders. Starting memory, interfaces and context capacity differed. Other processes contribute to board usage, so the gaps cannot be attributed to engine allocations alone. Startup and validation workloads varied across the other engines, precluding a six-way memory ranking.

**Engine buffers.** A separate 25 W test measured memory during loading and repeated requests. Peak device buffers requested by the engine, including cached buffers, fell from **621.41 to 411.30 MiB** during W4 text loading. The same process went on to test images, tool prefixes and image changes. Its full-run peak fell from 790.77 to 774.95 MiB at W4 and from 1126.89 to 1111.07 MiB at W8.

Loading and full-run peaks occurred at different stages, so the savings cannot be added. These figures exclude system, driver, library-internal and host memory. The headline throughput results use a different build.

## Next measurements

1. Expand unseen inputs and report content errors, format violations and truncation separately.
2. Interleave engine runs and vary text and images to test repeatability.
3. Compare system memory, energy per token and sustained performance at 25 W and MAXN_SUPER.

---

This repository publishes project milestones and benchmark summaries. The implementation, weights, private traces and build artifacts are excluded.
