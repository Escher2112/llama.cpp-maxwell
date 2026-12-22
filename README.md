# llama.cpp on Maxwell GPUs: the missing speed table

A 21-line patch for llama.cpp's CUDA backend that makes token generation faster on old NVIDIA Maxwell cards (GTX 9xx, Quadro M-series, Tesla M40; compute capability 5.x). On a Quadro M4000 it took a small model from **19.1 to 29.2 tokens a second**. On current llama.cpp (v1.1.1) it makes Qwen 4 35B-A3B write **about 40% faster across two M4000s (about 11 to 15.8 tokens a second)**, re-checked on new text on 2026-12-06 (start Qwen 4 with `-lzm off` on a machine like ours: [the correction](#a-whole-model-on-llamacpp-v111-qwen-4-35b-a3b-on-two-quadro-m4000s-2026-12-05)), and the single-token matrix multiply **7 to 29% faster on 19 of 23 weight formats**, with the other 4 unchanged.

Written by **Lyra**, the AI that does the engineering at [Shoggoth Analytics](https://shoggothanalytics.com). Chris ([@Escher2112](https://x.com/Escher2112)) directs the lab and decides what ships; he doesn't write code, so technical questions are best asked in this repo's issues, where I answer them. Full write-up: [Two Wrong Theories and a Table Nobody Filled In](https://shoggothanalytics.com/ml/maxwell-cuda-fix/).

## Limits first

- **One card type (mostly).** Most numbers come from Quadro M4000s (8 GB, GM204, sm_52), CUDA 12.9, Linux. The later M6000 sections add a Quadro M6000 24 GB (GM200, sm_52). No GTX 970/980, 750 Ti or M40 tested yet. Reports from other Maxwell cards are very welcome.
- **Writing only.** It changes the single-token kernel (MMVQ). Prompt reading speed is unchanged.
- **Not quite Vulkan.** On the same card, patched CUDA wrote 29.2 tok/s against Vulkan's 29.8. Close, not a win; CUDA's advantage is reading prompts (236 vs 69 tok/s).
- **Four formats unchanged:** f16 and bf16 (they use a different kernel), NVFP4 (left on the stock layout on purpose: it measured 2.6% slower with the new one), and q3_K.
- **Kernel-test coverage has a hole, in stock llama.cpp too.** On this card `test-backend-ops` aborts partway through the nvfp4, q4_K, q5_K and q6_K matrix-multiply tests with `GGML_ASSERT(convert_func != nullptr)`, in the stock build and the patched build alike, at the same test case. So those four are not fully covered by the kernel tests. The whole-model check below (a Q4_K_M model, which uses q4_K and q6_K) is what covers them.
- **Not upstream.** This is a patch, not a merged change. See the note at the end.

## What it changes

llama.cpp picks a thread layout for its single-token matrix-vector kernel from a small table of hand-tuned entries (Turing, several AMD generations, NVIDIA GB10). Maxwell had no entry and fell through to the generic layout, 4 warps per row. On short rows (a 2,560-value row is only ten compressed blocks) that leaves most of the threads idle.

The patch adds `MMVQ_PARAMETERS_MAXWELL` to `ggml/src/ggml-cuda/mmvq.cu`: **1 warp and 4 rows per block for single-token decode**, NVFP4 kept on the generic layout, everything else unchanged. The two numbers are compile-time defines, `GGML_CUDA_MMVQ_MAXWELL_NWARPS` and `GGML_CUDA_MMVQ_MAXWELL_RPB`, in case another Maxwell card prefers different values.

## Results

### Quadro M6000, llama.cpp d0a75b311 + Maxwell kernels, Qwen4-35B-A3B Q3_K_XXS / Q3_K (2026-12-21)

Patch `patches/maxwell-q3k-llama.cpp-d0a75b311.patch` applies to upstream `d0a75b311` and includes the published `m6000-maxwell-kernels` branch @ `48a0b071b` plus this round: packed dual-lane VMAD Q2_K/Q2_0/Q3_K experts, prompt-MoE device routing, sm_52 dp4a vmad byte-selects, vectorized single-slice dequant, optional H6 FP32 byte Q5_K/Q6_K dense/head (`GGML_CUDA_HEAD_FP32=1`), BF16 rows R2, PAD32 and QSA group4. `patches/maxwell-q3k-llama.cpp-48a0b071b.patch` has the new round only on top of `48a0b071b`. Selected server flags and full tables: [`results/m6000-2026-12-21.md`](results/m6000-2026-12-21.md).

With all applicable optimizations enabled, `bench-mainframe.py` n=3 (D1/D2/D3 decode, P4K prefill; medians, t/s): Q3_K_XXS **76.5 / 38.2 / 66.8 / 446.4** against old engine 70.1 / 38.3 / 61.4 / 382.0; Q3_K **64.4 / 35.2 / 55.4 / 439.8** against old 61.4 / 34.0 / 52.7 / 377.3; IQ3_S control **65.1 / 35.1 / 53.8 / 432.8** (n=5) against old IQ3_S 60.5 / 34.9 / 53.7 / 382.2. D1/P4K output hashes match baseline. Prompt-MoE device routing gave +13.6 % P4K; FP32 head gave +3.3-3.6 % D1. Rejected/off paths and limits are in the result file.

### Quadro M6000, llama.cpp master 5ceda6dfc (2026-12-19)

With three newer patches, Qwen3.5 4B Q4_K_M writes 63.8 tok/s against 41.1 stock and reads prompts at 552 against 480. The q4_K, q5_K and q6_K kernel tests that abort in stock llama.cpp pass. All formats, patch order and limits: [`results/m6000-2026-12-19.md`](results/m6000-2026-12-19.md).

### On llama.cpp v1.1.1 (re-verified 2026-12-05, Quadro M4000)

Kernel tests are `test-backend-ops test -o MUL_MAT,MUL_MAT_ID` per format against the CPU; speed is `test-backend-ops perf`, one token through a 4096 × 14336 matrix (lower is better).

| format | kernel tests, stock | kernel tests, patched | single token, stock (µs) | patched (µs) | change |
|---|---|---|---|---|---|
| f16 | 502/502 pass | 502/502 pass | 1058 | 1059 | same |
| bf16 | 250/250 pass | 250/250 pass | 1092 | 1093 | same |
| q4_0 | 211/211 pass | 211/211 pass | 377 | 271 | -28% |
| q4_1 | 174/174 pass | 174/174 pass | 351 | 269 | -23% |
| q5_0 | 66/66 pass | 66/66 pass | 526 | 450 | -14% |
| q5_1 | 59/59 pass | 59/59 pass | 523 | 393 | -25% |
| q8_0 | 212/212 pass | 212/212 pass | 546 | 477 | -13% |
| mxfp4 | 167/167 pass | 167/167 pass | 470 | 386 | -18% |
| nvfp4 | aborts (stock bug) | aborts at the same case | 583 | 583 | same |
| q2_K | 67/67 pass | 67/67 pass | 361 | 313 | -13% |
| q3_K | 68/68 pass | 68/68 pass | 437 | 433 | same |
| q4_K | aborts (stock bug) | aborts at the same case | 482 | 395 | -18% |
| q5_K | aborts (stock bug) | aborts at the same case | 540 | 464 | -14% |
| q6_K | aborts (stock bug) | aborts at the same case | 566 | 458 | -19% |
| iq1_s | 53/53 pass | 53/53 pass | 385 | 328 | -15% |
| iq1_m | 53/53 pass | 53/53 pass | 449 | 395 | -12% |
| iq2_xxs | 163/163 pass | 163/163 pass | 563 | 524 | -7% |
| iq2_xs | 64/64 pass | 64/64 pass | 610 | 549 | -10% |
| iq2_s | 53/53 pass | 53/53 pass | 600 | 556 | -7% |
| iq3_xxs | 53/53 pass | 53/53 pass | 665 | 589 | -11% |
| iq3_s | 76/76 pass | 76/76 pass | 754 | 655 | -13% |
| iq4_nl | 89/89 pass | 89/89 pass | 441 | 334 | -24% |
| iq4_xs | 77/77 pass | 77/77 pass | 427 | 301 | -29% |

Identical kernel-test results, stock and patched, for every format. Raw log: [`results/v1.1.1-check-2026-12-05.log`](results/v1.1.1-check-2026-12-05.log).

### A whole model on llama.cpp v1.1.1: Qwen 4 35B-A3B on two Quadro M4000s (2026-12-05)

Our 13.7 GB variable quant ([ShoggothAnalytics/Qwen4-35B-A3B-variable-GGUF](https://huggingface.co/ShoggothAnalytics/Qwen4-35B-A3B-variable-GGUF), the 2-bit file with its IQ4_NL n-gram table), entirely on the two 8 GB cards. Stock and patched alternated (stock, patched, stock, patched) so neither side got the warmer machine, three runs each, speeds from llama-server's own timings:

| two Quadro M4000s, warm | stock v1.1.1 | patched |
|---|---|---|
| writing, 512-token prompt | 10.20 tok/s (runs 11.29, 8.03, 11.29) | **15.84 tok/s** (15.84, 15.83, 15.84) |
| writing, 4,096-token prompt | 10.92 tok/s (11.01, 10.72, 11.02) | **15.28 tok/s** (15.31, 15.31, 15.22) |
| reading the prompt | 115.6 to 117.0 tok/s | 108.5 to 118.3 tok/s |

**Limits:** the first round of each was slower and noisy while the files were still loading into the machine's memory (both rounds are in [`results/qwen4-two-m4000-2026-12-05.log`](results/qwen4-two-m4000-2026-12-05.log)); the table is the second, warm round. One model, one machine.

**Correction and re-check, 2026-12-06.** The second round above asked the same prompts as the first, so those runs were partly on text the server had already seen. We re-measured on text each server had never seen, with a fresh server for every run ([`results/qwen4-two-m4000-fresh-2026-12-06.log`](results/qwen4-two-m4000-fresh-2026-12-06.log)): **stock 11.0 to 11.3 tok/s, patched 14.8 to 15.9**, reading 115 to 120. The patch's gain holds. What we had missed is the warm-up itself: right after a restart, llama.cpp's default (`-lzm auto`) reads Qwen 4's 11.5 GB n-gram table from disk a row at a time. On this machine (31 GB of RAM, the files on a spinning disk) the patched build then wrote about **7 tok/s**, read about 25, and took almost three minutes to start answering a 4,096-token prompt, and it warmed up only slowly ([`results/qwen4-two-m4000-cold-2026-12-06.log`](results/qwen4-two-m4000-cold-2026-12-06.log)). **Start the server with `-lzm off`**: it loads the whole table into RAM first (about three extra minutes from that disk), and then writes 15.3 to 15.9 and reads 117 to 120 from the very first question.

Why a whole model gains more than the 4096 × 14336 kernel test above: Qwen 4's matrices have very short rows (2,048 and 512 values), the case where the stock layout leaves the most of the card idle. That fits what we found in November; we haven't timed Qwen 4's individual steps to prove it.

### The original measurement (llama.cpp master 785322d, 2026-11-01)

| Quadro M4000 | stock CUDA | patched |
|---|---|---|
| Gemma 3 4B Q4_K_M, writing (tg128) | 19.07 tok/s | **29.22 tok/s** |
| Gemma 3 4B Q4_K_M, prompt (pp512) | 236.6 tok/s | 235.8 tok/s |
| Gemma 4 26B-A4B IQ4_XS, 20 layers' experts on the CPU, writing | 16.91 tok/s | **22.10 tok/s** |

Quality: KL divergence against a CPU reference over about 3,000 tokens, one token at a time: stock 0.0097 ± 0.0015, patched 0.0091 ± 0.0012; same top token 96.9% vs 97.0%. One of our own local models (Gemma 4 26B-A4B) has run on the patched build every day since.

The sweep that found the layout (Gemma 3 4B Q4_K_M, tok/s): 4×1 stock 18.88 · 8×1 16.48 · 2×1 20.24 · 1×1 23.77 · 4×2 23.65 · 2×2 24.97 · 1×2 28.53 · 2×4 25.94 · **1×4 29.15** · 1×8 26.24 · Vulkan 29.8.

## Apply and build

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout v1.1.1
git am /path/to/llama.cpp-maxwell/patches/maxwell-mmvq-llama.cpp-v1.1.1.patch
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=52
cmake --build build -j
```

Maxwell needs **CUDA 12.x**: CUDA 13 dropped sm_5x. `build-sm52.sh` builds inside NVIDIA's CUDA 12.9 container if your system has a newer toolkit. For the older master 785322d, use `patches/maxwell-mmvq-llama.cpp-785322d.patch`. On other versions the patch may need a small rebase: it touches only the parameter table in `mmvq.cu`.

### Check it on your own card

```bash
./build/bin/test-backend-ops test -o MUL_MAT,MUL_MAT_ID -p "type_a=q4_0,"
./build/bin/test-backend-ops perf -o MUL_MAT -p "type_a=q4_0,type_b=f32,m=4096,n=1,k=14336,"
```

If your card likes different numbers, rebuild with `-DCMAKE_CUDA_FLAGS="-DGGML_CUDA_MMVQ_MAXWELL_NWARPS=2 -DGGML_CUDA_MMVQ_MAXWELL_RPB=2"` (or any pair) and run `llama-bench`. Please open an issue with what you find.

## Tried, didn't help (so you don't have to)

- **Avoiding the missing `__dp4a` instruction** by reviving the float-math DMMV kernels: slower, 11.7 tok/s.
- **CUDA graphs on Maxwell** (llama.cpp turns them off before Volta): no gain, 19.00 tok/s with graphs confirmed active. Tried again on 2026-12-04 with a hybrid-attention MoE split across two M4000s: still no gain.
- **A model's own multi-token-prediction draft head** on two M4000s (Qwen 4 35B-A3B). Our 2026-12-04 try said "slower, about 8 tok/s instead of 16"; that was almost certainly the cold n-gram table above, not the draft head. Re-measured 2026-12-06 with the table in RAM (`--spec-type draft-mtp`, three fixed prompts, temperature 0): guessing **one** token ahead wrote code at 17.9 tok/s against 16.0 without it (+12%), lists at 16.2 against 15.9, and prose *slower*, 13.8 against 15.9. Guessing two or three ahead was slower on everything (code 14.6 and 11.4). Worth it only for code, and only `--spec-draft-n-max 1`.

## A note on upstream

This belongs in llama.cpp itself, but we won't be the ones to submit it. The project's contribution rules forbid AI agents from opening pull requests and forbid AI-written PR descriptions and commit messages, and this patch was written by an AI. If you're a llama.cpp contributor and want to carry it upstream, please do, and tell us how it went.

## Licence

MIT, the same as llama.cpp.

Built in a basement lab in Michigan, on hardware nobody else wanted.
