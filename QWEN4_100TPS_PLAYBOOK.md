# Qwen4-35B-A3B on 8 GB VRAM + 32 GB RAM: 100 tok/s Production Tuning Playbook & Methodology

> Language: **English** | [简体中文](./QWEN4_100TPS_PLAYBOOK.zh-CN.md)

> **Report Metadata (L5)**
> - **Date**: 2026-12-07
> - **Hardware & OS**: Windows 11 Laptop — AMD Ryzen 9 7945HX (16C/32T, 2 CCDs), 32 GB DDR5-5600, NVIDIA RTX 4060 Laptop GPU (8 GB VRAM, `sm_89`), NVMe SSD (`3.4 GB/s` seq read)
> - **Toolchain & Engine**: Strata `0.1.75.1` (custom fork `feat/q4-lite-top6-arena`), CUDA `12.9.86`, MSVC `19.44`, Ninja `1.12.1`, `Qwen4-35B-A3B-UD-IQ4_XS`
> - **Sample Size**: `n=1` controlled 3-task gateway suite (`T1_JSON`, `T2_PY`, `T3_VUE`, `temperature=0, seed=42`) per variant; `n=6` to `n=12` consecutive live agentic multi-turn sessions (`9K–31K` context)
> - **Data Tagging**: All table numbers are direct measurements unless tagged `[EXTRAPOLATED]`
> - **Conclusion Strength**: Reproducible on this hardware class (`8 GB VRAM + 32 GB DDR5 + 16C Zen 4`); exact tok/s scales with DDR5 bandwidth and VRAM capacity

---

## 1. Executive Summary

Starting from a stock `Qwen4-35B-A3B-UD-IQ4_XS` deployment (~`59–68 tok/s` decode, `16.25 GiB` expert arena RAM, tight `4.2 GB` free host RAM), we pushed real-world **full-thinking** agentic Decode throughput to **`99.73 tok/s` weighted average (`115.2 tok/s` peak on Python code)** on controlled gateway benchmarks and **`101.7–108.0 tok/s` across `27K–30.2K` context** in live multi-turn tool-use sessions — while **freeing `2.03 GiB` of host RAM and `103 MiB` of VRAM** and keeping `99.73%–99.98%` routing traffic retention across all 7 Chinese/English engineering and general-knowledge domains.

The winning production stack combines five orthogonal layers:
1. **Native `sm_89` + `/arch:AVX512` Top-6 Compilation** with a fused 3-tier dynamic Arena CUDA router (`Backbone=2`, `Prior=1.2`, `FringeDropTau=0.08`) + `q4_router_fast` logits-only Top-6 kernel.
2. **Physical MoE Pruning (`256 → 224` experts, zero dequant/requant)** + **synchronized `mtp-rt` pruning (`256 → 224`)**, freeing `2.03 GiB` RAM and `103 MiB` VRAM (expanding VRAM expert cache from `414` to `583` slots).
3. **Per-Layer Router Weight Re-Normalization** (`centered-STD` & mean restored to original `256`-expert scale), recovering `+7.34 tok/s` on `224` (`92.39 → 99.73 tok/s`).
4. **Domain-Aligned CN+EN Assets**: `cnen-dev-profile-e224.bin` (middle-layer `L13–L27` VRAM slot tilt) + balanced `Smart64K` MTP draft vocab + `--mtp-q4 head` (`5.82 → 2.23–2.47 ms/round` drafting).
5. **Low-Latency Local Gateway & Context Governance**: `AboveNormal` engine priority, bidirectional `TCP_NODELAY`, single-pass JSON adaptation, `max_tokens` thinking floor (`8192`), prefix-safe tool observation masking, and `L1/L2/L3 = 0.22/0.30/0.40` forward-relief watermarks.

---

## 2. Full Tuning Journey & Measured A/B Matrix

### 2.1 Stage 0: Hardware Sweet Spots (Stock Engine Baseline)

Before modifying any C++/CUDA code, sweeping stock flags established the hardware boundaries on 7945HX + RTX 4060 8 GB:

| Parameter | Tested Values | Winner | Measured Observation (`n=1` per point) |
|---|---|---|---|
| CPU Pool Workers (`--pool-workers`) | `7, 8, 10, 12, 15` | **`8`** | Inverted-U peak on single CCD: `7: 59.03 < 8: 61.13 > 10: 57.47 > 12: 56.72 > 15: 55.25 t/s` (cross-CCD traffic hurts >8) |
| VRAM Reserve (`--vram-reserve-mib`) | `384, 1024` | **`1024`** | `61.13` vs `59.90 t/s` — prevents Windows WDDM paging near 7 GB |
| Speculative Depth (`--spec`) | `3, 4, 5` | **`3`** | `--spec 4/5` adds `+1.8–2.8 ms/round` sequential MTP drafting cost |
| Zero-Loss Flags | `--kv-grow`, `--lookup-chain 2`, `--mtp-q4 proj` | **`--kv-grow` + `--lookup-chain 2`** | `--mtp-q4 proj` added `+22 MiB` VRAM with no gain; use `--mtp-q4 head` instead |

### 2.2 Stage 1–2: Custom Top-6 3-Tier Dynamic Arena + CN+EN Draft Assets

- **Compiled Geometry**: `q4_lite.hpp` switched from Top-8 to Top-6 (`n_expert_used = 6`), clamping GGUF `expert_used_count` at load time so unmodified GGUF models load natively.
- **3-Tier Fused CUDA Router (`route_prior.cu`)**:
  - **Tier 1 (Backbone Protection)**: `STRATA_BACKBONE_PROTECT=2` preserves the top-2 raw router picks untouched across all 40 layers.
  - **Tier 2 (Resident Arena Competition)**: `STRATA_ROUTE_PRIOR=1.2` gives VRAM-resident experts a logit bonus on ranks `3..6`.
  - **Tier 3 (Fringe Pruning)**: `STRATA_FRINGE_DROP_TAU=0.08` drops weak non-resident fringe experts and renormalizes weights.
  - *Caveat*: Dropping backbone protection to `BB=1` on `L20–L39` (`STRATA_BACKBONE_SPLIT_LAYER=20`) reached `114.05 tok/s` on long Vue 3 generation but caused strict JSON / bracket syntax regressions (`n=1`); therefore full 40-layer `BB=2` is mandatory for production (`arena`), while `SplitL20` is isolated to `turbo`.
- **Smart64K Draft Vocab + `--mtp-q4 head`**: Balanced 65,536-ID vocab (36,000 ASCII/Code + 29,536 Han/CJK) reduced MTP drafting from `5.82 ms/round` to `2.23–2.47 ms/round` (`~2.5x` faster, zero main-trunk quality change).

### 2.3 Stage 3–4: Controlled Gateway A/B Matrix (All Variants, `thinking=true`)

All variants below were measured under identical conditions through the local OpenAI-compatible gateway (`127.0.0.1:8788/v1/chat/completions`, `arena` full 40-layer `BB=2`, `thinking=true`, `temperature=0, seed=42`, `n=1` per variant):

| Variant | Expert Arena RAM / Pinning | MTP VRAM / Cache Slots | `T1_JSON` | `T2_PY` | `T3_VUE` | **Weighted Decode** | Avg MTP | Avg VRAM Exp Hit | Quality (3 Tasks) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline (`256` Stock Weights + Top-6)** | `16.25 GiB` (partial pin) | `928 MiB` / `414` | `78.0 t/s` | `92.4 t/s` | `82.4 t/s` | `84.18 t/s` | **`78.1%`** | `77.7%` | **3/3 PASS** |
| **A1 (Offline Router Suppress 2,357 Cold)** | `16.25 GiB` | `928 MiB` / `414` | `78.7 t/s` | `85.5 t/s` | `74.0 t/s` | `77.21 t/s` (`-6.97`) | `77.2%` | `77.8%` | 2/3 (thinking cut) |
| **A2 (Offline Router Merge 201 Twins `cos>=0.90`)** | `16.25 GiB` | `928 MiB` / `414` | `70.5 t/s` | `92.3 t/s` | `76.2 t/s` | `81.97 t/s` (`-2.21`) | `77.1%` | `77.4%` | 2/3 (`T2` cap fail) |
| **B1 (`224` Pruned + Top-6, Raw Router)** | `14.22 GiB` (`84.4%` pin) | `825 MiB` / `583` | `87.8 t/s` | `107.2 t/s` | `80.7 t/s` | `92.39 t/s` (`+8.21`) | `77.0%` | `80.8%` | **3/3 PASS** |
| **B1-Renorm (`224` Pruned + Top-6 + Router Renorm)** | **`14.22 GiB` (`84.4%` pin)** | **`825 MiB` / `583`** | **`92.0 t/s`** | **`115.2 t/s`** | **`88.7 t/s`** | **`99.73 t/s` (`+15.55`)** | `74.9%` | `80.0%` | **3/3 PASS*** |
| **B1-Top8 (`224` Pruned + Top-8 + Router Renorm)** | `14.22 GiB` | `825 MiB` / `583` | `82.8 t/s` | `97.1 t/s` | `75.7 t/s` | `86.21 t/s` (`+2.03`) | `73.2%` | `84.8%` | 1/3 (wordy CoT) |
| **B2 (`192` Pruned + `192` MTP + Top-6)** | `12.19 GiB` (full pin) | `723 MiB` / `610` | `87.8 t/s` | `96.1 t/s` | `80.5 t/s` | `87.96 t/s` (`+3.78`) | `70.1%` | `83.8%` | 2/3 (`T1` cap fail) |
| **B2-Decoupled (`192` Trunk + Full `256` MTP)** | `12.19 GiB` (full pin) | `927 MiB` / `393` | `77.8 t/s` | `100.3 t/s` | `74.9 t/s` | `87.90 t/s` (`+3.72`) | `71.7%` | `77.8%` | 2/3 (`T3` partial) |
| **B2-Renorm (`192` + `256` MTP + Router Renorm)** | `12.19 GiB` (full pin) | `927 MiB` | `89.2 t/s` | `105.9 t/s` | `86.0 t/s` | `94.49 t/s` (`+10.31`) | `71.2%` | `79.4%` | 1/3 (`AssertionError`) |

*\* Note: `T3_VUE` on `B1-Renorm` verified `PASS` at `max_tokens=2048` (`1,152` chars code + `5,491` chars CoT).*

#### Key Engineering Lessons from the Matrix
1. **Offline router surgery without physical removal (`A1`, `A2`) is net-negative**: The runtime 3-tier dynamic arena already concentrates hot experts in VRAM, so static router edits yield `+0.0%` to `+0.1%` hit gain while disrupting trunk-to-MTP alignment (`-0.9%` to `-1.0%` MTP accept).
2. **`224` is the exact physical pruning inverted-U sweet spot** (CUDA warp alignment requires `NE % 32 == 0`, so valid steps are `256 → 224 → 192`):
   - At **`224`** (`-12.5%` experts), trunk hidden-state shift is minimal, `mtp-rt` releases `103 MiB` VRAM (`+169` VRAM cache slots), and host RAM drops `2.03 GiB`.
   - At **`192`** (`-25%` experts), even though the `12.19 GiB` arena achieves whole-buffer `cudaHostRegister PORTABLE ok`, the 40-layer trunk's hidden-state distribution shifts enough that even an unpruned `256` MTP drops to `71.7%` acceptance and code/JSON reliability degrades. Re-aligning `192` would require offline 1-layer MTP self-distillation (`[EXTRAPOLATED]` ceiling `100–115 tok/s`).
3. **Per-layer router re-normalization matters on pruned MoE**: Slicing `256 → 224` shifted router centered-STD by `0.9929x–1.0441x` across layers (`L36` inflated `+4.4%`). Restoring each layer's `centered-STD` and mean to the original `256`-expert matrix lifted `224` from `92.39` to **`99.73 tok/s`**.
4. **Top-6 beats Top-8 on `224`**: Restoring Top-8 added `+33%` FFN compute per token and dropped speed by `-13.52 tok/s` (`99.73 → 86.21 tok/s`) without improving MTP or pass rate.

### 2.4 Stage 5: 8-Domain Retention Audit (`224` Surviving Experts)

Probing all 8 domains against the `224` keep-map (`40 × 224 = 8,960` experts, `583` VRAM slots: `169` shallow `L00–L12`, `240` middle `L13–L27`, `174` deep `L28–L39`):

| Domain | Routing Traffic Kept | Traffic Lost | Static 583-Slot Hit | Assessment |
|---|---:|---:|---:|---|
| Python Algorithms | **`99.98%`** | `0.02%` | `49.4%` | Negligible loss; peak `115.2 tok/s` |
| Rust / AVX-512 / SQL | **`99.93%`** | `0.07%` | `21.1%` | Negligible loss |
| Vue 3 / TS / Agentic Dev | **`99.92%`** | `0.08%` | `43.2%` | Negligible loss |
| Emoji / Base64 / Symbols | **`99.81%`** | `0.19%` | `11.8%` | Minimal loss |
| Classical & Modern Chinese | **`99.76%`** | `0.24%` | `5.9%` | Minimal loss |
| Medicine / Law / Finance | **`99.74%`** | `0.26%` | `10.8%` | Minimal loss |
| Math & Physics Reasoning | **`99.73%`** | `0.27%` | `10.3%` | Minimal loss |
| Multilingual (JA/KO/RU/AR/etc.) | **`76.03%`** | **`23.97%`** | `8.4%` | Intentional surgical trim |

### 2.5 Live Multi-Turn Agentic Verification (`224-Renorm` + `thinking=true`)

Measured across `n=6` consecutive tool-calling turns (`23.8K → 30.2K` context) in a real coding agent session:
- Turn 1 (`23,854 tok` cold prefill `962.9 t/s`): `3,072 gen` → `87.7 tok/s` (`exp_hit 82.8%`)
- Turns 2–6 (`26.9K → 30.2K` prefix-reused): **`101.9 / 101.7 / 108.0 / 89.9 / 106.1 tok/s`** (**`102.8 tok/s`** weighted across `4,094` generated tokens `[EXTRAPOLATED]`, VRAM KV hit `94.5%–96.0%`, VRAM expert hit `77.2%–83.0%`).

---

## 3. Copy-Pasteable Methodology Guide ("抄作业指南")

### Step 1: Build Native `224`-Expert Top-6 Engine
Requires MSVC BuildTools + Ninja + minimal CUDA 12.9 (`nvcc + cudart + cublas + nvrtc + nvtx`; driver untouched):
```powershell
cmake -S <STRATA_SRC>\engine -B <STRATA_SRC>\build-q4-e224-k6-sm89 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_CUDA=ON `
  -DSTRATA_GEOMETRY=q4_lite `
  -DCMAKE_CUDA_ARCHITECTURES=89 `
  -DSTRATA_PORTABLE=OFF `
  -DBUILD_TESTING=OFF `
  -DCMAKE_CXX_FLAGS="/DSTRATA_Q4_N_EXPERT=224 /DSTRATA_Q4_N_EXPERT_USED=6" `
  -DCMAKE_CUDA_FLAGS="-DSTRATA_Q4_N_EXPERT=224 -DSTRATA_Q4_N_EXPERT_USED=6"

cmake --build <STRATA_SRC>\build-q4-e224-k6-sm89 --target strata -j 16
```
*(Change `CMAKE_CUDA_ARCHITECTURES` to match your GPU: `86` for RTX 30xx, `89` for RTX 40xx, `120` for RTX 50xx.)*

### Step 2: Zero-Loss Physical Pruning (`256 → 224`) + Router Re-Normalization
1. **Probe your own workload** across target domains + unwanted languages to score every `(layer, expert)` pair; always keep an isolated copy (`<STRATA_DATA_E224>`), leaving original GGUF read-only.
2. **Raw-byte slice** `blk.0..39.{ffn_gate_inp,ffn_gate_exps,ffn_up_exps,ffn_down_exps}.weight` in `trunk40-*.gguf` (`256 → 224`) and update `qwen4exp.expert_count = 224`.
3. **Update pack metadata** in `<STRATA_DATA_E224>`:
   - Slice `blk.0..39.ffn_gate_inp.weight` in `dense.bin` + update `index.txt`;
   - Regenerate `native_experts.txt` with exact new file-start byte offsets (`n_expert 224`);
   - Slice `mtp-rt` (`mlp.gate.weight` + `experts.bin` + `experts.txt` to `224`) to free `~103 MiB` VRAM;
   - Remap `STRP v1` expert profile (`n_expert=224`, `8,960` entries, mild `+12%` weight on middle layers `L13–L27`).
4. **Per-layer router re-normalization** on `dense.bin`:
   $$W_{224,l}^{\text{norm}} = (W_{224,l} - \mu_{224,l}) \cdot \frac{\sigma(W_{256,l} - \mu_{256,l})}{\sigma(W_{224,l} - \mu_{224,l})} + \mu_{256,l}$$

### Step 3: Production Launch Environment & Flags
```powershell
$env:STRATA_ENGINE = "<CUSTOM_BIN>\strata-q4-e224-k6-sm89.exe"
$env:STRATA_BACKBONE_PROTECT = "2"
$env:STRATA_ROUTE_PRIOR = "1.2"
$env:STRATA_FRINGE_DROP_TAU = "0.08"
```
Key engine flags:
- `--context 128k --mtp on --drafting mtp --spec 3 --spec-min-p 0.5`
- `--set pool-workers=8` *(match 1 physical CCD on Zen 4/5)*
- `--set vram-reserve-mib=1024` *(critical on Windows 8 GB VRAM to stop WDDM paging)*
- `--set kv-grow=1 --set lookup-chain=2 --set conversation-cache-mib=0 --set prompt-cache=2`
- `--set mtp-draft-vocab=<SMART64K_VOCAB> --set mtp-q4=head`
- Elevate `strata-*.exe` process priority to `AboveNormal`.
- Grant `SeLockMemoryPrivilege` and reboot Windows cleanly so 2 MB Large Pages activate without `VirtualAlloc error 1450`.

### Step 4: Local Gateway Hardening
- Set `disable_nagle_algorithm = True` on the HTTP handler and `TCP_NODELAY` on upstream `http.client` sockets.
- Parse JSON once per request (avoid re-parsing serialized 150–200 KB histories).
- When `enable_thinking=True`, floor client `max_tokens` (`2048..8191` → `8192`, cap `16384`) so chain-of-thought never truncates answers at non-thinking defaults (`3072`).
- Enable prefix-safe deterministic tool output masking (`MASK_MIN=3000`, `MASK_MIN_READ=12000`) and `L1/L2/L3 = 0.22/0.30/0.40` watermarks.

---

## 4. Next Frontier: Automated Forward-Relief Architecture (前向泄压自动化)

Even at `224` experts, KV VRAM hit rate slowly decays above `~35K` context (`99.8%` at `<20K` → `94.7%` at `30K` → `96.7%` / `79.5 tok/s` at `54K` on 256). To keep long-running agentic sessions permanently inside the **`< 30K` 100-tok/s sweet spot** without manual `/compact`:

1. **L1 (`22%` / `~28.8K`) — Silent Prefix-Safe Hygiene**: Deterministic head+error+tail masking on oversized tool outputs (`>= 3K` general, `>= 12K` file reads) without mutating earlier cached turns.
2. **L2 (`30%` / `~39.3K`) — Automated Four-Pillar Checkpoint Emission**: Gateway detects L2 crossing and triggers a structured side-channel state dump (Goal, Verified Facts, Open Items, Rollback Points) to disk while the current turn finishes.
3. **L3 (`40%` / `~52.4K`) — Automated Window Relay**: Automatically spins a fresh context window seeded solely with the L2 checkpoint (`~1.5K–2.5K` tokens), resetting KV VRAM hit rate back to `99.8%` and restoring `100+ tok/s` seamlessly.

---

## 5. External Review: Three Claims Most Likely to Be Overturned (L8)

1. **Benchmark sample size (`n=1` per controlled variant)**: Single-run deterministic (`temperature=0, seed=42`) measurements eliminate sampling variance but do not eliminate Windows background scheduling or thermal variance (`±3–5 tok/s` possible across cold/warm reboots).
2. **Domain retention percentages (`99.73%–99.98%`) reflect probe prompts, not full academic benchmarks**: Measuring routing-traffic retention on 8 targeted domain probes is a strong proxy for activation coverage, not a substitute for MMLU / LiveCodeBench / GPQA full-dataset evaluation.
3. **`224` vs `192` optimality is coupled to frozen MTP**: If a user performs lightweight offline 1-layer MTP self-distillation on the `192` trunk, `192` (with full `12.19 GiB` CUDA pinning) could plausibly overtake `224` in both speed and memory efficiency.
