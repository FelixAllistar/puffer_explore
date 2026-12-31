# PufferAtari (`puffer_atari`) — Engineering, Profiling & Verification Notes

Native PufferLib 5.0 C/C++ Atari 57 environment wrapping vendored `ALE` (`Farama-Foundation/Arcade-Learning-Environment`) with zero OpenCV dependency, full `PUF1` telemetry, `RND-MinGRU`, `Muon`, and `save_state`/`restore_state` hooks for `School`.

## Setup & Parity Verification
- **ROMs:** `roms/*.bin` (108 official Atari 2600 ROMs, including all 57 Atari 57 games).
- **Env files:** `ocean/atari/atari_bridge.h`, `ocean/atari/atari_bridge.cpp`, `ocean/atari/atari.h`, `config/atari.ini`.
- **Single binary for all 57 ROMs:** `ACT_SIZES {18}` + `action_mask` masking to each game's minimal action set (`minimal_actions = 1`).
- **Build:** `./build.sh atari --cpu` builds `vendor/ale/build_so/src/ale/libale.so` (LTO enabled) and `./atari`.
- **Parity test (`tests/verify_atari_parity.py`):** **8/8 ROMs PASSED BIT-EXACT** vs official `ale-py` (`raw_diffs=0`, `meta_diffs=0`, `obs84_fast_vs_stock=0` across `breakout`, `montezuma_revenge`, `pitfall`, `space_invaders`, `seaquest`, `private_eye`, `frostbite`, `hero`).

## Profiling Results (Local 4-core Intel i5-7400 @ 3.0 GHz, `frameskip=4`, `84x84x4` gray, `maxpool=1`, `sticky=0.25`, `noop_max=30`)

| Stage (`montezuma_revenge` / `breakout`, 1T) | RL SPS | Atari FPS | Time / Step | Breakdown |
|---|---:|---:|---:|---|
| Stock ALE + naive preprocess | `1,425` / `1,364` | `5,699` / `5,455` | `701 us` / `733 us` | `act_skip=276us (39%)`, `act_vis=275us (39%)`, `pal=45us (6%)`, `resize=100us (14%)` |
| **Current (3 zero-diff fixes + LTO `libale.so`)** | **`1,881` / `1,856`** | **`7,522` / `7,424`** | **`531 us` / `538 us`** | **`act_skip=194us (37%)`, `act_vis=241us (45%)`, `fused_rsz=93us (17%)`, `rst=1.5us`** |
| 4-core scaling (`32 envs`, `montezuma_revenge`) | **`5,903`** | **`23,611`** | — | Projects to **`~60K–70K RL SPS` (`240K–280K` FPS)** on a 24c @ 5.4GHz Vast 4090 box |

## Already Fixed (All Verified 100% Bit-Exact)
1. **Dynamic `TIA::fastUpdate` on discarded frames** (`vendor/ale/src/ale/environment/stella_environment.cpp` `actFastSingle`, `TIA.hxx` `setFastUpdate`):
   - Toggles ALE's built-in `updateFrameScanline<false>` (skips pixel writes while keeping identical 6502 timing & TIA hardware collision bits) on frames 0–1 of `frameskip=4` and all `noop_max` frames.
   - Eliminates `4x` wasted `processScreen()` (`134 KB` memcpy/step), `4x` wasted `processRAM()` (`512` virtual `peek()` calls/step), and audio processing.
2. **Fused vertical-first `gray_lut + maxpool + exact INTER_AREA` resize** (`ocean/atari/atari_bridge.cpp`):
   - Reads TIA's `currentFrameBuffer()` and `previousFrameBuffer()` directly in L1 cache, precomputes a 256-byte `gray_lut`, and uses exact integer `[2,2,1]/5` & `[1,2,2]/5` vertical weights for `210x160 -> 84x84` (zero OpenCV).
3. **LTO `libale.so` + reset snapshot pool** (`reset_pool_size=1`):
   - LTO allows GCC to inline hot 6502/TIA helpers across translation units (`+12%` free speedup).
   - Reset snapshot pool skips ~68 bring-up frames per episode (`rst = 1.5 us`).

## Two Bigger Speedups Still on the Table
1. **Move `gray_lut + maxpool + resize` (`93 us`, `17%` of step time) onto the GPU (or AVX2):**
   - Copying raw `210x160` palette bytes (or doing AVX2 vertical+horizontal) eliminates `93 us` from CPU step time -> **`+21%` more SPS (`~2,280 SPS` / `9,100 FPS` per core on i5-7400)**.
2. **Devirtualize `M6502` `System::peek()` / `System::poke()` hot loop (`~80%` of remaining time):**
   - Profiling revealed `act_skip` (zero pixel writes) still takes `97 us/frame` vs `120 us/frame` with pixel writes: the true bottleneck is the 6502 interpreter's ~25K/frame virtual `peek`/`poke` dispatch, not TIA rendering. Fast-pathing RAM/ROM page access directly in `System` / `M6502Low` would cut all 4 frames.

## Mandatory 3-Gate CUDA Verification Protocol (Before Any Training Run)
1. **PyTorch Autograd Parity Gate (`FP32` + `BF16`):** Compare forward outputs AND every parameter gradient (`dW`, `db`, `dx`) against a clean PyTorch reference on **signed random inputs/weights** (`max_rel_err < 1e-5`).
2. **Finite-Difference Gradient Gate:** Numerical `(f(theta+eps) - f(theta-eps)) / 2eps` check directly on the CUDA kernels (independent of PyTorch).
3. **Reference Cross-Check:** Verify exact preprocessing & architecture conventions (frame-stack order, `/255` scaling, init, ReLU/norm placement, sticky actions, `episodic_life`) against official `ale-py` and reference IMPALA/BYOL-Explore implementations.
