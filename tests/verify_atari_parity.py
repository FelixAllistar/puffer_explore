#!/usr/bin/env python3
"""Bit-exact parity verifier: our optimized C++ ocean/atari bridge (fast_tia_skip=1) vs official ale-py."""
import os, struct, subprocess, sys
import numpy as np
from ale_py import ALEInterface, Action, LoggerMode, roms

ROMS = [
    "breakout", "montezuma_revenge", "pitfall", "space_invaders",
    "seaquest", "private_eye", "frostbite", "hero",
]
STEPS = 300
SEED = 42
BIN = "/home/felix/puffertank/puffer_atari/build/bench_atari"

def check_rom(name):
    rom_path = f"/home/felix/puffertank/puffer_atari/roms/{name}.bin"
    dump_fast = f"/tmp/atari_parity_fast_{name}.bin"
    dump_stock = f"/tmp/atari_parity_stock_{name}.bin"
    subprocess.check_call([BIN, "dump", rom_path, str(STEPS), str(SEED), dump_fast, "1"])
    subprocess.check_call([BIN, "dump", rom_path, str(STEPS), str(SEED), dump_stock, "0"])

    ALEInterface.setLoggerMode(LoggerMode.Error)
    ale = ALEInterface()
    ale.setFloat("repeat_action_probability", 0.0)
    ale.setInt("random_seed", SEED)
    ale.loadROM(roms.get_rom_path(name))
    ale.reset_game()

    raw_diffs = 0
    meta_diffs = 0
    obs84_diffs = 0

    with open(dump_fast, "rb") as ff, open(dump_stock, "rb") as fs:
        n_steps, h, w, dst = struct.unpack("4i", ff.read(16))
        hdr_s = struct.unpack("4i", fs.read(16))
        assert (n_steps, h, w, dst) == hdr_s
        for t in range(n_steps):
            act, c_rew, c_term, c_lives = struct.unpack("4i", ff.read(16))
            c_raw = np.frombuffer(ff.read(h * w), dtype=np.uint8).reshape(h, w)
            c_obs = np.frombuffer(ff.read(dst * dst), dtype=np.uint8).reshape(dst, dst)

            s_meta = struct.unpack("4i", fs.read(16))
            s_raw = np.frombuffer(fs.read(h * w), dtype=np.uint8).reshape(h, w)
            s_obs = np.frombuffer(fs.read(dst * dst), dtype=np.uint8).reshape(dst, dst)

            py_rew = 0
            for skip_id in (4, 3, 2, 1):
                py_rew += int(ale.act(Action(act)))
                if ale.game_over():
                    break

            py_raw = ale.getScreenGrayscale()
            py_term = int(ale.game_over())
            py_lives = int(ale.lives())

            if c_rew != py_rew or c_term != py_term or c_lives != py_lives:
                meta_diffs += 1
            if not np.array_equal(c_raw, py_raw):
                raw_diffs += 1
            if not np.array_equal(c_obs, s_obs):
                obs84_diffs += 1
            if py_term:
                ale.reset_game()

    os.remove(dump_fast)
    os.remove(dump_stock)
    ok = (raw_diffs == 0 and meta_diffs == 0 and obs84_diffs == 0)
    status = "PASS (BIT-EXACT)" if ok else "FAIL"
    print(f"  {name:<20} {h}x{w} | {STEPS} steps | raw_diffs={raw_diffs} meta_diffs={meta_diffs} obs84_fast_vs_stock={obs84_diffs} -> {status}")
    return ok

def main():
    ok = True
    for r in ROMS:
        ok &= check_rom(r)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
