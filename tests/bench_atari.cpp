#include "atari_bridge.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <vector>

static void run_dump(const char* rom, int steps, int seed, const char* out_path, int fast_tia) {
    AtariConfig cfg = {};
    cfg.rom_path = rom;
    cfg.frame_skip = 4;
    cfg.maxpool = 1;
    cfg.stack_num = 4;
    cfg.img_h = 84;
    cfg.img_w = 84;
    cfg.noop_max = 0;
    cfg.episodic_life = 0;
    cfg.fire_reset = 0;
    cfg.minimal_actions = 0;
    cfg.reward_clip = 0;
    cfg.max_episode_steps = 108000;
    cfg.reset_pool_size = 0;
    cfg.fast_tia_skip = fast_tia;
    cfg.repeat_action_prob = 0.0f;
    cfg.seed = seed;

    AtariCtx* ctx = atari_create(&cfg);
    int h = 0, w = 0;
    atari_screen_dims(ctx, &h, &w);
    std::vector<uint8_t> obs(4 * 84 * 84, 0);
    std::vector<uint8_t> raw(h * w, 0);
    atari_reset(ctx, obs.data());

    FILE* fp = std::fopen(out_path, "wb");
    int hdr[4] = {steps, h, w, 84};
    std::fwrite(hdr, sizeof(int), 4, fp);

    uint32_t rng = (uint32_t)seed * 2654435761u + 1u;
    for (int t = 0; t < steps; t++) {
        rng = rng * 1664525u + 1013904223u;
        int act = (int)(rng % 18u);
        AtariStepOut out;
        atari_step(ctx, act, obs.data(), &out);
        atari_screen_gray_raw(ctx, raw.data());
        int meta[4] = {act, (int)out.raw_reward, out.terminated, out.lives};
        std::fwrite(meta, sizeof(int), 4, fp);
        std::fwrite(raw.data(), 1, raw.size(), fp);
        std::fwrite(obs.data() + 3 * 84 * 84, 1, 84 * 84, fp);
        if (out.terminated || out.truncated) {
            atari_reset(ctx, obs.data());
        }
    }
    std::fclose(fp);
    atari_destroy(ctx);
}

static void run_profile(const char* rom, int steps_per_env, int n_envs, int n_threads,
                        int reset_pool, int fast_tia) {
    std::vector<AtariCtx*> envs(n_envs, nullptr);
    std::vector<std::vector<uint8_t>> obs(n_envs, std::vector<uint8_t>(4 * 84 * 84, 0));

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < n_envs; i++) {
        AtariConfig cfg = {};
        cfg.rom_path = rom;
        cfg.frame_skip = 4;
        cfg.maxpool = 1;
        cfg.stack_num = 4;
        cfg.img_h = 84;
        cfg.img_w = 84;
        cfg.noop_max = 30;
        cfg.episodic_life = 0;
        cfg.fire_reset = 0;
        cfg.minimal_actions = 1;
        cfg.reward_clip = 0;
        cfg.max_episode_steps = 108000;
        cfg.reset_pool_size = reset_pool;
        cfg.fast_tia_skip = fast_tia;
        cfg.repeat_action_prob = 0.25f;
        cfg.seed = 42 + i;
        envs[i] = atari_create(&cfg);
        atari_reset(envs[i], obs[i].data());
        atari_set_profile(envs[i], n_envs == 1 ? 1 : 0);
    }

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < n_envs; i++) {
        uint8_t mask[18];
        atari_action_mask(envs[i], mask);
        int legal[18], n_legal = 0;
        for (int a = 0; a < 18; a++) {
            if (mask[a]) legal[n_legal++] = a;
        }
        uint32_t rng = 12345u + (uint32_t)i * 7919u;
        for (int t = 0; t < steps_per_env; t++) {
            rng = rng * 1664525u + 1013904223u;
            int act = legal[rng % (uint32_t)n_legal];
            AtariStepOut out;
            atari_step(envs[i], act, obs[i].data(), &out);
            if (out.terminated || out.truncated) {
                atari_reset(envs[i], obs[i].data());
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double total_steps = (double)steps_per_env * n_envs;
    double sps = total_steps / sec;

    if (n_envs == 1) {
        AtariProfile p;
        atari_get_profile(envs[0], &p);
        double tot = (double)(p.act_skip_ns + p.act_vis_ns + p.palette_ns
            + p.maxpool_ns + p.resize_ns + p.stack_ns + p.reset_ns);
        auto pct = [&](uint64_t x) { return tot > 0 ? 100.0 * (double)x / tot : 0.0; };
        auto us = [&](uint64_t x) { return (double)x / (1000.0 * (double)p.steps); };
        std::printf(
            "%-22s 1T: %7.0f SPS (%7.0f FPS) | %.1f us/step | "
            "act_skip=%.1fus(%.0f%%) act_vis=%.1fus(%.0f%%) pal=%.1fus(%.0f%%) "
            "mp=%.1fus(%.0f%%) rsz=%.1fus(%.0f%%) stk=%.1fus(%.0f%%) rst=%.1fus(%.0f%%, %llu rsts)\n",
            rom, sps, sps * 4.0, tot / (1000.0 * p.steps),
            us(p.act_skip_ns), pct(p.act_skip_ns),
            us(p.act_vis_ns), pct(p.act_vis_ns),
            us(p.palette_ns), pct(p.palette_ns),
            us(p.maxpool_ns), pct(p.maxpool_ns),
            us(p.resize_ns), pct(p.resize_ns),
            us(p.stack_ns), pct(p.stack_ns),
            us(p.reset_ns), pct(p.reset_ns),
            (unsigned long long)p.resets);
    } else {
        std::printf(
            "%-22s %2dT (%d envs, rpool=%d): %8.0f SPS (%8.0f FPS) in %.2fs\n",
            rom, n_threads, n_envs, reset_pool, sps, sps * 4.0, sec);
    }

    for (int i = 0; i < n_envs; i++) {
        atari_destroy(envs[i]);
    }
}

int main(int argc, char** argv) {
    if (argc >= 6 && std::strcmp(argv[1], "dump") == 0) {
        int fast_tia = argc >= 7 ? std::atoi(argv[6]) : 1;
        run_dump(argv[2], std::atoi(argv[3]), std::atoi(argv[4]), argv[5], fast_tia);
        return 0;
    }
    if (argc >= 6 && std::strcmp(argv[1], "bench") == 0) {
        int rpool = argc >= 7 ? std::atoi(argv[6]) : 1;
        int fast_tia = argc >= 8 ? std::atoi(argv[7]) : 1;
        run_profile(argv[2], std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]), rpool, fast_tia);
        return 0;
    }
    std::fprintf(stderr, "Usage:\n  %s dump <rom> <steps> <seed> <out.bin> [fast_tia]\n"
                         "  %s bench <rom> <steps_per_env> <n_envs> <n_threads> [rpool] [fast_tia]\n",
                 argv[0], argv[0]);
    return 1;
}
