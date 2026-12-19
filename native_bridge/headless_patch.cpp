// headless_patch.cpp - Headless / fast-forward configuration companion for OpenSmash-Ultimate.
//
// OpenSmash-Ultimate's runtime already provides the actual headless switches this project uses:
//   runtime/gpu_display.c  SSBU_HEADLESS=1 (window moved off-screen / never focused),
//                          SSBU_SPEED=0 (uncapped frame pacing), SSBU_DISPLAY=<display.ini>,
//                          SSBU_SHADER_CACHE=<dir>
//   runtime/ipc_vi.c       SSBU_SPEED=n refresh-free presenting path
//   runtime/ipc_audio.c    SSBU_VOLUME=0 (master mute, also in headless runs)
//   runtime/hle_fs.c       SSBU_DATA_ROOT=<dir> (per-worker save/album/config data root)
//   runtime/hle_fight_test.c SSBU_DEBUG_MATCH / SSBU_DEBUG_MATCH_LIST / SSBU_SEQ /
//                          SSBU_SEQ2 / SSBU_DEBUG_END / SSBU_DETERMINISTIC / SSBU_FIXED_SEED
//
// Because build/ssbu_game.dll was compiled with --game-dll, runtime changes require only an
// ssbu.exe relink, not the 1.5 h game library rebuild.  This file is therefore a thin mod
// companion that validates/logs the worker environment at mod_init time, so a bad launcher
// configuration is visible in the game log before the bridge attaches.

#define _CRT_SECURE_NO_WARNINGS
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../../OpenSmash-Ultimate/ssbu-recomp/fighter_sdk/include/hook.h"

namespace {

const HookApi* g_api = nullptr;

void log_line(const char* text) {
    if (g_api && g_api->log) g_api->log(text);
}

const char* env_or(const char* name, const char* fallback) {
    const char* v = std::getenv(name);
    return (v && *v) ? v : fallback;
}

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

}  // namespace

extern "C" MOD_EXPORT void mod_init(const HookApi* api) {
    g_api = api;

    const char* worker = env_or("SSBU_WORKER_ID", "0");
    const char* endpoint = env_or("SSBU_IPC_ENDPOINT", "(default)");
    const char* data_root = env_or("SSBU_DATA_ROOT", "(tree default)");
    const char* shader_cache = env_or("SSBU_SHADER_CACHE", "(tree default)");
    const char* speed = env_or("SSBU_SPEED", "1 (normal)");
    const char* mirror = env_or("SSBU_RENDERER", "(runtime default)");

    char buf[768];
    std::snprintf(buf, sizeof(buf),
        "[headless] worker=%s headless=%d ffw=%d normalized_amiibo=%d speed=%s "
        "volume=%s renderer=%s endpoint=%s data_root=%s shader_cache=%s",
        worker, env_on("SSBU_HEADLESS") ? 1 : 0, env_on("SSBU_FFW") ? 1 : 0,
        env_on("SSBU_NORMALIZE_AMIIBO") ? 1 : 0, speed,
        env_or("SSBU_VOLUME", "100"), mirror, endpoint, data_root, shader_cache);
    log_line(buf);

    const char* debug_match = std::getenv("SSBU_DEBUG_MATCH");
    const char* debug_list = std::getenv("SSBU_DEBUG_MATCH_LIST");
    const char* seq = std::getenv("SSBU_SEQ");
    if (debug_match && *debug_match) {
        std::snprintf(buf, sizeof(buf), "[headless] SSBU_DEBUG_MATCH=%s", debug_match);
        log_line(buf);
    }
    if (debug_list && *debug_list) {
        std::snprintf(buf, sizeof(buf), "[headless] SSBU_DEBUG_MATCH_LIST=%s", debug_list);
        log_line(buf);
    }
    if (!(seq && *seq)) {
        log_line("[headless] WARNING: SSBU_SEQ is unset; SSBU_DEBUG_MATCH only applies "
                 "after the menus are walked to Ready to fight");
    }
}
