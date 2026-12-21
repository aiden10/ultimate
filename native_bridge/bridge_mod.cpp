// bridge_mod.cpp - OpenSmash-Ultimate v13.0.5 native ControlModule & state bridge.
//
// Exports `mod_init(const HookApi *api)` for OpenSmash's native mod loader
// (runtime/hle_native_mods.c, activated via SSBU_MODS=<folder>).
//
// Timing contract (verified against v13.0.5):
//   Per fighter, each logic frame runs the ControlModule update
//   (FighterControlModuleImpl::update, main 0x71006b92c0):
//     1. input/flick update (main 0x71003f9140), which reads the input-source
//        getters (0x71003f7410 stick, 0x71003f7430 buttons, 0x71003f7800 raw stick);
//     2. special-command history and other per-frame control processing;
//     3. FighterControlModuleImpl::exec_command (main 0x71006bac10).
//   Then lua2cpp::L2CFighterCommon::sys_line_system_control_fighter (the fighter
//   frame line) runs the fighter's status scripts.
//
//   During frame t the bridge records each fighter's observed ControlModule input
//   (before its status scripts run).  At the end of frame t (after both fighters
//   have run their frame line) it sends:
//       StatePacket[t] = { state_after_frame_t, observed_input_during_frame_t }.
//   The returned ActionPacket is applied on frame t+1 BEFORE the input/flick update:
//   main stick / buttons / raw stick are injected through the input-source getters so
//   the engine computes previous-input, trigger/release, flick counters and command
//   flags natively; the C-stick is written into the ControlModule input struct just
//   before exec_command.  Both ports therefore consume the same frame's action.
//
//   Zero-delay BC alignment (reaction_delay_frames = 0):
//       obs = StatePacket[t].state,
//       prev_action = StatePacket[t].players[*].ctrl,
//       target = StatePacket[t+1].players[*].ctrl.
//
// Environment variables:
//   SSBU_IPC_ENDPOINT     Named pipe path (default: \\.\pipe\ssbu_ipc_<worker_id>)
//   SSBU_WORKER_ID        Integer worker index (default: 0)
//   SSBU_HEADLESS         "1" sets SSBU_STATE_FLAG_HEADLESS
//   SSBU_FFW              "1" sets SSBU_STATE_FLAG_FAST_FORWARD
//   SSBU_NORMALIZE_AMIIBO "1" sets SSBU_STATE_FLAG_NORMALIZED_AMIIBO
//
// Build (from OpenSmash-Ultimate root):
//   python ssbu-recomp\fighter_sdk\tools\build_mod.py ..\ssbu-ai\native_bridge\bridge_mod.cpp

#define _CRT_SECURE_NO_WARNINGS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../../OpenSmash-Ultimate/ssbu-recomp/fighter_sdk/include/hook.h"
#include "ipc_protocol.h"

namespace {

// ---------------------------------------------------------------------------
// Verified OpenSmash-Ultimate v13.0.5 symbols
// ---------------------------------------------------------------------------
constexpr const char* kSymFrameLine =
    "_ZN7lua2cpp16L2CFighterCommon31sys_line_system_control_fighterEv";
constexpr const char* kSymLuaBindGetInt =
    "_ZN3lib18lua_bind_get_valueIiEEbmRT_";
constexpr const char* kSymFighterMgrInst =
    "_ZN3lib9SingletonIN3app14FighterManagerEE9instance_E";
constexpr const char* kSymGetIdFromEntry =
    "_ZN3app7fighter20get_id_from_entry_idEi";
constexpr const char* kSymModuleAccessor =
    "_ZN3app16sv_battle_object15module_accessorEj";

constexpr const char* kSymPosX =
    "_ZN3app8lua_bind25PostureModule__pos_x_implEPNS_26BattleObjectModuleAccessorE";
constexpr const char* kSymPosY =
    "_ZN3app8lua_bind25PostureModule__pos_y_implEPNS_26BattleObjectModuleAccessorE";
constexpr const char* kSymLr =
    "_ZN3app8lua_bind22PostureModule__lr_implEPNS_26BattleObjectModuleAccessorE";
constexpr const char* kSymDamage =
    "_ZN3app8lua_bind25DamageModule__damage_implEPNS_26BattleObjectModuleAccessorEi";
constexpr const char* kSymStatusKind =
    "_ZN3app8lua_bind30StatusModule__status_kind_implEPNS_26BattleObjectModuleAccessorE";
constexpr const char* kSymSituationKind =
    "_ZN3app8lua_bind33StatusModule__situation_kind_implEPNS_26BattleObjectModuleAccessorE";
constexpr const char* kSymMotionFrame =
    "_ZN3app8lua_bind24MotionModule__frame_implEPNS_26BattleObjectModuleAccessorE";
constexpr const char* kSymMotionKind =
    "_ZN3app8lua_bind30MotionModule__motion_kind_implEPNS_26BattleObjectModuleAccessorE";
constexpr const char* kSymKineticSpeedX =
    "_ZN3app8lua_bind35KineticModule__get_sum_speed_x_implEPNS_26BattleObjectModuleAccessorEi";
constexpr const char* kSymKineticSpeedY =
    "_ZN3app8lua_bind35KineticModule__get_sum_speed_y_implEPNS_26BattleObjectModuleAccessorEi";
constexpr const char* kSymCancelIsEnable =
    "_ZN3app8lua_bind35CancelModule__is_enable_cancel_implEPNS_26BattleObjectModuleAccessorE";
constexpr const char* kSymWorkGetInt =
    "_ZN3app8lua_bind24WorkModule__get_int_implEPNS_26BattleObjectModuleAccessorEi";
constexpr const char* kSymWorkGetFloat =
    "_ZN3app8lua_bind26WorkModule__get_float_implEPNS_26BattleObjectModuleAccessorEi";
constexpr const char* kSymWorkIsFlag =
    "_ZN3app8lua_bind24WorkModule__is_flag_implEPNS_26BattleObjectModuleAccessorEi";
constexpr const char* kSymStatusIsChanging =
    "_ZN3app8lua_bind30StatusModule__is_changing_implEPNS_26BattleObjectModuleAccessorE";
constexpr const char* kSymStopIsStop =
    "_ZN3app8lua_bind24StopModule__is_stop_implEPNS_26BattleObjectModuleAccessorE";

constexpr const char* kSymFmIsReadyGo =
    "_ZN3app8lua_bind32FighterManager__is_ready_go_implEPNS_14FighterManagerE";
constexpr const char* kSymFmIsResult =
    "_ZN3app8lua_bind35FighterManager__is_result_mode_implEPNS_14FighterManagerE";
constexpr const char* kSymFmEntryCount =
    "_ZN3app8lua_bind32FighterManager__entry_count_implEPNS_14FighterManagerE";
constexpr const char* kSymFmTopRank =
    "_ZN3app8lua_bind44FighterManager__get_top_rank_player_num_implEPNS_14FighterManagerE";

constexpr const char* kSymCtrlCheckButtonOn =
    "_ZN3app8lua_bind35ControlModule__check_button_on_implEPNS_26BattleObjectModuleAccessorEi";
constexpr const char* kSymCtrlGetCmdFlagCat =
    "_ZN3app8lua_bind40ControlModule__get_command_flag_cat_implEPNS_26BattleObjectModuleAccessorEi";
constexpr const char* kSymHitGetWhole =
    "_ZN3app8lua_bind25HitModule__get_whole_implEPNS_26BattleObjectModuleAccessorEi";

// ---------------------------------------------------------------------------
// Verified v13.0.5 code addresses / layout constants
// ---------------------------------------------------------------------------
// ControlModuleImpl object (boma + 0x48) has its embedded input struct P at obj+0x20:
//   P+0x10/0x14 main stick x/y      P+0x20/0x24 previous main stick x/y
//   P+0x40/0x44 sub stick x/y       P+0x50/0x54 previous sub stick x/y
//   P+0x7c button mask              P+0x80 previous button mask
//   P+0x88 trigger                  P+0x8c release
//   P+0xb4.. flick state            P+0xd0 raw/no-clamp stick
constexpr uint64_t kExecCommandAddr   = 0x71006bac10ull;
constexpr uint64_t kInputGetStickAddr = 0x71003f7410ull; /* vtable slot 0x20: main stick q0 */
constexpr uint64_t kInputGetSubAddr   = 0x71003f7420ull; /* vtable slot 0x28: sub-stick q0 (if used) */
constexpr uint64_t kInputGetBtnAddr   = 0x71003f7430ull; /* vtable slot 0x30: raw button mask */
constexpr uint64_t kInputGetRawAddr   = 0x71003f7800ull; /* vtable slot 0x88: raw/no-clamp stick q0 */
constexpr uint64_t kInputUpdateAddr = 0x71003f9140ull; /* input refresh: copies getters into P; C-stick injected after it returns */
constexpr uint64_t kUpdateAirKindAddr = 0x71006be630ull; /* FighterControlModuleImpl::update_attack_air_kind */
constexpr uint64_t kFrameEndAddr      = 0x71038701e0ull; /* FRAME_END */
constexpr uint64_t kBtnTableAddr      = 0x7104539fecull; /* CONTROL_PAD_BUTTON kind -> raw bit */
constexpr uint64_t kMatchBlockAddr    = 0x71052c51b0ull; /* stage id at +0x420 */

constexpr uint64_t kAgentBomaOff    = 0x40;
constexpr uint64_t kBomaKindWordOff = 0x08;
constexpr uint64_t kCtrlObjBomaOff  = 0x48;
constexpr uint64_t kCtrlInObjOff    = 0x118;
constexpr uint64_t kCtrlPOff        = 0x110;
constexpr uint64_t kFmEntriesOff    = 0x20;
constexpr uint64_t kEntryInfoOff    = 0xF0;
constexpr uint64_t kInfoStockOff    = 0xD8;

constexpr uint8_t kSituationGround = 0;
constexpr uint32_t kNoFighterId = 0x50000000u;

// ---------------------------------------------------------------------------
// Guest-memory helpers
// ---------------------------------------------------------------------------
inline uint8_t ld8(uint64_t addr) {
    uint8_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(addr), sizeof(v));
    return v;
}
inline uint32_t ld32(uint64_t addr) {
    uint32_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(addr), sizeof(v));
    return v;
}
inline uint64_t ld64(uint64_t addr) {
    uint64_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(addr), sizeof(v));
    return v;
}
inline float ldf32(uint64_t addr) {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const void*>(addr), sizeof(v));
    return v;
}
inline void st32(uint64_t addr, uint32_t v) {
    std::memcpy(reinterpret_cast<void*>(addr), &v, sizeof(v));
}
inline void stf32(uint64_t addr, float v) {
    std::memcpy(reinterpret_cast<void*>(addr), &v, sizeof(v));
}

inline float sanitize_nonneg(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    if (((b >> 23) & 0xFFu) == 0xFFu) return 0.0f; /* NaN / Inf */
    if (!(v > 0.0f)) return 0.0f;                  /* negative / -0 / zero */
    return v;
}

inline float sanitize_finite(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    if (((b >> 23) & 0xFFu) == 0xFFu) return 0.0f; /* NaN / Inf */
    return v;
}

inline void set_q0_floats(Ctx* c, float a, float b, float d, float e) {
    uint32_t w[4];
    std::memcpy(&w[0], &a, 4);
    std::memcpy(&w[1], &b, 4);
    std::memcpy(&w[2], &d, 4);
    std::memcpy(&w[3], &e, 4);
    std::memcpy(&c->v[0], w, 16);
}

// XXH64 used by lib::lua_bind_get_value<int> (seed ~0ULL).
inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
uint64_t xxh64(const char* data, size_t len, uint64_t seed) {
    constexpr uint64_t P1 = 11400714785074694791ULL;
    constexpr uint64_t P2 = 14029467366897019727ULL;
    constexpr uint64_t P3 = 1609587929392839161ULL;
    constexpr uint64_t P4 = 9650029242287828579ULL;
    constexpr uint64_t P5 = 2870177450012600261ULL;
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    const uint8_t* end = p + len;
    uint64_t h;
    if (len >= 32) {
        uint64_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        auto round = [](uint64_t acc, uint64_t val) { return rotl64(acc + val * P2, 31) * P1; };
        auto read64 = [](const uint8_t* q) {
            uint64_t val = 0;
            std::memcpy(&val, q, 8);
            return val;
        };
        do {
            v1 = round(v1, read64(p)); p += 8;
            v2 = round(v2, read64(p)); p += 8;
            v3 = round(v3, read64(p)); p += 8;
            v4 = round(v4, read64(p)); p += 8;
        } while (p <= end - 32);
        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        auto merge = [&](uint64_t acc, uint64_t val) { acc ^= round(0, val); return acc * P1 + P4; };
        h = merge(h, v1); h = merge(h, v2); h = merge(h, v3); h = merge(h, v4);
    } else {
        h = seed + P5;
    }
    h += static_cast<uint64_t>(len);
    while (p + 8 <= end) {
        uint64_t k = 0;
        std::memcpy(&k, p, 8);
        k = rotl64(k * P2, 31) * P1;
        h ^= k;
        h = rotl64(h, 27) * P1 + P4;
        p += 8;
    }
    while (p + 4 <= end) {
        uint32_t k = 0;
        std::memcpy(&k, p, 4);
        h ^= static_cast<uint64_t>(k) * P1;
        h = rotl64(h, 23) * P2 + P3;
        p += 4;
    }
    while (p < end) {
        h ^= static_cast<uint64_t>(*p++) * P5;
        h = rotl64(h, 11) * P1;
    }
    h ^= h >> 33; h *= P2;
    h ^= h >> 29; h *= P3;
    h ^= h >> 32;
    return h;
}

// ---------------------------------------------------------------------------
// Global bridge state
// ---------------------------------------------------------------------------
const HookApi* g_api = nullptr;
HookOrig g_frame_line_orig = nullptr;
HookOrig g_exec_orig = nullptr;
HookOrig g_frame_end_orig = nullptr;
HookOrig g_in_stick_orig = nullptr;
HookOrig g_in_sub_orig = nullptr;
HookOrig g_in_btn_orig = nullptr;
HookOrig g_in_raw_orig = nullptr;
HookOrig g_input_update_orig = nullptr;
HookOrig g_air_kind_orig = nullptr;
using GetRawRstickFn = int (*)(uint32_t slot, int* rx, int* ry);
GetRawRstickFn g_get_raw_rstick = nullptr;
SRWLOCK g_lock = SRWLOCK_INIT;

HANDLE g_pipe = INVALID_HANDLE_VALUE;
char g_pipe_name[256] = {};
uint32_t g_worker_id = 0;
uint32_t g_base_flags = SSBU_STATE_FLAG_NONE;
uint32_t g_frame_counter = 0;
bool g_endpoint_explicit = false;
bool g_ipc_failed = false;

uint32_t g_match_id = 0;
bool g_match_started = false;
uint8_t g_last_match_state = SSBU_MATCH_MENU;
bool g_results_sent = false;

struct SlotTrack {
    uint64_t boma = 0;
    uint64_t obj = 0;
    uint64_t in_obj = 0;
    uint64_t input_p = 0;
    int32_t entry_id = -1;
    int32_t last_status = -1;
    int32_t status_frame = 0;
    int32_t fighter_id = -1;
    int32_t jump_max = -1;
    bool seen_this_frame = false;
    bool done_this_frame = false;
    float raw_sub_x = 0.0f;
    float raw_sub_y = 0.0f;
    bool has_raw_sub = false;
    uint32_t sub_calls = 0;
    uint32_t sub_nz = 0;
    uint32_t sub_unmatched = 0;
    uint32_t upd_calls = 0;
    uint32_t upd_p40_nz = 0;
    uint32_t upd_p50_nz = 0;
    uint32_t rstick_nz = 0;
    float rstick_max = 0.0f;
    FighterState state = {}; /* ctrl/flags captured before scripts; state refreshed at exchange */
};
SlotTrack g_slots[SSBU_IPC_NUM_PORTS];
ActionPacket g_next_action = {};
bool g_has_next_action = false;
bool g_state_captured = false;
int32_t g_expected_ports = static_cast<int32_t>(SSBU_IPC_NUM_PORTS);

struct Symbols {
    bool resolved = false;
    uint64_t lua_bind_get_int = 0;
    uint64_t fm_singleton = 0;
    uint64_t get_id_from_entry = 0;
    uint64_t module_accessor = 0;
    uint64_t pos_x = 0, pos_y = 0, lr = 0;
    uint64_t damage = 0;
    uint64_t status_kind = 0, situation_kind = 0, motion_frame = 0;
    uint64_t motion_kind = 0, kinetic_speed_x = 0, kinetic_speed_y = 0;
    uint64_t cancel_is_enable = 0;
    uint64_t work_get_int = 0, work_get_float = 0, work_is_flag = 0;
    uint64_t status_is_changing = 0, stop_is_stop = 0;
    uint64_t fm_is_ready_go = 0, fm_is_result = 0, fm_entry_count = 0, fm_top_rank = 0;
    uint64_t ctrl_check_btn = 0, ctrl_cmd_flag_cat = 0;
    uint64_t hit_get_whole = 0;
} g_sym;

struct LuaConsts {
    bool resolved = false;
    int32_t entry_id = -1;
    int32_t fighter_kind = -1;
    int32_t jump_count = -1;
    int32_t jump_count_max = -1;
    int32_t shield_hp = -1;
    int32_t hitstun_frames = -1;
    int32_t shieldstun_frames = -1;
    int32_t guard_damage_status = -1;
    int32_t btn_attack = -1;
    int32_t btn_special = -1;
    int32_t btn_jump = -1;
    int32_t btn_guard = -1;
    int32_t btn_grab = -1;
    int32_t hit_invincible = -1;
    int32_t hit_xlu = -1;
    uint32_t raw_attack = 0, raw_special = 0, raw_jump = 0, raw_guard = 0, raw_grab = 0;
    bool button_table_ok = false;
    int32_t damage_status_ids[16] = {};
    int damage_status_count = 0;
} g_consts;

static const char* const kDamageStatusNames[] = {
    "FIGHTER_STATUS_KIND_DAMAGE",
    "FIGHTER_STATUS_KIND_DAMAGE_AIR",
    "FIGHTER_STATUS_KIND_DAMAGE_FLY",
    "FIGHTER_STATUS_KIND_DAMAGE_FLY_ROLL",
    "FIGHTER_STATUS_KIND_DAMAGE_FLY_METEOR",
    "FIGHTER_STATUS_KIND_DAMAGE_FLY_REFLECT_LR",
    "FIGHTER_STATUS_KIND_DAMAGE_FLY_REFLECT_U",
    "FIGHTER_STATUS_KIND_DAMAGE_FLY_REFLECT_D",
    "FIGHTER_STATUS_KIND_DAMAGE_FLY_REFLECT_JUMP_BOARD",
    "FIGHTER_STATUS_KIND_DAMAGE_FALL",
};

void log_msg(const char* text) {
    if (g_api && g_api->log) g_api->log(text);
}

void log_fmt(const char* prefix, const char* sym, uint64_t addr) {
    char buf[320];
    std::snprintf(buf, sizeof(buf), "[bridge] %s %s = 0x%llx",
                  prefix, sym, static_cast<unsigned long long>(addr));
    log_msg(buf);
}

bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

uint64_t resolve_opt(const char* name) {
    uint64_t addr = g_api->address(name);
    if (!addr) log_fmt("MISSING symbol:", name, 0);
    return addr;
}

int32_t resolve_lua_const(Ctx* c, const char* name) {
    if (!g_sym.lua_bind_get_int) return -1;
    Ctx saved = *c;
    uint64_t sp = (c->x[31] - 0x40ULL) & ~15ULL;
    uint64_t out = sp + 0x20ULL;
    st32(out, 0);
    c->x[31] = sp;
    c->x[0] = xxh64(name, std::strlen(name), ~0ULL);
    c->x[1] = out;
    g_api->call(c, g_sym.lua_bind_get_int);
    bool ok = (c->x[0] & 1u) != 0;
    int32_t val = static_cast<int32_t>(ld32(out));
    *c = saved;
    if (!ok) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "[bridge] MISSING lua const: %s", name);
        log_msg(buf);
        return -1;
    }
    return val;
}

uint32_t raw_bit_for_const(int32_t idx) {
    if (idx >= 0 && idx < 64) {
        return ld32(kBtnTableAddr + 4ULL * static_cast<uint64_t>(idx));
    }
    return 0;
}

void resolve_symbols_once(Ctx* c) {
    if (g_sym.resolved || !g_api) return;
    g_sym.resolved = true;

    g_sym.lua_bind_get_int = resolve_opt(kSymLuaBindGetInt);
    g_sym.fm_singleton     = resolve_opt(kSymFighterMgrInst);
    g_sym.get_id_from_entry= resolve_opt(kSymGetIdFromEntry);
    g_sym.module_accessor  = resolve_opt(kSymModuleAccessor);
    g_sym.pos_x            = resolve_opt(kSymPosX);
    g_sym.pos_y            = resolve_opt(kSymPosY);
    g_sym.lr               = resolve_opt(kSymLr);
    g_sym.damage           = resolve_opt(kSymDamage);
    g_sym.status_kind      = resolve_opt(kSymStatusKind);
    g_sym.situation_kind   = resolve_opt(kSymSituationKind);
    g_sym.motion_frame     = resolve_opt(kSymMotionFrame);
    g_sym.motion_kind      = resolve_opt(kSymMotionKind);
    g_sym.kinetic_speed_x  = resolve_opt(kSymKineticSpeedX);
    g_sym.kinetic_speed_y  = resolve_opt(kSymKineticSpeedY);
    g_sym.cancel_is_enable = resolve_opt(kSymCancelIsEnable);
    g_sym.work_get_int     = resolve_opt(kSymWorkGetInt);
    g_sym.work_get_float   = resolve_opt(kSymWorkGetFloat);
    g_sym.work_is_flag     = resolve_opt(kSymWorkIsFlag);
    g_sym.status_is_changing = resolve_opt(kSymStatusIsChanging);
    g_sym.stop_is_stop     = resolve_opt(kSymStopIsStop);
    g_sym.fm_is_ready_go   = resolve_opt(kSymFmIsReadyGo);
    g_sym.fm_is_result     = resolve_opt(kSymFmIsResult);
    g_sym.fm_entry_count   = resolve_opt(kSymFmEntryCount);
    g_sym.fm_top_rank      = resolve_opt(kSymFmTopRank);
    g_sym.ctrl_check_btn   = resolve_opt(kSymCtrlCheckButtonOn);
    g_sym.ctrl_cmd_flag_cat= resolve_opt(kSymCtrlGetCmdFlagCat);
    g_sym.hit_get_whole    = resolve_opt(kSymHitGetWhole);

    if (g_sym.pos_x && g_sym.pos_y && g_sym.status_kind && g_sym.damage) {
        g_base_flags |= SSBU_STATE_FLAG_SYMBOLS_READY;
    }

    g_consts.entry_id          = resolve_lua_const(c, "FIGHTER_INSTANCE_WORK_ID_INT_ENTRY_ID");
    g_consts.fighter_kind      = resolve_lua_const(c, "FIGHTER_INSTANCE_WORK_ID_INT_KIND");
    g_consts.jump_count        = resolve_lua_const(c, "FIGHTER_INSTANCE_WORK_ID_INT_JUMP_COUNT");
    g_consts.jump_count_max    = resolve_lua_const(c, "FIGHTER_INSTANCE_WORK_ID_INT_JUMP_COUNT_MAX");
    g_consts.shield_hp         = resolve_lua_const(c, "FIGHTER_INSTANCE_WORK_ID_FLOAT_GUARD_SHIELD");
    g_consts.hitstun_frames    = resolve_lua_const(c, "FIGHTER_STATUS_DAMAGE_WORK_FLOAT_REACTION_FRAME");
    g_consts.shieldstun_frames = resolve_lua_const(c, "FIGHTER_STATUS_GUARD_DAMAGE_WORK_INT_STIFF_FRAME");
    g_consts.guard_damage_status = resolve_lua_const(c, "FIGHTER_STATUS_KIND_GUARD_DAMAGE");
    g_consts.btn_attack        = resolve_lua_const(c, "CONTROL_PAD_BUTTON_ATTACK");
    g_consts.btn_special       = resolve_lua_const(c, "CONTROL_PAD_BUTTON_SPECIAL");
    g_consts.btn_jump          = resolve_lua_const(c, "CONTROL_PAD_BUTTON_JUMP");
    g_consts.btn_guard         = resolve_lua_const(c, "CONTROL_PAD_BUTTON_GUARD");
    g_consts.btn_grab          = resolve_lua_const(c, "CONTROL_PAD_BUTTON_CATCH");
    g_consts.hit_invincible    = resolve_lua_const(c, "HIT_STATUS_INVINCIBLE");
    g_consts.hit_xlu           = resolve_lua_const(c, "HIT_STATUS_XLU");

    g_consts.raw_attack  = raw_bit_for_const(g_consts.btn_attack);
    g_consts.raw_special = raw_bit_for_const(g_consts.btn_special);
    g_consts.raw_jump    = raw_bit_for_const(g_consts.btn_jump);
    g_consts.raw_guard   = raw_bit_for_const(g_consts.btn_guard);
    g_consts.raw_grab    = raw_bit_for_const(g_consts.btn_grab);
    g_consts.button_table_ok = g_consts.raw_attack && g_consts.raw_special &&
                               g_consts.raw_jump && g_consts.raw_guard && g_consts.raw_grab;
    if (!g_consts.button_table_ok) {
        if (!g_consts.raw_attack)  g_consts.raw_attack  = 0x1u;
        if (!g_consts.raw_special) g_consts.raw_special = 0x2u;
        if (!g_consts.raw_jump)    g_consts.raw_jump    = 0x4u;
        if (!g_consts.raw_guard)   g_consts.raw_guard   = 0x8u;
        if (!g_consts.raw_grab)    g_consts.raw_grab    = 0x20u;
    }
    g_consts.damage_status_count = 0;
    for (const char* name : kDamageStatusNames) {
        int32_t v = resolve_lua_const(c, name);
        if (v >= 0 && g_consts.damage_status_count < 16) {
            g_consts.damage_status_ids[g_consts.damage_status_count++] = v;
        }
    }
    {
        char buf[256];
        int n = std::snprintf(buf, sizeof(buf), "[bridge] damage statuses:");
        for (int i = 0; i < g_consts.damage_status_count && n < static_cast<int>(sizeof(buf)) - 8; ++i)
            n += std::snprintf(buf + n, sizeof(buf) - static_cast<size_t>(n), " %d", g_consts.damage_status_ids[i]);
        log_msg(buf);
    }
}

uint64_t call_boma_u64(Ctx* c, uint64_t fn, uint64_t boma, uint64_t x1 = 0, float* out_f = nullptr) {
    if (!fn) return 0;
    Ctx saved = *c;
    c->x[0] = boma;
    c->x[1] = x1;
    std::memset(&c->v[0], 0, sizeof(c->v[0]));
    g_api->call(c, fn);
    uint64_t r = c->x[0];
    if (out_f) std::memcpy(out_f, &c->v[0], sizeof(float));
    *c = saved;
    return r;
}

uint64_t call_fn_u64(Ctx* c, uint64_t fn, uint64_t x0) {
    if (!fn) return 0;
    Ctx saved = *c;
    c->x[0] = x0;
    c->x[1] = 0;
    c->x[2] = 0;
    c->x[3] = 0;
    std::memset(&c->v[0], 0, sizeof(c->v[0]));
    g_api->call(c, fn);
    uint64_t r = c->x[0];
    *c = saved;
    return r;
}

// ---------------------------------------------------------------------------
// Named pipe helpers
// ---------------------------------------------------------------------------
bool ensure_pipe_connected() {
    if (g_pipe != INVALID_HANDLE_VALUE) return true;
    if (g_ipc_failed && !g_endpoint_explicit) return false;

    for (int attempt = 0; attempt < 20; ++attempt) {
        g_pipe = CreateFileA(
            g_pipe_name, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (g_pipe != INVALID_HANDLE_VALUE) {
            DWORD mode = PIPE_READMODE_BYTE | PIPE_WAIT;
            SetNamedPipeHandleState(g_pipe, &mode, nullptr, nullptr);
            char msg[320];
            std::snprintf(msg, sizeof(msg), "[bridge] connected IPC pipe %s", g_pipe_name);
            log_msg(msg);
            g_ipc_failed = false;
            return true;
        }
        DWORD err = GetLastError();
        if (err == ERROR_PIPE_BUSY) {
            WaitNamedPipeA(g_pipe_name, 500);
            continue;
        }
        Sleep(100);
    }
    char msg[360];
    std::snprintf(msg, sizeof(msg), "[bridge] IPC pipe unavailable (%s, err=%lu)",
                  g_pipe_name, GetLastError());
    log_msg(msg);
    if (g_endpoint_explicit) {
        log_msg("[bridge] SSBU_IPC_ENDPOINT was set explicitly; exiting instead of running detached");
        ExitProcess(11);
    }
    g_ipc_failed = true;
    return false;
}

bool pipe_write_all(const void* data, DWORD len) {
    const auto* p = static_cast<const uint8_t*>(data);
    DWORD sent = 0;
    while (sent < len) {
        DWORD n = 0;
        if (!WriteFile(g_pipe, p + sent, len - sent, &n, nullptr) || n == 0) return false;
        sent += n;
    }
    return true;
}

bool pipe_read_all(void* data, DWORD len) {
    auto* p = static_cast<uint8_t*>(data);
    DWORD got = 0;
    while (got < len) {
        DWORD n = 0;
        if (!ReadFile(g_pipe, p + got, len - got, &n, nullptr) || n == 0) return false;
        got += n;
    }
    return true;
}

void close_pipe() {
    if (g_pipe != INVALID_HANDLE_VALUE) {
        CloseHandle(g_pipe);
        g_pipe = INVALID_HANDLE_VALUE;
    }
    g_has_next_action = false;
}

// ---------------------------------------------------------------------------
// FighterManager & state extraction
// ---------------------------------------------------------------------------
uint64_t get_fighter_manager() {
    if (!g_sym.fm_singleton) return 0;
    return ld64(g_sym.fm_singleton);
}

uint8_t read_stocks_for_entry(uint64_t mgr, int32_t entry_id) {
    if (!mgr || entry_id < 0 || entry_id >= 8) return 0;
    uint64_t impl = ld64(mgr);
    if (!impl) return 0;
    uint64_t entry = ld64(impl + kFmEntriesOff + 8ULL * static_cast<uint64_t>(entry_id));
    if (!entry) return 0;
    uint64_t info = ld64(entry + kEntryInfoOff + 8ULL);
    if (!info) return 0;
    uint32_t stock = ld32(info + kInfoStockOff);
    return stock > 99u ? 99u : static_cast<uint8_t>(stock);
}

uint64_t get_boma_for_entry(Ctx* c, int32_t entry) {
    if (!g_sym.get_id_from_entry || !g_sym.module_accessor || entry < 0) return 0;
    uint64_t id = call_fn_u64(c, g_sym.get_id_from_entry, static_cast<uint64_t>(entry));
    if (!id || id == kNoFighterId) return 0;
    return call_fn_u64(c, g_sym.module_accessor, id);
}

int32_t get_entry_id_for_boma(Ctx* c, uint64_t boma) {
    if (g_consts.entry_id >= 0 && g_sym.work_get_int) {
        return static_cast<int32_t>(call_boma_u64(c, g_sym.work_get_int, boma,
                                                 static_cast<uint64_t>(g_consts.entry_id)));
    }
    for (int i = 0; i < static_cast<int>(SSBU_IPC_NUM_PORTS); ++i) {
        if (g_slots[i].boma == boma) return i;
    }
    return -1;
}

uint8_t raw_to_logical_buttons(uint32_t raw) {
    uint8_t mask = 0;
    if (raw & g_consts.raw_attack)  mask |= SSBU_BTN_ATTACK;
    if (raw & g_consts.raw_special) mask |= SSBU_BTN_SPECIAL;
    if (raw & g_consts.raw_jump)    mask |= SSBU_BTN_JUMP;
    if (raw & g_consts.raw_guard)   mask |= SSBU_BTN_GUARD;
    if (raw & g_consts.raw_grab)    mask |= SSBU_BTN_GRAB;
    return mask;
}

uint32_t logical_to_raw_buttons(uint8_t logical) {
    uint32_t raw = 0;
    if (logical & SSBU_BTN_ATTACK)  raw |= g_consts.raw_attack;
    if (logical & SSBU_BTN_SPECIAL) raw |= g_consts.raw_special;
    if (logical & SSBU_BTN_JUMP)    raw |= g_consts.raw_jump;
    if (logical & SSBU_BTN_GUARD)   raw |= g_consts.raw_guard;
    if (logical & SSBU_BTN_GRAB)    raw |= g_consts.raw_grab;
    return raw;
}

constexpr float kCStickDeadzone = 0.25f;

bool cstick_active(const PortAction& act) {
    return (act.cstick_x > kCStickDeadzone || act.cstick_x < -kCStickDeadzone ||
            act.cstick_y > kCStickDeadzone || act.cstick_y < -kCStickDeadzone);
}

void effective_stick(const PortAction& act, float* sx, float* sy) {
    *sx = act.stick_x;
    *sy = act.stick_y;
}

uint8_t effective_buttons(const PortAction& act) {
    if (cstick_active(act)) return act.buttons | SSBU_BTN_ATTACK;
    return act.buttons;
}

void read_ctrl_snapshot(uint64_t obj, ControllerSnapshot& cs) {
    std::memset(&cs, 0, sizeof(cs));
    if (!obj) return;
    cs.stick_x = ldf32(obj + 0x30);
    cs.stick_y = ldf32(obj + 0x34);
    cs.cstick_x = ldf32(obj + 0x60);
    cs.cstick_y = ldf32(obj + 0x64);
    cs.buttons = raw_to_logical_buttons(ld32(obj + 0x9c));
}

float read_work_float_direct(uint64_t boma, int32_t param) {
    if (!boma || param < 0) return 0.0f;
    uint64_t work = ld64(boma + 0x50);
    if (!work) return 0.0f;
    uint32_t id = static_cast<uint32_t>(param);
    uint32_t grp = (id >> 24) & 0xFu;
    uint64_t groups = ld64(work + 0x18);
    if (!groups) return 0.0f;
    uint64_t group = ld64(groups + 8ULL * grp);
    if (!group) return 0.0f;
    uint64_t arr = ld64(group + 0x10);
    if (!arr) return 0.0f;
    return ldf32(arr + 4ULL * (id & 0xFFFFFFu));
}

bool is_damage_status(int32_t status_id) {
    for (int i = 0; i < g_consts.damage_status_count; ++i) {
        if (g_consts.damage_status_ids[i] == status_id) return true;
    }
    return false;
}

void read_fighter_state(Ctx* c, uint64_t boma, SlotTrack& pt) {
    (void)c;
    FighterState& fs = pt.state;
    std::memset(&fs, 0, sizeof(fs));
    fs.entry_id = pt.entry_id;
    if (pt.fighter_id < 0 && g_consts.fighter_kind >= 0 && g_sym.work_get_int) {
        pt.fighter_id = static_cast<int32_t>(call_boma_u64(
            c, g_sym.work_get_int, boma, static_cast<uint64_t>(g_consts.fighter_kind)));
    }
    fs.fighter_id = pt.fighter_id;
    fs.entry_id = pt.entry_id;

    uint64_t posture = ld64(boma + 0x38);
    if (posture) {
        fs.x = ldf32(posture + 0x30);
        fs.y = ldf32(posture + 0x34);
        float lr = ldf32(posture + 0xac);
        fs.facing = (lr < 0.0f) ? -1 : 1;
    }

    uint64_t status = ld64(boma + 0x40);
    bool changing = false;
    if (status) {
        fs.status_id = static_cast<int32_t>(ld32(status + 0x98));
        int32_t sit = static_cast<int32_t>(ld32(status + 0xdc));
        fs.situation_kind = static_cast<uint8_t>(sit & 0xFF);
        fs.on_ground = (fs.situation_kind == kSituationGround) ? 1u : 0u;
        changing = ld8(status + 0xf4) != 0;
    }

    uint64_t stop = ld64(boma + 0x90);
    bool stopped = stop && ld8(stop + 0x3c) != 0;
    if (g_sym.stop_is_stop) {
        stopped = (call_boma_u64(c, g_sym.stop_is_stop, boma) & 1u) != 0;
    }
    fs.is_stop = stopped ? 1u : 0u;
    if (fs.status_id != pt.last_status || changing) {
        pt.last_status = fs.status_id;
        pt.status_frame = 0;
    } else if (!stopped) {
        pt.status_frame += 1;
    }
    fs.status_frame = pt.status_frame;

    uint64_t motion = ld64(boma + 0x88);
    if (motion) fs.motion_frame = ldf32(motion + 0x70);
    if (g_sym.motion_kind) {
        fs.motion_kind = call_boma_u64(c, g_sym.motion_kind, boma);
    }
    if (g_sym.kinetic_speed_x) {
        float vx = 0.0f;
        call_boma_u64(c, g_sym.kinetic_speed_x, boma, static_cast<uint64_t>(static_cast<uint32_t>(-1)), &vx);
        fs.vx = sanitize_finite(vx);
    }
    if (g_sym.kinetic_speed_y) {
        float vy = 0.0f;
        call_boma_u64(c, g_sym.kinetic_speed_y, boma, static_cast<uint64_t>(static_cast<uint32_t>(-1)), &vy);
        fs.vy = sanitize_finite(vy);
    }
    if (g_sym.cancel_is_enable) {
        fs.can_cancel = (call_boma_u64(c, g_sym.cancel_is_enable, boma) & 1u) != 0 ? 1u : 0u;
    }

    if (g_consts.shield_hp >= 0)
        fs.shield_hp = sanitize_nonneg(read_work_float_direct(boma, g_consts.shield_hp));

    fs.hitstun_frames = 0.0f;
    if (g_consts.hitstun_frames >= 0 && is_damage_status(fs.status_id))
        fs.hitstun_frames = sanitize_nonneg(read_work_float_direct(boma, g_consts.hitstun_frames));

    fs.shieldstun_frames = 0.0f;
    if (g_sym.work_get_int && g_consts.shieldstun_frames >= 0 &&
        g_consts.guard_damage_status >= 0 && fs.status_id == g_consts.guard_damage_status) {
        int32_t stun = static_cast<int32_t>(call_boma_u64(
            c, g_sym.work_get_int, boma, static_cast<uint64_t>(g_consts.shieldstun_frames)));
        if (stun > 0) fs.shieldstun_frames = static_cast<float>(stun);
    }

    if (g_sym.work_get_int && g_consts.jump_count >= 0 && g_consts.jump_count_max >= 0) {
        if (pt.jump_max < 0) {
            int32_t max_j = static_cast<int32_t>(call_boma_u64(
                c, g_sym.work_get_int, boma, static_cast<uint64_t>(g_consts.jump_count_max)));
            pt.jump_max = max_j > 0 ? max_j : 0;
        }
        int32_t used = static_cast<int32_t>(call_boma_u64(
            c, g_sym.work_get_int, boma, static_cast<uint64_t>(g_consts.jump_count)));
        int32_t rem = pt.jump_max - used;
        fs.jumps_left = rem > 0 ? static_cast<uint8_t>(rem > 255 ? 255 : rem) : 0u;
    }

    fs.stocks = read_stocks_for_entry(get_fighter_manager(), fs.entry_id);

    fs.invulnerable = 0;
    if (g_consts.hit_invincible >= 0) {
        uint64_t hit = ld64(boma + 0xb0);
        if (hit) {
            uint64_t arr = ld64(hit + 0x60);
            if (arr) {
                uint32_t hs = ld32(arr + 0x1c);
                if (hs == static_cast<uint32_t>(g_consts.hit_invincible) ||
                    (g_consts.hit_xlu >= 0 && hs == static_cast<uint32_t>(g_consts.hit_xlu))) {
                    fs.invulnerable = 1;
                }
            }
        }
    }

    uint64_t dmg = ld64(boma + 0xa8);
    if (dmg) {
        uint64_t darr = ld64(dmg + 0x18);
        if (darr) fs.percent = ldf32(darr);
    }

    fs.is_offstage = 0; /* derived in src/encoding.py from stage bounds */
    fs.is_amiibo = 0;
}

void read_ctrl_and_flags(Ctx* c, uint64_t boma, uint64_t obj, FighterState& fs) {
    (void)c; (void)boma;
    read_ctrl_snapshot(obj, fs.ctrl);
    for (uint32_t cat = 0; cat < SSBU_IPC_CMD_FLAG_CATS; ++cat) {
        uint32_t out = 0;
        if (obj) {
            uint64_t off = static_cast<uint64_t>(cat) * 0x28ULL;
            uint64_t count = ld64(obj + off + 0x570ULL);
            uint64_t ptr = ld64(obj + off + 0x580ULL);
            uint32_t mask = ld32(obj + off + 0x568ULL);
            if (count && ptr) {
                for (uint64_t i = 0; i < count && i < 32; ++i) {
                    if ((mask & (1u << i)) && ld8(ptr + i) < 2)
                        out |= 1u << i;
                }
            }
        }
        fs.cmd_flags[cat] = out;
    }
}

// ---------------------------------------------------------------------------
// Frame lifecycle, match reset, and results fallback
// ---------------------------------------------------------------------------
void reset_match_tracking() {
    std::memset(g_slots, 0, sizeof(g_slots));
    for (uint32_t i = 0; i < SSBU_IPC_NUM_PORTS; ++i) {
        g_slots[i].last_status = -1;
        g_slots[i].status_frame = 0;
        g_slots[i].entry_id = -1;
        g_slots[i].fighter_id = -1;
        g_slots[i].jump_max = -1;
    }
    std::memset(&g_next_action, 0, sizeof(g_next_action));
    g_has_next_action = false;
    g_state_captured = false;
    g_frame_counter = 0;
    g_results_sent = false;
    g_ipc_failed = false;
    g_match_id += 1;
}

void reset_frame_flags() {
    for (uint32_t i = 0; i < SSBU_IPC_NUM_PORTS; ++i) {
        g_slots[i].seen_this_frame = false;
        g_slots[i].done_this_frame = false;
    }
    g_state_captured = false;
}

void ensure_bomas(Ctx* c) {
    for (int i = 0; i < static_cast<int>(SSBU_IPC_NUM_PORTS); ++i) {
        uint64_t boma = get_boma_for_entry(c, i);
        if (boma) {
            g_slots[i].boma = boma;
            uint64_t obj = ld64(boma + kCtrlObjBomaOff);
            g_slots[i].obj = obj;
            g_slots[i].in_obj = obj ? ld64(obj + kCtrlInObjOff) : 0;
            g_slots[i].entry_id = i;
        }
    }
}

uint8_t query_match_state_locked(Ctx* c) {
    (void)c;
    uint64_t mgr = get_fighter_manager();
    if (!mgr) return SSBU_MATCH_MENU;
    uint64_t impl = ld64(mgr);
    if (!impl) return SSBU_MATCH_COUNTDOWN;
    if (ld8(impl + 0xe9) != 0) return SSBU_MATCH_RESULTS;
    if (ld8(impl + 0xd2) != 0) return SSBU_MATCH_IN_GAME;
    return SSBU_MATCH_COUNTDOWN;
}

void prepare_frame(Ctx* c) {
    uint8_t ms = query_match_state_locked(c);
    bool need_fresh = !g_match_started || ms != SSBU_MATCH_IN_GAME ||
                      !g_slots[0].boma || !g_slots[1].boma;
    uint64_t fresh[SSBU_IPC_NUM_PORTS] = {g_slots[0].boma, g_slots[1].boma};
    if (need_fresh) {
        for (uint32_t i = 0; i < SSBU_IPC_NUM_PORTS; ++i)
            fresh[i] = get_boma_for_entry(c, static_cast<int32_t>(i));
    }
    bool boma_changed = false;
    for (uint32_t i = 0; i < SSBU_IPC_NUM_PORTS; ++i) {
        if (fresh[i] && g_slots[i].boma && fresh[i] != g_slots[i].boma) boma_changed = true;
    }
    if (!g_match_started) {
        g_match_started = true;
        reset_match_tracking();
    } else if ((g_last_match_state == SSBU_MATCH_RESULTS || g_results_sent) && ms != SSBU_MATCH_RESULTS) {
        reset_match_tracking();
    } else if (boma_changed && ms == SSBU_MATCH_COUNTDOWN) {
        reset_match_tracking();
    }
    g_last_match_state = ms;

    if (need_fresh) {
        for (int i = 0; i < static_cast<int>(SSBU_IPC_NUM_PORTS); ++i) {
            uint64_t boma = fresh[i];
            if (!boma) continue;
            g_slots[i].boma = boma;
            uint64_t obj = ld64(boma + kCtrlObjBomaOff);
            g_slots[i].obj = obj;
            g_slots[i].in_obj = obj ? ld64(obj + kCtrlInObjOff) : 0;
            g_slots[i].input_p = obj ? ld64(obj + kCtrlPOff) : 0;
            g_slots[i].entry_id = i;
            g_slots[i].fighter_id = -1;
            g_slots[i].jump_max = -1;
        }
    }
    uint32_t expected = SSBU_IPC_NUM_PORTS;
    uint64_t mgr = get_fighter_manager();
    if (mgr) {
        uint64_t impl = ld64(mgr);
        if (impl) {
            uint32_t cnt = ld32(impl + 0xa0);
            if (cnt >= 1 && cnt <= SSBU_IPC_NUM_PORTS) expected = cnt;
        }
    }
    g_expected_ports = static_cast<int32_t>(expected);
    g_state_captured = true;
}

void exchange_ipc_frame(Ctx* c, bool refresh_state = true) {
    if (!ensure_pipe_connected()) return;

    StatePacket sp = {};
    sp.magic = SSBU_IPC_STATE_MAGIC;
    sp.version = SSBU_IPC_VERSION;
    sp.size = static_cast<uint16_t>(sizeof(StatePacket));
    sp.flags = g_base_flags;
    sp.frame = g_frame_counter++;
    sp.match_state = query_match_state_locked(c);
    sp.winner_port = -1;
    sp.worker_id = g_worker_id;
    sp.match_id = g_match_id;
    sp.stage_id = ld32(kMatchBlockAddr + 0x420ULL);

    uint8_t active = 0;
    for (uint32_t i = 0; i < SSBU_IPC_NUM_PORTS; ++i) {
        SlotTrack& pt = g_slots[i];
        if (pt.boma) {
            if (refresh_state) {
                ControllerSnapshot ctrl_keep = pt.state.ctrl;
                uint32_t flags_keep[SSBU_IPC_CMD_FLAG_CATS];
                for (uint32_t k = 0; k < SSBU_IPC_CMD_FLAG_CATS; ++k) flags_keep[k] = pt.state.cmd_flags[k];
                read_fighter_state(c, pt.boma, pt);
                pt.state.ctrl = ctrl_keep;
                for (uint32_t k = 0; k < SSBU_IPC_CMD_FLAG_CATS; ++k) pt.state.cmd_flags[k] = flags_keep[k];
            }
            active++;
        } else {
            std::memset(&pt.state, 0, sizeof(pt.state));
            pt.state.fighter_id = -1;
            pt.state.entry_id = -1;
        }
        sp.players[i] = pt.state;
    }
    sp.num_ports = active;

    if (sp.match_state == SSBU_MATCH_RESULTS) {
        uint64_t mgr = get_fighter_manager();
        uint8_t s0 = sp.players[0].stocks;
        uint8_t s1 = sp.players[1].stocks;
        if (mgr) {
            s0 = read_stocks_for_entry(mgr, 0);
            s1 = read_stocks_for_entry(mgr, 1);
            sp.players[0].stocks = s0;
            sp.players[1].stocks = s1;
        }
        int8_t win = -1;
        if (s0 > s1) win = 0;
        else if (s1 > s0) win = 1;
        else if (sp.players[0].status_id == 181 && sp.players[1].status_id != 181) win = 1;
        else if (sp.players[1].status_id == 181 && sp.players[0].status_id != 181) win = 0;
        sp.winner_port = win;
        if (!g_results_sent) {
            char wbuf[160];
            std::snprintf(wbuf, sizeof(wbuf),
                          "[bridge] results match=%u: stocks=(%u,%u) status=(%d,%d) winner=%d",
                          sp.match_id, s0, s1, sp.players[0].status_id, sp.players[1].status_id,
                          static_cast<int>(win));
            log_msg(wbuf);
            char sbuf[256];
            std::snprintf(sbuf, sizeof(sbuf),
                          "[bridge] rstick_diag api=%d p0(nz=%u max=%.3f) p1(nz=%u max=%.3f)",
                          g_get_raw_rstick ? 1 : 0,
                          g_slots[0].rstick_nz, g_slots[0].rstick_max,
                          g_slots[1].rstick_nz, g_slots[1].rstick_max);
            log_msg(sbuf);
        }
    }

    if (!pipe_write_all(&sp, sizeof(sp))) {
        log_msg("[bridge] IPC write failed; closing pipe");
        close_pipe();
        return;
    }

    ActionPacket ap = {};
    if (!pipe_read_all(&ap, sizeof(ap))) {
        log_msg("[bridge] IPC read failed; closing pipe");
        close_pipe();
        return;
    }
    if (ap.magic != SSBU_IPC_ACTION_MAGIC || ap.version != SSBU_IPC_VERSION || ap.size != sizeof(ActionPacket)) {
        log_msg("[bridge] IPC ActionPacket header mismatch; ignoring frame");
        g_has_next_action = false;
        return;
    }
    if (ap.frame != sp.frame) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "[bridge] ActionPacket frame mismatch (expected %u, got %u); ignoring",
                      sp.frame, ap.frame);
        log_msg(buf);
        g_has_next_action = false;
        return;
    }
    if (ap.flags & SSBU_ACTION_FLAG_SHUTDOWN) {
        log_msg("[bridge] shutdown requested by IPC client");
        close_pipe();
        ExitProcess(0);
    }
    if (ap.flags & SSBU_ACTION_FLAG_RESET_MATCH) {
        log_msg("[bridge] SSBU_ACTION_FLAG_RESET_MATCH is reserved/unimplemented; ignoring");
    }
    g_next_action = ap;
    g_has_next_action = true;
    if (sp.match_state == SSBU_MATCH_RESULTS) g_results_sent = true;
}

// ---------------------------------------------------------------------------
// Input-source getter hooks (override applied before native flick/trigger update)
// ---------------------------------------------------------------------------
bool lookup_override_for_input(uint64_t in_obj, PortAction* out, bool* grounded = nullptr) {
    bool hit = false;
    AcquireSRWLockExclusive(&g_lock);
    if (g_has_next_action && in_obj) {
        for (uint32_t i = 0; i < SSBU_IPC_NUM_PORTS; ++i) {
            if (g_slots[i].in_obj == in_obj) {
                const PortAction& act = g_next_action.players[i];
                if (act.mode == SSBU_CTRL_OVERRIDE) {
                    *out = act;
                    hit = true;
                    if (grounded) *grounded = g_slots[i].state.on_ground != 0;
                }
                break;
            }
        }
    }
    ReleaseSRWLockExclusive(&g_lock);
    return hit;
}

void on_input_get_stick(Ctx* c, void*) {
    PortAction act;
    bool grounded = false;
    if (lookup_override_for_input(c->x[0], &act, &grounded)) {
        float sx, sy;
        if (grounded && cstick_active(act)) { sx = act.cstick_x; sy = act.cstick_y; }
        else effective_stick(act, &sx, &sy);
        set_q0_floats(c, sx, sy, 0.0f, 0.0f);
        return;
    }
    if (g_in_stick_orig) g_in_stick_orig(c);
}

void on_input_get_sub(Ctx* c, void*) {
    uint64_t in_obj = c->x[0];
    PortAction act;
    if (lookup_override_for_input(in_obj, &act)) {
        set_q0_floats(c, act.cstick_x, act.cstick_y, 0.0f, 0.0f);
        return;
    }
    if (g_in_sub_orig) g_in_sub_orig(c);
    float sub[4] = {};
    std::memcpy(sub, &c->v[0], sizeof(sub));
    AcquireSRWLockExclusive(&g_lock);
    bool matched = false;
    for (uint32_t i = 0; i < SSBU_IPC_NUM_PORTS; ++i) {
        if (in_obj && g_slots[i].in_obj == in_obj) {
            g_slots[i].sub_calls += 1;
            g_slots[i].raw_sub_x = sub[0];
            g_slots[i].raw_sub_y = sub[1];
            g_slots[i].has_raw_sub = true;
            if (sub[0] > 0.25f || sub[0] < -0.25f || sub[1] > 0.25f || sub[1] < -0.25f) {
                g_slots[i].sub_nz += 1;
            }
            matched = true;
            break;
        }
    }
    if (!matched) g_slots[0].sub_unmatched += 1;
    ReleaseSRWLockExclusive(&g_lock);
    if ((sub[0] > 0.25f || sub[0] < -0.25f || sub[1] > 0.25f || sub[1] < -0.25f) &&
        env_flag_on("SSBU_BRIDGE_LOG_SUB")) {
        char b[160];
        std::snprintf(b, sizeof(b), "[bridge] raw_sub in_obj=%#llx sub=(%.3f, %.3f)",
                      (unsigned long long)in_obj, sub[0], sub[1]);
        log_msg(b);
    }
}

void on_input_get_buttons(Ctx* c, void*) {
    PortAction act;
    if (lookup_override_for_input(c->x[0], &act)) {
        c->x[0] = static_cast<uint64_t>(logical_to_raw_buttons(effective_buttons(act)));
        return;
    }
    if (g_in_btn_orig) g_in_btn_orig(c);
}

void on_input_get_raw_stick(Ctx* c, void*) {
    PortAction act;
    bool grounded = false;
    if (lookup_override_for_input(c->x[0], &act, &grounded)) {
        float sx, sy;
        if (grounded && cstick_active(act)) { sx = act.cstick_x; sy = act.cstick_y; }
        else effective_stick(act, &sx, &sy);
        set_q0_floats(c, sx, sy, 0.0f, 0.0f);
        return;
    }
    if (g_in_raw_orig) g_in_raw_orig(c);
}

void on_update_air_kind(Ctx* c, void*) {
    uint64_t obj = c->x[0];
    uint64_t p = obj ? ld64(obj + kCtrlPOff) : 0;
    PortAction act;
    bool hit = false;
    AcquireSRWLockExclusive(&g_lock);
    if (g_has_next_action && obj) {
        for (uint32_t i = 0; i < SSBU_IPC_NUM_PORTS; ++i) {
            if (g_slots[i].obj == obj) {
                const PortAction& a = g_next_action.players[i];
                if (a.mode == SSBU_CTRL_OVERRIDE && cstick_active(a)) {
                    act = a;
                    hit = true;
                }
                break;
            }
        }
    }
    ReleaseSRWLockExclusive(&g_lock);
    float oldx = 0.0f, oldy = 0.0f;
    if (hit && p) {
        oldx = ldf32(p + 0x10);
        oldy = ldf32(p + 0x14);
        stf32(p + 0x10, act.cstick_x);
        stf32(p + 0x14, act.cstick_y);
    }
    if (g_air_kind_orig) g_air_kind_orig(c);
    if (hit && p) {
        stf32(p + 0x10, oldx);
        stf32(p + 0x14, oldy);
        if (env_flag_on("SSBU_BRIDGE_LOG_AIR")) {
            char b[200];
            std::snprintf(b, sizeof(b), "[bridge] airkind kind=%d ax=%.2f ay=%.2f main=%.2f %.2f sub=%.2f %.2f",
                          obj ? ld32(obj + 0x624) : -1, obj ? ldf32(obj + 0x65c) : 0.f,
                          obj ? ldf32(obj + 0x660) : 0.f, oldx, oldy,
                          act.cstick_x, act.cstick_y);
            log_msg(b);
        }
    }
}

void on_input_update(Ctx* c, void*) {
    uint64_t p = c->x[0];
    if (g_input_update_orig) g_input_update_orig(c);
    if (!p) return;
    bool hit = false;
    float csx = 0.0f, csy = 0.0f;
    AcquireSRWLockExclusive(&g_lock);
    if (g_has_next_action) {
        for (uint32_t i = 0; i < SSBU_IPC_NUM_PORTS; ++i) {
            if (g_slots[i].input_p == p) {
                const PortAction& act = g_next_action.players[i];
                if (act.mode == SSBU_CTRL_OVERRIDE) {
                    csx = act.cstick_x;
                    csy = act.cstick_y;
                    hit = true;
                }
                break;
            }
        }
    }
    ReleaseSRWLockExclusive(&g_lock);
    float p40x = ldf32(p + 0x40), p40y = ldf32(p + 0x44);
    float p50x = ldf32(p + 0x50), p50y = ldf32(p + 0x54);
    if (!hit) {
        AcquireSRWLockExclusive(&g_lock);
        for (uint32_t i = 0; i < SSBU_IPC_NUM_PORTS; ++i) {
            if (g_slots[i].input_p == p) {
                g_slots[i].upd_calls += 1;
                if (p40x > 0.25f || p40x < -0.25f || p40y > 0.25f || p40y < -0.25f) {
                    g_slots[i].upd_p40_nz += 1;
                    if (!g_slots[i].has_raw_sub) {
                        g_slots[i].raw_sub_x = p40x;
                        g_slots[i].raw_sub_y = p40y;
                        g_slots[i].has_raw_sub = true;
                    }
                }
                if (p50x > 0.25f || p50x < -0.25f || p50y > 0.25f || p50y < -0.25f) {
                    g_slots[i].upd_p50_nz += 1;
                }
                break;
            }
        }
        ReleaseSRWLockExclusive(&g_lock);
    }
    if (hit) {
        stf32(p + 0x40, csx);
        stf32(p + 0x44, csy);
    }
}

// ---------------------------------------------------------------------------
// Per-frame hooks
// ---------------------------------------------------------------------------
void on_frame_line(Ctx* c, void* /*user*/) {
    AcquireSRWLockExclusive(&g_lock);
    resolve_symbols_once(c);

    uint64_t agent = c->x[0];
    uint64_t boma = agent ? ld64(agent + kAgentBomaOff) : 0;
    if (!boma || (ld32(boma + kBomaKindWordOff) >> 28) != 0u) {
        ReleaseSRWLockExclusive(&g_lock);
        if (g_frame_line_orig) g_frame_line_orig(c);
        return;
    }

    uint64_t obj = ld64(boma + kCtrlObjBomaOff);
    int32_t slot = -1;
    for (int32_t i = 0; i < static_cast<int32_t>(SSBU_IPC_NUM_PORTS); ++i) {
        if (g_slots[i].boma == boma || (obj && g_slots[i].obj == obj)) { slot = i; break; }
    }
    if (slot < 0) slot = get_entry_id_for_boma(c, boma);

    if (slot >= 0 && slot < static_cast<int32_t>(SSBU_IPC_NUM_PORTS) &&
        g_state_captured && g_slots[slot].done_this_frame) {
        exchange_ipc_frame(c, true);
        reset_frame_flags();
    }

    if (!g_state_captured) prepare_frame(c);

    if (slot >= 0 && slot < static_cast<int32_t>(SSBU_IPC_NUM_PORTS)) {
        SlotTrack& pt = g_slots[slot];
        pt.boma = boma;
        pt.obj = obj;
        pt.in_obj = obj ? ld64(obj + kCtrlInObjOff) : 0;
        pt.input_p = obj ? ld64(obj + kCtrlPOff) : 0;
        pt.entry_id = slot;
        pt.seen_this_frame = true;
        read_ctrl_and_flags(c, pt.boma, pt.obj, pt.state);
        if (g_get_raw_rstick) {
            int rx = 0, ry = 0;
            if (g_get_raw_rstick(static_cast<uint32_t>(slot), &rx, &ry)) {
                float rfx = static_cast<float>(rx) / 32767.0f;
                float rfy = static_cast<float>(ry) / 32767.0f;
                if (rfx > 1.0f) rfx = 1.0f; else if (rfx < -1.0f) rfx = -1.0f;
                if (rfy > 1.0f) rfy = 1.0f; else if (rfy < -1.0f) rfy = -1.0f;
                float am = (rfx < 0.0f ? -rfx : rfx);
                float amy = (rfy < 0.0f ? -rfy : rfy);
                if (amy > am) am = amy;
                if (am > pt.rstick_max) pt.rstick_max = am;
                if (am > 0.2f) pt.rstick_nz += 1;
                bool is_override = g_has_next_action &&
                                   g_next_action.players[slot].mode == SSBU_CTRL_OVERRIDE;
                if (!is_override &&
                    pt.state.ctrl.cstick_x == 0.0f && pt.state.ctrl.cstick_y == 0.0f) {
                    pt.state.ctrl.cstick_x = rfx;
                    pt.state.ctrl.cstick_y = rfy;
                }
            }
        }
        if (pt.has_raw_sub &&
            pt.state.ctrl.cstick_x == 0.0f && pt.state.ctrl.cstick_y == 0.0f) {
            pt.state.ctrl.cstick_x = pt.raw_sub_x;
            pt.state.ctrl.cstick_y = pt.raw_sub_y;
        }
        pt.has_raw_sub = false;
    }

    if (g_frame_line_orig) g_frame_line_orig(c);

    if (slot >= 0 && slot < static_cast<int32_t>(SSBU_IPC_NUM_PORTS)) {
        g_slots[slot].done_this_frame = true;
    }

    ReleaseSRWLockExclusive(&g_lock);
}

void on_frame_end(Ctx* c, void* /*user*/) {
    if (g_frame_end_orig) g_frame_end_orig(c);
    if (!g_match_started) return;
    AcquireSRWLockExclusive(&g_lock);
    resolve_symbols_once(c);
    if (g_state_captured) {
        /* Exchange once per logic frame, after both fighters' status scripts have run:
         * StatePacket = {state_after_frame_t, observed_input_during_frame_t}. */
        exchange_ipc_frame(c, true);
        reset_frame_flags();
    } else if (!g_results_sent) {
        uint8_t ms = query_match_state_locked(c);
        bool any_boma = g_slots[0].boma || g_slots[1].boma;
        if (ms == SSBU_MATCH_RESULTS && any_boma) {
            exchange_ipc_frame(c, false);
            g_results_sent = true;
        }
    }
    ReleaseSRWLockExclusive(&g_lock);
}

}  // namespace

extern "C" MOD_EXPORT void mod_init(const HookApi* api) {
    g_api = api;
    const char* wid = std::getenv("SSBU_WORKER_ID");
    g_worker_id = (wid && *wid) ? static_cast<uint32_t>(std::strtoul(wid, nullptr, 10)) : 0u;

    const char* ep = std::getenv("SSBU_IPC_ENDPOINT");
    if (ep && *ep) {
        std::snprintf(g_pipe_name, sizeof(g_pipe_name), "%s", ep);
        g_endpoint_explicit = true;
    } else {
        std::snprintf(g_pipe_name, sizeof(g_pipe_name), "%s%u", SSBU_IPC_PIPE_PREFIX, g_worker_id);
    }

    if (env_flag_on("SSBU_HEADLESS"))         g_base_flags |= SSBU_STATE_FLAG_HEADLESS;
    if (env_flag_on("SSBU_FFW"))              g_base_flags |= SSBU_STATE_FLAG_FAST_FORWARD;
    if (env_flag_on("SSBU_NORMALIZE_AMIIBO")) g_base_flags |= SSBU_STATE_FLAG_NORMALIZED_AMIIBO;

    HMODULE self = GetModuleHandleA(nullptr);
    if (self) {
        g_get_raw_rstick = reinterpret_cast<GetRawRstickFn>(
            GetProcAddress(self, "ssbu_rt_get_raw_rstick"));
    }

    int frame_id = api->install_name(kSymFrameLine, on_frame_line, nullptr, &g_frame_line_orig);
    if (!frame_id) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "[bridge] FAILED to hook %s: %s", kSymFrameLine, api->error());
        log_msg(buf);
        return;
    }
    int exec_id = 0;
    int end_id = api->install(kFrameEndAddr, on_frame_end, nullptr, &g_frame_end_orig);
    int stick_id = api->install(kInputGetStickAddr, on_input_get_stick, nullptr, &g_in_stick_orig);
    int sub_id = api->install(kInputGetSubAddr, on_input_get_sub, nullptr, &g_in_sub_orig);
    int btn_id = api->install(kInputGetBtnAddr, on_input_get_buttons, nullptr, &g_in_btn_orig);
    int raw_id = api->install(kInputGetRawAddr, on_input_get_raw_stick, nullptr, &g_in_raw_orig);
    int update_id = api->install(kInputUpdateAddr, on_input_update, nullptr, &g_input_update_orig);
    int airkind_id = api->install(kUpdateAirKindAddr, on_update_air_kind, nullptr, &g_air_kind_orig);

    char buf[420];
    std::snprintf(buf, sizeof(buf),
                  "[bridge] initialized (worker=%u, pipe=%s, flags=0x%x, rstick_api=%d, hooks frame=%d exec=%d end=%d stick=%d sub=%d btn=%d raw=%d update=%d air=%d)",
                  g_worker_id, g_pipe_name, g_base_flags, g_get_raw_rstick ? 1 : 0, frame_id, exec_id, end_id,
                  stick_id, sub_id, btn_id, raw_id, update_id, airkind_id);
    log_msg(buf);
}
