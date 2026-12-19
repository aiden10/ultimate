// amiibo_norm.cpp - Opt-in Amiibo stat normalization hook for OpenSmash-Ultimate v13.0.5.
//
// Activated only when SSBU_NORMALIZE_AMIIBO=1.  Intended to neutralize hidden offensive /
// defensive / knockback stat multipliers on Amiibo-controlled fighters while keeping their
// trained behavior weights intact during Stage 1 Behavioral Cloning collection.
//
// SAFETY: In SSBU the AttackModule/DamageModule multiplier setters are also used by normal
// fighter mechanics (charge attacks, stale/fresh move scaling, heavy armor, Aura/rage/Arts,
// etc.), and there is no verified Amiibo marker available while OpenSmash's nn::nfp layer is
// still stubbed (runtime/hle_offline.c).  Clamping those setters globally corrupts normal
// fighters, so this mod currently refuses to install the clamps and logs why.  Once Amiibo
// .bin loading exists and a reliable fighter-is-Amiibo check is wired up, gate clamping on
// that check and never hook AttackModule::set_power_mul_status_impl (per-move status scaling).

#define _CRT_SECURE_NO_WARNINGS
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../../OpenSmash-Ultimate/ssbu-recomp/fighter_sdk/include/hook.h"

namespace {

constexpr const char* kSymSetPowerMul =
    "_ZN3app8lua_bind32AttackModule__set_power_mul_implEPNS_26BattleObjectModuleAccessorEf";
constexpr const char* kSymSetReactionMul =
    "_ZN3app8lua_bind35AttackModule__set_reaction_mul_implEPNS_26BattleObjectModuleAccessorEf";
constexpr const char* kSymSetDamageMul =
    "_ZN3app8lua_bind33DamageModule__set_damage_mul_implEPNS_26BattleObjectModuleAccessorEf";
constexpr const char* kSymSetDamageMul2nd =
    "_ZN3app8lua_bind37DamageModule__set_damage_mul_2nd_implEPNS_26BattleObjectModuleAccessorEf";
constexpr const char* kSymSetReactionMulDef =
    "_ZN3app8lua_bind35DamageModule__set_reaction_mul_implEPNS_26BattleObjectModuleAccessorEf";

const HookApi* g_api = nullptr;

inline void log_msg(const char* text) {
    if (g_api && g_api->log) g_api->log(text);
}

inline bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

}  // namespace

extern "C" MOD_EXPORT void mod_init(const HookApi* api) {
    g_api = api;
    if (!env_flag_on("SSBU_NORMALIZE_AMIIBO")) {
        log_msg("[amiibo_norm] disabled (set SSBU_NORMALIZE_AMIIBO=1 to enable)");
        return;
    }

    // No verified Amiibo-controlled-fighter predicate exists yet (nn::nfp is stubbed in the
    // runtime), and these same module setters drive ordinary fighter mechanics.  Installing
    // global clamps would alter Lv.9 CPU / human physics, so refuse to do so.
    log_msg("[amiibo_norm] requested but inactive: Amiibo detection is unavailable until "
            "nn::nfp Amiibo loading exists; normal fighters are left untouched");
    (void)kSymSetPowerMul;
    (void)kSymSetReactionMul;
    (void)kSymSetDamageMul;
    (void)kSymSetDamageMul2nd;
    (void)kSymSetReactionMulDef;
}
