/* ipc_protocol.h - Lock-step binary IPC structs shared by native_bridge and libultimate.
 *
 * All multi-byte fields are little-endian (native x86-64 Windows). Every struct is packed
 * with natural 4-byte alignment so C, C++, and Python `struct`/`ctypes` layouts match
 * byte-for-byte with zero hidden padding.
 *
 * Protocol flow (1 engine logic frame == 1 Python step):
 *   1. During engine frame t the bridge observes each fighter's ControlModule input
 *      (the input consumed by frame t) before that fighter's status scripts run.
 *   2. At the end of frame t the bridge captures the post-update fighter state (state
 *      after both fighters' status scripts of frame t have run) and sends one
 *      StatePacket[t] = {state_after_frame_t, observed_input_during_frame_t}.
 *   3. Python reads StatePacket[t], runs policy inference (or passthrough logic), and
 *      replies with one ActionPacket echoing `StatePacket.frame`.
 *   4. The returned ActionPacket is applied on engine frame t+1 BEFORE the engine's
 *      input/flick update and before fighter status scripts consume ControlModule.
 *
 * Causal alignment for zero-delay BC (reaction_delay_frames = 0):
 *   obs = StatePacket[t].state (state at start of frame t+1),
 *   prev_action = StatePacket[t].players[*].ctrl (input of frame t),
 *   target = StatePacket[t+1].players[*].ctrl (input of frame t+1).
 */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define SSBU_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define SSBU_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

#define SSBU_IPC_VERSION         2u
#define SSBU_IPC_STATE_MAGIC     0x55534253u /* "SBSU" LE */
#define SSBU_IPC_ACTION_MAGIC    0x54434153u /* "SACT" LE */
#define SSBU_IPC_NUM_PORTS       2u
#define SSBU_IPC_CMD_FLAG_CATS   4u
#define SSBU_IPC_DEFAULT_PIPE    "\\\\.\\pipe\\ssbu_ipc_0"
#define SSBU_IPC_PIPE_PREFIX     "\\\\.\\pipe\\ssbu_ipc_"

/* Logical 5-bit ControlModule button bitmask (matches src/constants.py). */
enum SsbuButtonBits {
    SSBU_BTN_ATTACK   = 1u << 0, /* 1  */
    SSBU_BTN_SPECIAL  = 1u << 1, /* 2  */
    SSBU_BTN_JUMP     = 1u << 2, /* 4  */
    SSBU_BTN_GUARD    = 1u << 3, /* 8  */
    SSBU_BTN_GRAB     = 1u << 4, /* 16 */
    SSBU_BTN_MASK_ALL = 0x1Fu
};

/* High-level match lifecycle state reported in StatePacket.match_state. */
enum SsbuMatchState {
    SSBU_MATCH_MENU      = 0,
    SSBU_MATCH_COUNTDOWN = 1,
    SSBU_MATCH_IN_GAME   = 2,
    SSBU_MATCH_RESULTS   = 3
};

/* Per-port input injection mode sent in ActionPacket.players[i].mode. */
enum SsbuControlMode {
    SSBU_CTRL_PASSTHROUGH = 0, /* Keep CPU / Amiibo / human ControlModule state */
    SSBU_CTRL_OVERRIDE    = 1  /* Replace ControlModule state with PortAction payload */
};

/* Bit flags for StatePacket.flags. */
enum SsbuStateFlags {
    SSBU_STATE_FLAG_NONE              = 0u,
    SSBU_STATE_FLAG_HEADLESS          = 1u << 0,
    SSBU_STATE_FLAG_FAST_FORWARD      = 1u << 1,
    SSBU_STATE_FLAG_NORMALIZED_AMIIBO = 1u << 2,
    SSBU_STATE_FLAG_SYMBOLS_READY     = 1u << 3
};

/* Bit flags for ActionPacket.flags. */
enum SsbuActionFlags {
    SSBU_ACTION_FLAG_NONE        = 0u,
    SSBU_ACTION_FLAG_SHUTDOWN    = 1u << 0, /* Request clean engine exit */
    SSBU_ACTION_FLAG_RESET_MATCH = 1u << 1  /* Reserved / not implemented: callers must not rely on it */
};

#pragma pack(push, 1)

/* Observed logical ControlModule input snapshot for a single fighter. */
typedef struct ControllerSnapshot {
    float stick_x;   /* [-1.0, 1.0] */
    float stick_y;   /* [-1.0, 1.0] */
    float cstick_x;  /* [-1.0, 1.0] */
    float cstick_y;  /* [-1.0, 1.0] */
    uint8_t buttons; /* SsbuButtonBits (5-bit mask) */
    uint8_t pad[3];
} ControllerSnapshot;

/* Per-port fighter state snapshot (P1 = index 0, P2 = index 1). */
typedef struct FighterState {
    int32_t fighter_id;                        /* app::FighterKind ID (-1 if absent) */
    int32_t entry_id;                          /* Match entry/port index (-1 if absent) */
    uint64_t motion_kind;                      /* MotionModule::motion_kind (Hash40) */
    float x;                                   /* PostureModule::pos_x */
    float y;                                   /* PostureModule::pos_y */
    float vx;                                  /* KineticModule::get_sum_speed_x(-1) */
    float vy;                                  /* KineticModule::get_sum_speed_y(-1) */
    float percent;                             /* DamageModule::damage */
    float shield_hp;                           /* WorkModule shield health */
    int32_t status_id;                         /* StatusModule::status_kind */
    int32_t status_frame;                      /* Integer frame count in current status */
    float motion_frame;                        /* MotionModule::frame */
    float hitstun_frames;                      /* Remaining hitstun frames */
    float shieldstun_frames;                   /* Remaining shieldstun frames */
    uint8_t stocks;                            /* Remaining stocks (0..99) */
    uint8_t jumps_left;                        /* Remaining jumps */
    int8_t facing;                             /* -1 (left) or +1 (right) */
    uint8_t on_ground;                         /* 0 or 1 */
    uint8_t invulnerable;                      /* 0 or 1 */
    uint8_t is_offstage;                       /* Always 0 at IPC layer; derived in src/encoding.py from stage bounds */
    uint8_t is_amiibo;                         /* 0 or 1 */
    uint8_t situation_kind;                    /* StatusModule::situation_kind */
    uint8_t is_stop;                           /* StopModule::is_stop (hitlag / freeze) */
    uint8_t can_cancel;                        /* CancelModule::is_enable_cancel (IASA / cancel window) */
    uint8_t pad[2];                            /* Alignment padding */
    ControllerSnapshot ctrl;                   /* Observed ControlModule snapshot */
    uint32_t cmd_flags[SSBU_IPC_CMD_FLAG_CATS];/* Parsed ControlModule cmd flags (cat1..4) */
    uint32_t pad2;                             /* Keep 8-byte struct alignment */
} FighterState;

/* Engine -> Python packet sent once per logic frame. */
typedef struct StatePacket {
    uint32_t magic;                            /* SSBU_IPC_STATE_MAGIC */
    uint16_t version;                          /* SSBU_IPC_VERSION */
    uint16_t size;                             /* sizeof(StatePacket) */
    uint32_t flags;                            /* SsbuStateFlags bitmask */
    uint32_t frame;                            /* Monotonic frame index */
    uint8_t match_state;                       /* SsbuMatchState */
    uint8_t num_ports;                         /* Number of active fighters (0..2) */
    int8_t winner_port;                        /* 0, 1, or -1 if undecided */
    uint8_t reserved0;
    uint32_t stage_id;                         /* Raw engine stage ID (see gamestate.STAGE_ID_MAP) */
    uint32_t worker_id;                        /* SSBU_WORKER_ID */
    uint32_t match_id;                         /* Monotonic match number (increments on rematch) */
    FighterState players[SSBU_IPC_NUM_PORTS];  /* P1 = 0, P2 = 1 */
} StatePacket;

/* Per-port logical ControlModule override payload. */
typedef struct PortAction {
    uint8_t mode;    /* SsbuControlMode */
    uint8_t buttons; /* SsbuButtonBits (5-bit mask) */
    uint8_t pad[2];
    float stick_x;   /* [-1.0, 1.0] */
    float stick_y;   /* [-1.0, 1.0] */
    float cstick_x;  /* [-1.0, 1.0] */
    float cstick_y;  /* [-1.0, 1.0] */
} PortAction;

/* Python -> Engine packet returned once per StatePacket. */
typedef struct ActionPacket {
    uint32_t magic;                        /* SSBU_IPC_ACTION_MAGIC */
    uint16_t version;                      /* SSBU_IPC_VERSION */
    uint16_t size;                         /* sizeof(ActionPacket) */
    uint32_t frame;                        /* Echoed StatePacket.frame */
    uint32_t flags;                        /* SsbuActionFlags bitmask */
    PortAction players[SSBU_IPC_NUM_PORTS];/* P1 = 0, P2 = 1 */
} ActionPacket;

#pragma pack(pop)

SSBU_STATIC_ASSERT(sizeof(ControllerSnapshot) == 20, "ControllerSnapshot must be 20 bytes");
SSBU_STATIC_ASSERT(sizeof(FighterState) == 112, "FighterState must be 112 bytes");
SSBU_STATIC_ASSERT(sizeof(StatePacket) == 256, "StatePacket must be 256 bytes");
SSBU_STATIC_ASSERT(sizeof(PortAction) == 20, "PortAction must be 20 bytes");
SSBU_STATIC_ASSERT(sizeof(ActionPacket) == 56, "ActionPacket must be 56 bytes");

#ifdef __cplusplus
}
#endif
