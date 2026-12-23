"""libultimate: Python client for the OpenSmash-Ultimate native ControlModule bridge."""
from .controller import Controller, ControllerAction, make_action_packet
from .gamestate import (
    ActionFlags,
    ActionState,
    Button,
    ControlMode,
    ControllerState,
    GameState,
    MatchState,
    PlayerState,
    SituationKind,
    Stage,
    STAGE_ID_MAP,
    STAGE_NAME_BY_ID,
    StateFlags,
    pack_state_packet,
    unpack_state_packet,
)
import sys

if sys.platform == "win32":
    from .console import (
        Console, MatchRecord, build_debug_match, default_menu_sequence,
        default_multi_menu_sequence, run_match,
    )
from .replay import (
    ReplayValidationError, compare_replay_states, decode_control_arrays,
    episode_from_states, load_raw_episode, make_replay_policy,
    save_raw_episode, summarize_episode, validate_raw_episode,
)

__all__ = [
    "Console",
    "Controller",
    "ControllerAction",
    "ControllerState",
    "GameState",
    "PlayerState",
    "Button",
    "ControlMode",
    "MatchState",
    "ActionFlags",
    "ActionState",
    "SituationKind",
    "Stage",
    "STAGE_ID_MAP",
    "STAGE_NAME_BY_ID",
    "StateFlags",
    "MatchRecord",
    "build_debug_match",
    "default_menu_sequence",
    "default_multi_menu_sequence",
    "ReplayValidationError",
    "compare_replay_states",
    "decode_control_arrays",
    "episode_from_states",
    "load_raw_episode",
    "make_replay_policy",
    "save_raw_episode",
    "summarize_episode",
    "validate_raw_episode",
    "make_action_packet",
    "pack_state_packet",
    "unpack_state_packet",
    "run_match",
]
