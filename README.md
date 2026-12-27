# Super Smash Bros. Ultimate Ganondorf AI

A neural network agent trained to play Ganondorf in *Super Smash Bros. Ultimate* on Final Destination and Battlefield using level 9 CPU gameplay imitation, human replay fine-tuning, and Recurrent PPO self-play. It has a 12 frame delay for reading the opponent's state (to mirror human reaction time) and a 0 frame delay for reading its own state. 

At its current milestone (`pC7 u80`), the model achieves a **95% win rate** (1.57× damage ratio) against Level 9 Ganondorf CPUs across unseen seeds (95% combined, 38–2), and **80% (16–4)** against 5 Level 9 opponents (including a **12–0** sweep vs. Lucina, Roy, and Ike).

However, it has not been tested against characters with projectiles, and projectiles are not encoded in the feature vector.

https://github.com/user-attachments/assets/86cea2be-df45-4633-a5ca-ab3e8436c1ec

*playing against me (at)*

---

## Architecture

The model is a ~2M-parameter (~8.5 MB) recurrent actor-critic network.

```mermaid
flowchart LR
    A[Gamestate Features<br/>54 Continuous + Discrete Embeddings<br/>+ Previous Action] --> B[Frame Encoder]
    B --> C[2-Layer GRU Trunk<br/>384 Hidden Units]
    C --> D[Button Head<br/>9 Combos]
    D --> E[Conditioned Stick Heads<br/>Main Stick Clusters + C-Stick]
    C -.->|RL Training Only| F[Value Head / Critic]
```

- **Frame Encoder:** Projects continuous physics/geometry features and discrete embeddings into a single per-frame representation.
- **GRU Trunk:** 2 stacked GRU layers (384 hidden units per layer) that track short-term gameplay context such as momentum, move startup, hitstun, and offstage timing.
- **Autoregressive Controller Head:** Predicts the button combo first, then conditions the main-stick and C-stick predictions on the chosen button so coupled inputs (like directional attacks, tilts, and recoveries) stay coordinated.
- **Critic Head (RL only):** Predicts state value $V(s_t)$ from the GRU output during PPO updates.

---

## Gamestate Features

Each frame is encoded from the agent's perspective with **split reaction delay**—**0 frames** on self state (proprioception) and **12 frames (~200 ms)** on opponent state to prevent superhuman frame-1 reactions.

- **Continuous Features (54 total):**
  - *Self & Opponent (20 each):* Position `(x, y)`, velocity `(vx, vy)`, damage %, stocks, shield HP, action/motion frame counters, jumps remaining, facing direction, grounded/offstage/platform/invulnerable flags, hitlag, cancel window (IASA), hitstun, and shieldstun.
  - *Relative & Stage Geometry (8):* Relative `(dx, dy)`, distance, distance to stage edges, height above floor, and distance to the bottom blastzone.
  - *Platform Geometry (6):* Platform occupancy, distance to nearest platform edge, height above current surface, and Battlefield layout flags.
- **Discrete Embeddings:** Self and opponent `status_id`, `motion_kind`, fighter IDs, stage ID, and the previous frame's controller action (`prev_btn`, `prev_main`, `prev_cstick`).

---

## Pipeline

1. **Imitation Learning (Behavioral Cloning):** Pretrained on ~2,200 Level 9 Ganondorf vs. Ganondorf CPU matches to learn basic movement, attacks, and recovery.
2. **Initial RL League:** Trained with Recurrent PPO against Level 9 CPUs and earlier checkpoints.
3. **Human Replay Fine-Tuning:** Recorded ~30 matches of myself playing against the model and fine-tuned on winning human replays (mixed 50/50 with BC data) to inject human shielding, spacing, and ledge habits.
4. **RL Until Plateau:** Continued PPO training until performance leveled off.
5. **Gameplay Review & Flaw Identification:** Watched live matches and playtested against the model to spot exploitable habits:
   - Frequent self-destructs (SDs)
   - Predictable ledge exits (~90% frame-1 getup attack)
   - No exposure to passive opponents who stand still and bait
   - Empty-air Forward Smash spam loops
   - Inability to counter moves CPUs rarely use (e.g., Wizard's Foot / Down-B spam)
6. **Policy & Reward Adjustments:** Tuned training to break bad habits (ledge-specific entropy boost, harsher SD penalty, escalating penalties for consecutive whiffed smashes and repeated ledge attacks, and ledge-weighted human fine-tuning).
7. **Targeted Custom Opponents:** Added specialized opponents to the training pool to directly punish weak points:
   - **`patient_bot`:** A scripted opponent that holds mid-range spacing, stands still to bait empty smashes, and actively ledge-traps/punishes getup attacks.
   - **Cold-Start Exploiter:** A separate RL agent trained from scratch against a frozen copy of the main model to discover and abuse hidden cheese tactics.
8. **League Scaling:** Continued PPO training against a mix of Level 9 CPUs, Prioritized Fictitious Self-Play (PFSP) snapshots, and `patient_bot` until plateau.
9. **Iterate:** Repeat from step 5.

---

## Reinforcement Learning Policy

Training runs multiple headless matches in parallel and PPO in PyTorch to update the model between rounds:

- **Learning in Short Clips:** Matches are split into ~2-second (128-frame) chunks while carrying the model's memory forward across chunks, helping it connect early positioning mistakes to losing a stock later.
- **Staying Grounded (Anchor Checkpoint):** The AI is gently tethered to a frozen copy of an earlier, well-behaved version of itself. This lets it improve without forgetting basic recovery, movement, or human-like neutral.
- **Entropy Bonus:** Button presses and stick movements are kept varied separately and only on frames where the character can actually act (ignoring hitstun/hitlag). While hanging on the ledge, the model is nudged to try different options more often so it learns real ledge mixups.
- **Smart Matchmaking (Self-Play Pool):** Alongside Level 9 CPUs and custom bots, the AI plays against saved snapshots of its past self. It automatically faces the past versions it struggles against most often, mixed with current mirror matches.
- **Rewards & Penalties:**
  - *Core:* Rewards dealing damage (tapered on huge single hits so it values combos instead of just fishing for stray smashes), taking stocks, and winning—and penalizes taking damage or losing stocks.
  - *Anti-Exploit:* Extra penalties for self-destructing, whiffing multiple smash attacks in a row, stalling, and (temporarily) repeating ledge getup attacks until those habits disappeared.

---

## libultimate

[`libultimate`](https://github.com/aiden10/libultimate) is a custom Python library built to interface with the emulator over IPC, enabling:
- Reading structured per-frame `GameState` packets (positions, velocities, statuses, hitstun, shield HP, stocks, stage geometry).
- Programmatically navigating menus and launching deterministic, seeded matches.
- Overriding per-port controller inputs in real time (`ControlMode.OVERRIDE`) for live human play, windowed CPU spectating, and headless fast-forward parallel RL workers.
- Recording and validating live matches as `.npz` replays for imitation learning and analysis.

## Setup

### Requirements

- **OS:** Windows 10/11 (not tested on MacOS or Linux).
- **Python:** 3.10+.
- **Emulator:** A working **OpenSmash-Ultimate** build (`build/ssbu.exe`, *Super Smash Bros. Ultimate* v13.0.5) located alongside this repo at `../OpenSmash-Ultimate/`.
- **Native Bridge Mods:** `mods/bridge_mod.dll` (and `mods/headless_patch.dll` for headless runs)
- **Model Files:** A matching checkpoint pair (`.pt` and `.onnx`) under `checkpoints/` (e.g., `checkpoints/phase_c7_plat_ledge/rl_eval_upd0080.pt` and `.onnx`).

### Build the Native Bridge Mods

The C++ source for the required DLLs lives in `native_bridge/`. Build them using OpenSmash-Ultimate's `build_mod.py` helper (from inside `../OpenSmash-Ultimate/`):

```powershell
python ssbu-recomp\fighter_sdk\tools\build_mod.py ..\ssbu-ai\native_bridge\bridge_mod.cpp ..\ssbu-ai\mods
python ssbu-recomp\fighter_sdk\tools\build_mod.py ..\ssbu-ai\native_bridge\headless_patch.cpp ..\ssbu-ai\mods
```

This compiles `bridge_mod.dll` (required IPC bridge) and `headless_patch.dll` into `ssbu-ai/mods/`.

### Install Python Dependencies

```bash
pip install -r requirements.txt
```

---

## Playing Against the Model

Matches run through `src/eval_live.py` using the exported `.onnx` model.

### Play as Human (P2) vs. AI (P1)

```bash
# Final Destination
python -m src.eval_live \
  --checkpoint checkpoints/phase_c7_plat_ledge/rl_eval_upd0080.pt \
  --onnx-path checkpoints/phase_c7_plat_ledge/rl_eval_upd0080.onnx \
  --fighter ganon --opponent ganon --stage end \
  --human --agent-port 0 --self-delay 0 --opp-delay 12 --matches 3
```

* Use `--stage battle_field` to play on Battlefield.
* Add `--record-dir data/human_replays` to save your matches as `.npz` replays.
* Add `--tag2 1` to select your in-game Smash name tag for Player 2.

### Watch AI vs. Level 9 CPU

```bash
python -m src.eval_live \
  --checkpoint checkpoints/phase_c7_plat_ledge/rl_eval_upd0080.pt \
  --onnx-path checkpoints/phase_c7_plat_ledge/rl_eval_upd0080.onnx \
  --fighter ganon --opponent ganon --cpu-level 9 --stage battle_field \
  --windowed --agent-port 0 --self-delay 0 --opp-delay 12 --matches 3
```

* Swap `--opponent ganon` for `lucina`, `roy`, `ike`, or `captain` to watch other matchups.
````[cite: 1]
