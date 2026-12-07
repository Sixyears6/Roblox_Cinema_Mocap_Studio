# Workspace Code Hygiene Rules (Roblox Cinema Mocap Studio)

## 1. File Size & Modularity Limits
- **Hard ceiling:** Keep every new module under **600 lines** (and never grow existing files past **800 lines** when refactoring).
- **No monolith dumping:** Never add new subsystems, exporters, filters, or UI tabs directly into `app.js`, `server.py`, or `rig_solver.js`. Create a focused ES module / Python module instead and wire only thin calls from the entry point.
- **Single Source of Truth:** All R15 rig dimensions, bone lengths, joint maps, and anatomical limits MUST live in `rig_config.json`. Never hardcode duplicate constants across JS/Python files.

## 2. Token-Efficient Editing Protocol
- Never read entire large files (`app.js`, `server.py`, `rsi_engine.py`, `motion_filters.py`) when fixing a localized bug. Use symbol/grep search and read only the target function +/- 40 lines.
- Touch at most **2–3 related files** per task. Keep structural refactors in separate commits from feature additions or math bug fixes.

## 3. 3D Rig & Mocap Invariants
- Never modify child limb `position` (detach from parent socket) during pose solving; limbs only rotate via normalized unit `quaternion`.
- Always verify pole-vector sign convention (`+Z = FRONT` in Three.js R15): knees bend forward (`+Z`), elbows stick backward (`-Z`, so front pole is negated).
- Always run `python tests/run_all_tests.py` after modifying solver, filter, tracker, or backend pipeline files.
