# Data Source Rules

This document describes the human-facing policy for symbolic dataset generation.
The canonical machine-readable source is `resources/symbolic_spec.yaml`; this
Markdown file is a rule document only.

Each source row groups multiple English user queries that map to the same target
code.

```json
{"natural_language": ["..."], "target_code": ["..."]}
```

## Global Rules

- `natural_language` must be English.
- `target_code` must be a list of executable Python code lines.
- Tool calls should match `resources/tool_signature.json`.
- Python control flow and standard helpers such as `for`, `while`,
  `range`, `time.sleep`, `time.time`, and `input` may be used when the
  category requires them.
- Do not add report/print code unless reporting is part of the user request or
  the category explicitly requires it.
- Slightly imperfect user wording is allowed when the intent is still clear.
  Minor spelling or grammar noise can improve robustness, but it must not
  change direction, distance, timing, or control semantics.
- Avoid natural-language phrases that expose implementation details users are
  unlikely to say, such as `elapsed-time backtracking`, `duration-based
  backtracking`, or `timestamp return`. Prefer user-facing phrases such as
  `come back the same way`, `undo that`, `return to where you started`, or
  `for the same amount of time`.

## Navigation Commands

- Any string passed to `client_thread_on(command=...)` must be borrowed from
  `resources/sources/direct_navigation/interndata_n1_r2r_train_instructions.txt`.
- The borrowed command must also appear in the user-facing `natural_language`.
- Do not use placeholder route text such as `follow a route` or `follow route 3`.
- `client_thread_off()` should be used only when controlling or canceling a
  high-level navigation thread.
- `navigation_with_stop` is a special stop category: every row must call both
  `avoid_api_stop()` and `client_thread_off()`.
- Keyboard-control and low-level motion loops that only use `avoid_api_move()`
  should exit with `avoid_api_stop()` and `break`, without `client_thread_off()`.

## Diversity And Balance

- Keep symbolic surface-form diversity in `symbolic_spec.yaml`; do not rely on
  AI paraphrase expansion.
- Time units should vary across forms such as `seconds`, `sec`, and `s`.
- Sequence connectors should vary across forms such as `then`, `and then`,
  `and`, `after that`, and `before`.
- Low-level motion wording should vary while preserving the target code:
  `move/go/drive/head forward`, `move back/reverse/back up`,
  `strafe/slide/sidestep/shift`, and `turn/rotate/spin`.
- Stop-like intent should include forms such as `stop`, `halt`, `pause`,
  `hold`, `wait`, `stay still`, and `freeze`.
- Multi-step commands should vary in format: numbered tasks, arrow-separated
  steps, `task 1/task 2`, semicolon-separated steps, and compact ordered lists.
- Do not let every representative multi-step variant start with the same marker
  such as `first` or `1.`. Rotate or balance the variant order.
- When a category grows too large, reduce final rows by capping
  natural-language variants per source row. Do not delete all cases from one
  semantic direction.
- The test split must contain at least one row from every category.

## Direction And Execution Safety

- Left or counterclockwise intent must map to positive `z`.
- Right or clockwise intent must map to negative `z`.
- For low-level primitive distance-like phrases such as `1m` or `one meter`,
  use a simple one-second velocity approximation: forward/backward maps to
  `x=+/-1.0, time=1.0`, and lateral left/right maps to `y=+/-1.0, time=1.0`.
- If both positive and negative `z` appear in one target code, the natural
  language should mention both directions or otherwise make the mixed motion
  clear.
- In composed long-complex tasks, `client_thread_off()` must not appear before
  later executable actions.
- Do not combine `navigation_with_stop` with non-terminating infinite loops such
  as `continuous_rotation`.
- Avoid long-complex pairwise rows that only combine overlapping high-level
  navigation composites, such as `direct_navigation + sequential_multi_target_navigation`.

## Category Rules

### continuous_rotation

Generate infinite-loop rotation examples such as "keep turning", "stay
rotating", and "keep spinning without stopping".

```python
while True:
    avoid_api_move(x=0.0, y=0.0, z=0.5, time=1.0)
```

### count_based_repetition

Every example must use a `for` loop. Remove examples that repeat calls manually.

Useful patterns:
- Repeat forward then backward motion.
- Repeat positive then negative lateral velocity.
- Repeat clockwise rotation followed by a stop command.
- Repeat forward motion, 180-degree turn, forward motion, and another
  180-degree turn.

### low_level_primitive_motion

Create simple one-step low-level motion examples whose target code is exactly
one `avoid_api_move(...)` call.

Include varied primitive intents:
- Forward and backward motion.
- Left and right lateral motion.
- Left and right in-place turns.
- Diagonal movement.
- Simple forward arcs with simultaneous `x + z`.
- Slow, fast, small, and one-meter-style requests.

Do not wrap these examples in loops, sleeps, reports, navigation calls, or
backtracking. This category exists to keep the dataset from being dominated by
composite tasks.

### delayed_execution

Use `time.sleep(n)` before executing the requested action.

- Do not delay only a final `stop` after all useful actions are already done.
- Generate delay values from 1 to 5 seconds.
- Mix integers, one-decimal values, and two-decimal values using a reproducible
  pseudo-random rule from `symbolic_spec.yaml`.
- For delayed high-level navigation, the same borrowed direct-navigation
  instruction must appear in both `natural_language` and
  `client_thread_on(command=...)`.

```python
import time
time.sleep(3)
avoid_api_move(x=0.4, y=0.0, z=0.0, time=2.0)
```

### duration_based_repetition

Use `start_time = time.time()` and a `while` loop comparing
`time.time() - start_time` with the requested duration.

Generate varied durations with the same reproducible pseudo-random style used
by `delayed_execution`.

```python
import time
start_time = time.time()
while time.time() - start_time < 5.0:
    avoid_api_move(x=0.4, y=0.0, z=0.0, time=1.0)
```

### dynamic_composite_motion

This merged category covers the former `dynamic_speed_control`,
`low_level_composite_motion`, and `low_level_composite_with_report` cases.

Include:
- Pure speed changes.
- Multi-step low-level composite motions.
- Composite motions with dynamic speed changes.
- Optional final reports when requested.
- "Report every step" cases that print after each motion step.
- Up to five motion steps for longer user requests.

Left and right turns should remain balanced.

### low_level_patrol

Include patrol examples for once, twice, several times, and infinite repetition.

### math_based_angle_turn

Generate symmetric angle-turn examples for left and right turns.

- Include common angles such as 30, 45, 60, and 90 degrees.
- Include non-canonical angles such as 17, 37, 73, and 128 degrees.
- Convert non-canonical degrees with `math.radians()` or `numpy.deg2rad()`
  instead of hard-coding approximate radians.
- For unsigned requests such as "turn 22 degrees", default to clockwise and
  print that decision.
- For negative requests such as "turn -98 degrees", interpret the turn as
  counterclockwise and print that interpretation.
- Cover the same default-direction idea for degrees, radians, half turns, and
  full turns.

```python
import math
angle_rad = math.radians(37)
duration = 1.0
avoid_api_move(x=0.0, y=0.0, z=angle_rad / duration, time=duration)
```

### navigation_with_stop

Represent stop-like user input only, not navigation followed by stop.

Examples: `stop`, `halt`, `pause`, `hold on`, `wait`.

Every target code must stop both low-level motion and the high-level navigation
thread:

```python
avoid_api_stop()
client_thread_off()
```

### steering_style_turn

Use simultaneous linear and angular velocity control. Cover:
- `x + z`
- `y + z`
- `x + y + z`

### time_offset_backtracking

Use `start_time = time.time()`, execute one or more movement commands, compute
the elapsed duration, and call `backtracking_via_second(seconds=elapsed)`.

User-facing language should sound like a natural undo request, for example
`undo that`, `come back the same way`, `reverse what you just did`, or
`return for the same amount of time`.

```python
import time
start_time = time.time()
avoid_api_move(x=0.4, y=0.0, z=0.0, time=3.0)
elapsed = time.time() - start_time
backtracking_via_second(seconds=elapsed)
```

### return_to_origin

Create both timestamp-based and elapsed-duration-based return examples.

```python
stamp = get_lidar_slam_timestamp()["timestamp"]
avoid_api_move(x=0.4, y=0.0, z=0.0, time=2.0)
backtracking_via_timestamp(timestamp=stamp)
```

```python
import time
start_time = time.time()
avoid_api_move(x=0.4, y=0.0, z=0.0, time=2.0)
elapsed = time.time() - start_time
backtracking_via_second(seconds=elapsed)
```

### search_then_return

Create both timestamp-based and elapsed-duration-based return examples,
mirroring `return_to_origin`.

The high-level navigation instruction must be borrowed from direct-navigation
data and must appear in both `natural_language` and
`client_thread_on(command=...)`.

### rotate_then_navigation

Use actual direct-navigation instructions in both `natural_language` and
`client_thread_on(command=...)`.

Prefer instructions outside the first 10 direct-navigation rows so this
category adds diversity beyond standalone direct-navigation examples.

### sequential_multi_target_navigation

Use multiple direct-navigation instructions in order. Vary sequence formatting
instead of always starting with one phrase such as `first`.

### long_complex_task

Build longer examples by composing independent unit categories, such as:
- Steering-style turns plus dynamic speed changes.
- Dynamic composite motion plus step reporting.
- Composite motion plus timestamp or elapsed-duration return.

Generate pairwise combinations from independent source categories, including
selected and unselected direct-navigation pools. Exclude pairs that are
redundant, contradictory, unreachable, or already covered by a composite
category.

Keep target code as an ordered sequence of executable tool calls and simple
Python control logic. Put non-terminating actions at the end.

### user_input_control

Create keyboard-control examples.

- Always register an exit key such as `q` or `x`.
- Full four-way control is not required for every row.
- Include partial maps such as forward/back only, forward plus left/right turn,
  forward plus stop, and speed-control keys.
