import ast
import hashlib
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
RESOURCES_DIR = ROOT / "resources"
SOURCES_DIR = RESOURCES_DIR / "sources"
DATASET_DIR = ROOT / "dataset"
SPEC_PATH = RESOURCES_DIR / "symbolic_spec.yaml"
DIRECT_NAVIGATION_PATH = SOURCES_DIR / "direct_navigation" / "interndata_n1_r2r_train_instructions.txt"
PROCESSED_EXP2_DIR = RESOURCES_DIR / "processed_second_experiment"
KOREAN_RE = re.compile(r"[가-힣]")
YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def load_spec():
    if not SPEC_PATH.exists():
        raise SystemExit(f"missing symbolic spec: {SPEC_PATH}")
    data = yaml.load(SPEC_PATH.read_text(encoding="utf-8"), Loader=YAML_LOADER)
    if not isinstance(data, dict):
        raise SystemExit("symbolic spec must be a YAML mapping")
    for key in ("version", "settings", "categories"):
        if key not in data:
            raise SystemExit(f"symbolic spec is missing required key: {key}")
    return data


def direct_navigation_limit(spec):
    return int(spec["settings"]["direct_navigation_limit"])


def split_thresholds(spec):
    split = spec["settings"]["split"]
    train = int(split["train_percent"])
    val = train + int(split["val_percent"])
    if train <= 0 or val <= train or val >= 100:
        raise SystemExit("invalid split settings in symbolic spec")
    return train, val


def read_all_direct_navigation():
    instructions = []
    seen = set()
    for line in DIRECT_NAVIGATION_PATH.read_text(encoding="utf-8").splitlines():
        instruction = " ".join(line.split())
        if instruction and instruction not in seen:
            instructions.append(instruction)
            seen.add(instruction)
    return instructions


def read_direct_navigation(limit, all_instructions):
    instructions = all_instructions[:limit]
    if len(instructions) < limit:
        raise SystemExit(f"direct-navigation source has only {len(instructions)} rows")
    return instructions


def project_path(path):
    return str(path.relative_to(ROOT))


def fmt(value):
    return str(value)


def move(x, y, z, seconds):
    return f"avoid_api_move(x={fmt(x)}, y={fmt(y)}, z={fmt(z)}, time={fmt(seconds)})"


def move_from_segment(segment):
    return move(segment[0], segment[1], segment[2], segment[3])


def code_from_segments(segments, indent=""):
    return [indent + move_from_segment(segment) for segment in segments]


def timestamp_backtracking_code(segments):
    return (
        ['stamp = get_lidar_slam_timestamp()["timestamp"]']
        + code_from_segments(segments)
        + ["backtracking_via_timestamp(timestamp=stamp)"]
    )


def elapsed_backtracking_code(segments):
    return (
        ["import time", "start_time = time.time()"]
        + code_from_segments(segments)
        + ["elapsed = time.time() - start_time", "backtracking_via_second(seconds=elapsed)"]
    )


def nav_code(instruction):
    return [
        "check_client_status()",
        f"client_thread_on(command={json.dumps(instruction, ensure_ascii=False)})",
    ]


def make_row(natural_language, target_code):
    if isinstance(natural_language, str):
        natural_language = [natural_language]
    return {"natural_language": natural_language, "target_code": target_code}


def format_lines(lines, values):
    return [line.format(**values) for line in lines]


def stable_seed(value):
    return int(hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:8], 16)


def truncate_float(value, precision):
    factor = 10 ** precision
    return int(value * factor) / factor


def format_number(value, precision):
    if precision == 0:
        return str(int(value))
    return f"{value:.{precision}f}"


def random_numeric_values(settings, count, namespace):
    rng = random.Random(stable_seed("{}:{}".format(settings.get("seed", ""), namespace)))
    low = float(settings["min"])
    high = float(settings["max"])
    precisions = [int(item) for item in settings["precisions"]]
    values = []
    seen_numeric = set()
    attempts = 0
    while len(values) < count:
        attempts += 1
        precision = rng.choice(precisions)
        if precision == 0:
            value = rng.randint(int(low), int(high))
        else:
            value = truncate_float(low + rng.random() * (high - low), precision)
        formatted = format_number(value, precision)
        numeric = float(formatted)
        if numeric not in seen_numeric or attempts > count * 20:
            values.append(formatted)
            seen_numeric.add(numeric)
    return values


def second_unit(value):
    return "second" if float(value) == 1.0 else "seconds"


def time_unit_values(value, prefix):
    return {
        f"{prefix}_unit": second_unit(value),
        f"{prefix}_unit_alt": "sec",
        f"{prefix}_unit_short": "s",
    }


def select_variant(items, namespace):
    return items[stable_seed(namespace) % len(items)]


def cap_variants(variants, cap):
    if not cap or len(variants) <= int(cap):
        return variants
    cap = int(cap)
    if cap <= 0:
        return []
    if cap == 1:
        return [variants[0]]
    last_index = len(variants) - 1
    selected = []
    seen = set()
    for index in range(cap):
        source_index = round(index * last_index / (cap - 1))
        if source_index not in seen:
            selected.append(variants[source_index])
            seen.add(source_index)
    if len(selected) < cap:
        for index, variant in enumerate(variants):
            if index not in seen:
                selected.append(variant)
                if len(selected) == cap:
                    break
    return selected


def cap_template_variants(template, variants):
    return cap_variants(variants, template.get("natural_language_cap"))


def rotate_variants(variants, offset):
    if not variants:
        return variants
    offset = offset % len(variants)
    return variants[offset:] + variants[:offset]


def continuous_motion_phrase(phrase):
    for before, after in (
        ("move ", "moving "),
        ("drive ", "driving "),
        ("go ", "going "),
        ("slide ", "sliding "),
        ("strafe ", "strafing "),
        ("sidestep ", "sidestepping "),
    ):
        if phrase.startswith(before):
            return after + phrase[len(before):]
    return phrase


def phrases_for_case(case):
    phrases = case.get("phrases")
    if phrases:
        return phrases
    values = []
    if "phrase" in case:
        values.append(case["phrase"])
    if "alt_phrase" in case:
        values.append(case["alt_phrase"])
    return values


def language_from_case_phrases(patterns, case):
    natural_language = []
    for phrase in phrases_for_case(case):
        values = dict(case)
        values["phrase"] = phrase
        natural_language.extend(format_lines(patterns, values))
    return natural_language


def delayed_language(template, values, namespace):
    variants = []
    for phrase_index, phrase in enumerate(phrases_for_case(values)):
        phrase_values = dict(values)
        phrase_values["phrase"] = phrase
        for pattern_index, pattern in enumerate(template["natural_language"]):
            variant_values = dict(phrase_values)
            variant_values["hold_phrase"] = select_variant(
                template["hold_phrases"],
                f"{namespace}:{phrase_index}:{pattern_index}:hold",
            )
            variant_values["connector"] = select_variant(
                template["connectors"],
                f"{namespace}:{phrase_index}:{pattern_index}:connector",
            )
            variants.append(pattern.format(**variant_values))
    return cap_template_variants(template, variants)


def duration_language(template, values, namespace):
    variants = []
    for phrase_index, phrase in enumerate(phrases_for_case(values)):
        phrase_values = dict(values)
        phrase_values["phrase"] = phrase
        for pattern_index, pattern in enumerate(template["natural_language"]):
            variant_values = dict(phrase_values)
            variant_values["duration_verb"] = select_variant(
                template["duration_verbs"],
                f"{namespace}:{phrase_index}:{pattern_index}:duration_verb",
            )
            variants.append(pattern.format(**variant_values))
    return cap_template_variants(template, variants)


def build_continuous_rotation(template, direct_nav):
    rows = []
    for case in template["cases"]:
        rows.append(make_row(
            format_lines(template["natural_language"], case),
            format_lines(template["target_code"], case),
        ))
    return rows


def build_repeated_motion_pairs(template, direct_nav):
    rows = []
    for count in template["counts"]:
        for case in template["cases"]:
            first = case["first"]
            second = case["second"]
            values = {
                "count": count["count"],
                "count_phrase": count["count_phrase"],
                "first_x": first[0],
                "first_y": first[1],
                "first_z": first[2],
                "second_x": second[0],
                "second_y": second[1],
                "second_z": second[2],
            }
            natural_language = []
            for phrase in case["phrases"]:
                phrase_values = dict(values)
                phrase_values["phrase"] = phrase
                natural_language.extend(format_lines(template["natural_language"], phrase_values))
            rows.append(make_row(natural_language, format_lines(template["target_code"], values)))
    return rows


def build_repeated_turn_stop(template, direct_nav):
    rows = []
    for count in template["counts"]:
        for case in template["cases"]:
            values = dict(case)
            values.update(count)
            rows.append(make_row(
                format_lines(template["natural_language"], values),
                format_lines(template["target_code"], values),
            ))
    return rows


def build_repeated_turnaround(template, direct_nav):
    return build_repeated_turn_stop(template, direct_nav)


def build_delayed_low_actions(template, direct_nav):
    rows = []
    random_delay = template.get("random_delay")
    if random_delay:
        for case_index, case in enumerate(template["cases"]):
            delays = random_numeric_values(
                random_delay,
                int(random_delay["count_per_case"]),
                "{}:{}".format(template["id"], case_index),
            )
            for delay_index, delay in enumerate(delays):
                values = dict(case)
                values["delay"] = delay
                values.update(time_unit_values(delay, "delay"))
                namespace = "{}:{}:{}".format(template["id"], case_index, delay_index)
                rows.append(make_row(
                    delayed_language(template, values, namespace),
                    format_lines(template["target_code"], values),
                ))
        return rows

    for delay in template["delays"]:
        for case_index, case in enumerate(template["cases"]):
            values = dict(case)
            values["delay"] = delay
            values.update(time_unit_values(delay, "delay"))
            namespace = "{}:{}:{}".format(template["id"], case_index, delay)
            rows.append(make_row(
                delayed_language(template, values, namespace),
                format_lines(template["target_code"], values),
            ))
    return rows


def build_delayed_direct_navigation(template, direct_nav):
    rows = []
    random_delay = template.get("random_delay")
    if random_delay:
        count = min(int(random_delay["count"]), len(direct_nav))
        delays = random_numeric_values(random_delay, count, template["id"])
        instructions = direct_nav[:count]
    else:
        delays = template["delays"]
        instructions = direct_nav

    for delay, instruction in zip(delays, instructions, strict=False):
        values = {
            "delay": delay,
            "instruction": instruction,
            "command": json.dumps(instruction, ensure_ascii=False),
        }
        values.update(time_unit_values(delay, "delay"))
        values["hold_phrase"] = select_variant(template["hold_phrases"], "{}:{}:hold".format(template["id"], delay))
        values["connector"] = select_variant(template["connectors"], "{}:{}:connector".format(template["id"], delay))
        rows.append(make_row(
            cap_template_variants(template, format_lines(template["natural_language"], values)),
            format_lines(template["target_code"], values),
        ))
    return rows


def build_duration_repetition(template, direct_nav):
    rows = []
    random_duration = template.get("random_duration")
    if random_duration:
        for case_index, case in enumerate(template["cases"]):
            durations = random_numeric_values(
                random_duration,
                int(random_duration["count_per_case"]),
                "{}:{}".format(template["id"], case_index),
            )
            for duration_index, seconds in enumerate(durations):
                values = {
                    "seconds": seconds,
                    "seconds_int": int(float(seconds)),
                }
                values.update(case)
                values.update(time_unit_values(seconds, "seconds"))
                code = format_lines(template["target_code"], values)
                code.extend(code_from_segments(case["segments"], "    "))
                namespace = "{}:{}:{}".format(template["id"], case_index, duration_index)
                rows.append(make_row(duration_language(template, values, namespace), code))
        return rows

    for seconds in template["durations"]:
        for case_index, case in enumerate(template["cases"]):
            values = {
                "seconds": f"{seconds:.1f}",
                "seconds_int": int(seconds),
            }
            values.update(case)
            values.update(time_unit_values(seconds, "seconds"))
            code = format_lines(template["target_code"], values)
            code.extend(code_from_segments(case["segments"], "    "))
            namespace = "{}:{}:{}".format(template["id"], case_index, seconds)
            rows.append(make_row(duration_language(template, values, namespace), code))
    return rows


def build_dynamic_speed_pairs(template, direct_nav):
    rows = []
    for case in template["cases"]:
        slow = case["slow"]
        fast = case["fast"]
        values = dict(case)
        values.update({
            "slow_x": slow[0],
            "slow_y": slow[1],
            "slow_z": slow[2],
            "fast_x": fast[0],
            "fast_y": fast[1],
            "fast_z": fast[2],
        })
        rows.append(make_row(
            language_from_case_phrases(template["natural_language"], values),
            format_lines(template["target_code"], values),
        ))
    return rows


def build_composite_segments(template, direct_nav):
    rows = []
    for case in template["cases"]:
        values = dict(case)
        code = code_from_segments(case["segments"])
        rows.append(make_row(language_from_case_phrases(template["natural_language"], values), code))
        if "report_language" in template:
            rows.append(make_row(
                language_from_case_phrases(template["report_language"], values),
                code + template["report_code"],
            ))
    return rows


def build_reported_step_segments(template, direct_nav):
    rows = []
    for case in template["cases"]:
        code = []
        for index, segment in enumerate(case["segments"]):
            code.append(move_from_segment(segment))
            code.append("print({})".format(json.dumps(case["reports"][index])))
        rows.append(make_row(
            language_from_case_phrases(template["natural_language"], case),
            code,
        ))
    return rows


def build_low_level_patrol(template, direct_nav):
    rows = []
    for case in template["cases"]:
        phrases = phrases_for_case(case)
        moves = code_from_segments(case["segments"])
        rows.append(make_row(
            [f"patrol {phrase} once" for phrase in phrases]
            + [f"do one {phrase} patrol" for phrase in phrases],
            moves,
        ))
        for count in template["counts"]:
            rows.append(make_row(
                ["patrol {} {}".format(phrase, count["count_phrase"]) for phrase in phrases]
                + ["repeat the {} patrol {}".format(phrase, count["count_phrase"]) for phrase in phrases],
                [f"for _ in range({count['count']}):"] + ["    " + item for item in moves],
            ))
        rows.append(make_row(
            [f"keep patrolling {phrase}" for phrase in phrases]
            + [f"patrol {phrase} until stopped" for phrase in phrases],
            ["while True:"] + ["    " + item for item in moves],
        ))
    return rows


def build_angle_direct(template, direct_nav):
    rows = []
    for degrees in template["degrees"]:
        seconds = 1.0 if degrees == 90 else 2.0
        for direction in template["directions"]:
            z = direction["z_sign"] * 1.57
            rows.append(make_row(
                [
                    f"turn {direction['direction']} {degrees} degrees",
                    f"rotate {direction['yaw_word']} {degrees} degrees",
                    f"spin {direction['direction']} {degrees} degrees",
                    f"make a {degrees} degree {direction['direction']} turn",
                ],
                [move(0.0, 0.0, z, seconds)],
            ))
    return rows


def build_angle_math(template, direct_nav):
    rows = []
    for angle in template["angles"]:
        for direction in template["directions"]:
            rows.append(make_row(
                [
                    f"turn {direction['direction']} {angle['degrees']} degrees",
                    f"make a {angle['degrees']} degree {direction['direction']} turn",
                    f"rotate {angle['degrees']} degrees to the {direction['direction']}",
                    f"spin {direction['direction']} by {angle['degrees']} degrees",
                ],
                [
                    "import math",
                    f"angle_rad = math.radians({angle['degrees']})",
                    "duration = {:.1f}".format(angle["seconds"]),
                    "avoid_api_move(x=0.0, y=0.0, z={}angle_rad / duration, time=duration)".format(direction["sign"]),
                ],
            ))
    return rows


def build_default_signed_turn(template, direct_nav):
    return build_explicit_rows(template, direct_nav)


def build_explicit_rows(template, direct_nav):
    return [
        make_row(case["natural_language"], case["target_code"])
        for case in template["cases"]
    ]


def build_return_to_origin(template, direct_nav):
    rows = []
    for case in template["cases"]:
        phrases = phrases_for_case(case)
        rows.append(make_row(phrases, timestamp_backtracking_code(case["segments"])))
        if template.get("include_elapsed_backtracking"):
            elapsed_language = []
            for phrase in phrases:
                elapsed_language.append(f"{phrase} for the same amount of time")
                elapsed_language.append(f"{phrase} for the same duration")
            rows.append(make_row(
                elapsed_language,
                elapsed_backtracking_code(case["segments"]),
            ))
    return rows


def build_rotate_then_navigation(template, direct_nav, all_direct_nav):
    rows = []
    rotations = template["rotations"]
    connectors = template.get("connectors", ["then"])
    start = len(direct_nav) if template.get("direct_navigation_source") == "unselected" else 0
    count = int(template.get("count", len(direct_nav)))
    navigation_commands = all_direct_nav[start:start + count]
    for index, instruction in enumerate(navigation_commands):
        rotation = rotations[index % len(rotations)]
        natural_language = []
        for phrase in phrases_for_case(rotation):
            natural_language.extend(f"{phrase}, {connector} {instruction}" for connector in connectors)
            natural_language.append(f"{phrase} before this navigation: {instruction}")
        rows.append(make_row(
            cap_template_variants(template, natural_language),
            [move_from_segment(rotation["motion"])] + nav_code(instruction),
        ))
    return rows


def build_search_then_return(template, direct_nav):
    rows = []
    connectors = template.get("connectors", ["then"])
    for index, instruction in enumerate(direct_nav):
        return_phrase = template["returns"][index % len(template["returns"])]
        timestamp_code = (
            ['stamp = get_lidar_slam_timestamp()["timestamp"]']
            + nav_code(instruction)
            + ["backtracking_via_timestamp(timestamp=stamp)"]
        )
        rows.append(make_row(
            cap_template_variants(
                template,
                [f"{instruction}, {connector} {return_phrase}" for connector in connectors],
            ),
            timestamp_code,
        ))
        if template.get("include_elapsed_backtracking"):
            rows.append(make_row(
                cap_template_variants(template, [
                    f"{instruction}, {connector} {return_phrase} for the same amount of time"
                    for connector in connectors
                ]),
                ["import time", "start_time = time.time()"]
                + nav_code(instruction)
                + ["elapsed = time.time() - start_time", "backtracking_via_second(seconds=elapsed)"],
            ))
        pre_motion = template["pre_motions"][index % len(template["pre_motions"])]
        pre_motion_phrases = phrases_for_case(pre_motion)
        pre_timestamp_code = (
            ['stamp = get_lidar_slam_timestamp()["timestamp"]']
            + code_from_segments([pre_motion["motion"]])
            + nav_code(instruction)
            + ["backtracking_via_timestamp(timestamp=stamp)"]
        )
        pre_language = []
        for phrase in pre_motion_phrases:
            pre_language.extend(
                f"{phrase}, {connector} {instruction}, then return"
                for connector in connectors
            )
        rows.append(make_row(
            cap_template_variants(template, pre_language),
            pre_timestamp_code,
        ))
        if template.get("include_elapsed_backtracking"):
            pre_elapsed_language = []
            for phrase in pre_motion_phrases:
                pre_elapsed_language.extend(
                    f"{phrase}, {connector} {instruction}, then return for the same amount of time"
                    for connector in connectors
                )
            rows.append(make_row(
                cap_template_variants(template, pre_elapsed_language),
                ["import time", "start_time = time.time()"]
                + code_from_segments([pre_motion["motion"]])
                + nav_code(instruction)
                + ["elapsed = time.time() - start_time", "backtracking_via_second(seconds=elapsed)"],
            ))
    return rows


def build_sequential_multi_target_navigation(template, direct_nav):
    rows = []
    for sequence in template["sequences"]:
        size = int(sequence["size"])
        stride = int(sequence["stride"])
        sequence_formats = template.get("sequence_formats", {})
        formats = sequence_formats.get(size) or sequence_formats.get(str(size))
        for index in range(0, len(direct_nav) - size + 1, stride):
            parts = [direct_nav[index + offset] for offset in range(size)]
            values = {f"step{offset + 1}": part for offset, part in enumerate(parts)}
            if size == 2:
                default_formats = [
                    "1. {step1} 2. {step2}",
                    "{step1} -> {step2}",
                    "do these in order: {step1} | {step2}",
                    "{step1}; after that, {step2}",
                ]
            else:
                default_formats = [
                    "1. {step1} 2. {step2} 3. {step3}",
                    "{step1} -> {step2} -> {step3}",
                    "do these in order: {step1} | {step2} | {step3}",
                    "{step1}; after that, {step2}; finally, {step3}",
                ]
            natural_language = [pattern.format(**values) for pattern in (formats or default_formats)]
            natural_language = rotate_variants(natural_language, len(rows))
            code = ['task_planner(instruction={})'.format(json.dumps(sequence["planner_instruction"]))]
            for part in parts:
                code.extend(nav_code(part))
            rows.append(make_row(natural_language, code))
    return rows


def build_steering_style_turn(template, direct_nav):
    rows = []
    steering = template["steering"]
    for case in steering:
        phrases = phrases_for_case(case)
        rows.append(make_row(
            phrases,
            [move(case["x"], case["y"], case["z"], 2.0)],
        ))
    for case in steering[:int(template["continuous_count"])]:
        phrases = phrases_for_case(case)
        keep_phrases = ["keep " + continuous_motion_phrase(phrase) for phrase in phrases]
        rows.append(make_row(
            keep_phrases + ["continue to " + phrase for phrase in phrases],
            ["while True:", "    " + move(case["x"], case["y"], case["z"], 1.0)],
        ))
    for case in template["alternating"]:
        phrases = phrases_for_case(case)
        rows.append(make_row(
            [phrase + " three times" for phrase in phrases],
            [
                "for _ in range(3):",
                "    " + move(case["first"][0], case["first"][1], case["first"][2], 1.0),
                "    " + move(case["second"][0], case["second"][1], case["second"][2], 1.0),
            ],
        ))
    return rows


def build_time_offset_backtracking(template, direct_nav):
    rows = []
    for case in template["cases"]:
        rows.append(make_row(
            phrases_for_case(case),
            elapsed_backtracking_code(case["segments"]),
        ))
    return rows


def row_source_for_category(category, rows_by_category, direct_nav, all_direct_nav):
    if category == "direct_navigation":
        return [make_row([instruction], nav_code(instruction)) for instruction in direct_nav]
    if category == "direct_navigation_unselected":
        start = len(direct_nav)
        count = len(direct_nav)
        return [make_row([instruction], nav_code(instruction)) for instruction in all_direct_nav[start:start + count]]
    return rows_by_category[category]


def row_code(row_item):
    return "\n".join(row_item["target_code"])


def row_has_client_thread(row_item):
    return row_analysis(row_item)["has_client_thread"]


def row_has_client_off(row_item):
    return "client_thread_off(" in row_code(row_item)


def row_has_nonzero_z(row_item):
    return any(sign not in (None, 0) for sign in row_analysis(row_item)["z_signs"])


def row_z_signs(row_item):
    return [sign for sign in row_analysis(row_item)["z_signs"] if sign not in (None, 0)]


def row_analysis(row_item):
    return analyze_target_tree(ast.parse(row_code(row_item)))


def row_is_infinite(row_item):
    stripped_lines = [line.strip() for line in row_item["target_code"]]
    return "while True:" in stripped_lines and "break" not in stripped_lines


def representative_row(category, rows_by_category, direct_nav, all_direct_nav, namespace, avoid_client_off=False):
    candidates = row_source_for_category(category, rows_by_category, direct_nav, all_direct_nav)
    finite_candidates = [row_item for row_item in candidates if not row_is_infinite(row_item)]
    if finite_candidates:
        candidates = finite_candidates
    if avoid_client_off:
        no_client_off_candidates = [row_item for row_item in candidates if not row_has_client_off(row_item)]
        if no_client_off_candidates:
            candidates = no_client_off_candidates
    index = stable_seed(namespace) % len(candidates)
    return candidates[index]


def representative_language(row_item, namespace):
    variants = row_item["natural_language"]
    language = variants[stable_seed(namespace) % len(variants)]
    signs = row_z_signs(row_item)
    has_left, has_right = direction_flags(language)
    has_positive = any(sign > 0 for sign in signs)
    has_negative = any(sign < 0 for sign in signs)
    if has_positive and has_negative and not (has_left and has_right):
        return language + " with left and right turns"
    if has_positive and not has_left:
        return language + " with a left turn"
    if has_negative and not has_right:
        return language + " with a right turn"
    return language


def order_pair_for_execution(first, second):
    first_infinite = row_is_infinite(first)
    second_infinite = row_is_infinite(second)
    if first_infinite and not second_infinite:
        return second, first

    first_client_off = row_has_client_off(first)
    if first_client_off and not second_infinite:
        return second, first

    first_client_only = row_has_client_thread(first) and not row_has_nonzero_z(first)
    second_has_z = row_has_nonzero_z(second)
    if first_client_only and second_has_z and not second_infinite:
        return second, first

    return first, second


def build_long_complex_pairwise(template, direct_nav, all_direct_nav, rows_by_category):
    rows = []
    categories = template["source_categories"]
    excluded_pairs = {
        tuple(sorted(pair))
        for pair in template.get("excluded_pairs", [])
    }
    sequence_formats = template.get("sequence_formats") or [
        "1. {first} 2. {second}",
        "{first} -> {second}",
        "do these in order: {first} | {second}",
        "{first}; after that, {second}",
    ]
    for first_index, first_category in enumerate(categories):
        for second_category in categories[first_index + 1:]:
            if tuple(sorted([first_category, second_category])) in excluded_pairs:
                continue
            namespace = "{}:{}:{}".format(template["id"], first_category, second_category)
            first = representative_row(
                first_category,
                rows_by_category,
                direct_nav,
                all_direct_nav,
                namespace + ":first",
            )
            second = representative_row(
                second_category,
                rows_by_category,
                direct_nav,
                all_direct_nav,
                namespace + ":second",
            )
            if not row_has_client_thread(first) and not row_has_client_thread(second):
                if row_has_client_off(first):
                    first = representative_row(
                        first_category,
                        rows_by_category,
                        direct_nav,
                        all_direct_nav,
                        namespace + ":first:no_off",
                        avoid_client_off=True,
                    )
                if row_has_client_off(second):
                    second = representative_row(
                        second_category,
                        rows_by_category,
                        direct_nav,
                        all_direct_nav,
                        namespace + ":second:no_off",
                        avoid_client_off=True,
                    )
            first, second = order_pair_for_execution(first, second)
            first_language = representative_language(first, namespace + ":first:nl")
            second_language = representative_language(second, namespace + ":second:nl")
            values = {
                "first": first_language,
                "second": second_language,
            }
            natural_language = [pattern.format(**values) for pattern in sequence_formats]
            natural_language = rotate_variants(natural_language, len(rows))
            rows.append(make_row(
                natural_language,
                first["target_code"] + second["target_code"],
            ))
    return rows


def build_long_complex_task(template, direct_nav):
    rows = []
    for case in template["cases"]:
        code = []
        for step in case["steps"]:
            if step.get("kind") == "move":
                code.append(move_from_segment(step["motion"]))
            elif step.get("kind") == "print":
                code.append("print({})".format(json.dumps(step["message"])))
            elif step.get("kind") == "timestamp":
                code.append('stamp = get_lidar_slam_timestamp()["timestamp"]')
            elif step.get("kind") == "backtrack_timestamp":
                code.append("backtracking_via_timestamp(timestamp=stamp)")
            elif step.get("kind") == "start_timer":
                code.extend(["import time", "start_time = time.time()"])
            elif step.get("kind") == "backtrack_elapsed":
                code.extend(["elapsed = time.time() - start_time", "backtracking_via_second(seconds=elapsed)"])
            elif step.get("kind") == "stop":
                code.append("avoid_api_stop()")
            else:
                raise SystemExit("unknown long_complex_task step kind: {}".format(step.get("kind")))
        rows.append(make_row(case["natural_language"], code))
    return rows


def build_template_rows(template, direct_nav, all_direct_nav):
    generator = template["generator"]
    builders = {
        "continuous_rotation": build_continuous_rotation,
        "repeated_motion_pairs": build_repeated_motion_pairs,
        "repeated_turn_stop": build_repeated_turn_stop,
        "repeated_turnaround": build_repeated_turnaround,
        "delayed_low_actions": build_delayed_low_actions,
        "delayed_direct_navigation": build_delayed_direct_navigation,
        "duration_repetition": build_duration_repetition,
        "dynamic_speed_pairs": build_dynamic_speed_pairs,
        "composite_segments": build_composite_segments,
        "reported_step_segments": build_reported_step_segments,
        "low_level_patrol": build_low_level_patrol,
        "angle_direct": build_angle_direct,
        "angle_math": build_angle_math,
        "default_signed_turn": build_default_signed_turn,
        "explicit_rows": build_explicit_rows,
        "return_to_origin": build_return_to_origin,
        "search_then_return": build_search_then_return,
        "sequential_multi_target_navigation": build_sequential_multi_target_navigation,
        "steering_style_turn": build_steering_style_turn,
        "time_offset_backtracking": build_time_offset_backtracking,
        "long_complex_task": build_long_complex_task,
    }
    if generator in builders:
        return builders[generator](template, direct_nav)
    if generator == "rotate_then_navigation":
        return build_rotate_then_navigation(template, direct_nav, all_direct_nav)
    raise SystemExit(f"unknown symbolic template generator: {generator}")


def build_symbolic_category(category_spec, direct_nav, all_direct_nav):
    category_rows = []
    for template in category_spec["templates"]:
        category_rows.extend(build_template_rows(template, direct_nav, all_direct_nav))
    return category_rows


def build_long_complex_rows(category_spec, direct_nav, all_direct_nav, rows_by_category):
    category_rows = []
    for template in category_spec["templates"]:
        if template["generator"] == "long_complex_pairwise":
            category_rows.extend(build_long_complex_pairwise(
                template,
                direct_nav,
                all_direct_nav,
                rows_by_category,
            ))
        else:
            category_rows.extend(build_template_rows(template, direct_nav, all_direct_nav))
    return category_rows


def build_symbolic_rows(spec, direct_nav, all_direct_nav):
    rows = {}
    long_complex_spec = None
    for category, category_spec in spec["categories"].items():
        if category == "long_complex_task":
            long_complex_spec = category_spec
            continue
        rows[category] = build_symbolic_category(category_spec, direct_nav, all_direct_nav)

    if long_complex_spec is not None:
        rows["long_complex_task"] = build_long_complex_rows(
            long_complex_spec,
            direct_nav,
            all_direct_nav,
            rows,
        )
    return rows


def write_sources(symbolic_rows):
    keep = {"direct_navigation"}
    for directory in SOURCES_DIR.iterdir():
        if directory.is_dir() and directory.name not in keep:
            shutil.rmtree(directory)

    for category, rows in sorted(symbolic_rows.items()):
        category_dir = SOURCES_DIR / category
        category_dir.mkdir(parents=True, exist_ok=True)
        with (category_dir / "examples.jsonl").open("w", encoding="utf-8") as file:
            for item in rows:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")


def refresh_second_experiment_logs():
    PROCESSED_EXP2_DIR.mkdir(parents=True, exist_ok=True)


def add_dataset_row(rows, row_id, natural_language, target_code):
    natural_language = natural_language.strip()
    target_code = target_code.strip()
    if natural_language and target_code:
        rows.append({"id": row_id, "natural_language": natural_language, "target_code": target_code})


def collect_source_dataset_rows(direct_nav):
    rows = []
    for path in sorted(SOURCES_DIR.glob("*/examples.jsonl")):
        category = path.parent.name
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            item = json.loads(line)
            target_code = "\n".join(item["target_code"])
            for variant_index, natural_language in enumerate(item["natural_language"], 1):
                add_dataset_row(
                    rows,
                    f"source_{category}_{line_no:03d}_{variant_index:02d}",
                    natural_language,
                    target_code,
                )

    for index, instruction in enumerate(direct_nav, 1):
        add_dataset_row(
            rows,
            f"source_direct_navigation_{index:05d}",
            instruction,
            "\n".join(nav_code(instruction)),
        )
    return rows


def client_thread_command_from_line(line):
    try:
        tree = ast.parse(line)
    except SyntaxError:
        return None
    if not tree.body or not isinstance(tree.body[0], ast.Expr):
        return None
    call = tree.body[0].value
    if not isinstance(call, ast.Call):
        return None
    if not isinstance(call.func, ast.Name) or call.func.id != "client_thread_on":
        return None
    for keyword in call.keywords:
        if (
            keyword.arg == "command"
            and isinstance(keyword.value, ast.Constant)
            and isinstance(keyword.value.value, str)
        ):
            return keyword.value.value
    return None


def borrowed_instruction_for(row_id, command, direct_nav):
    key = (f"{row_id}:{command}").encode()
    index = int(hashlib.sha1(key).hexdigest()[:8], 16) % len(direct_nav)
    return direct_nav[index]


def normalize_client_thread_commands(target_lines, row_id, direct_nav):
    borrowed = set(direct_nav)
    changed = 0
    normalized = []
    for line in target_lines:
        command = client_thread_command_from_line(line)
        if command is not None and command not in borrowed:
            command = borrowed_instruction_for(row_id, command, direct_nav)
            line = f"client_thread_on(command={json.dumps(command, ensure_ascii=False)})"
            changed += 1
        normalized.append(line)
    return normalized, changed


def collect_second_experiment_rows(direct_nav):
    rows = []
    normalized_count = 0
    for path in sorted(PROCESSED_EXP2_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        target_lines = []
        seen_calls = set()
        for message in data.get("messages") or []:
            for tool_call in message.get("tool_calls") or []:
                call = tool_call.get("call")
                if call and call not in seen_calls:
                    target_lines.append(call)
                    seen_calls.add(call)
        for tool_call in data.get("assistant_tool_calls") or []:
            call = tool_call.get("call")
            if call and call not in seen_calls:
                target_lines.append(call)
                seen_calls.add(call)
        if data.get("finish_reason") != "tool_calls":
            assistant_content = data.get("assistant_content") or ""
            if assistant_content:
                target_lines.append(f"print({assistant_content!r})")

        row_id = f"exp2_{path.stem}"
        target_lines, changed = normalize_client_thread_commands(target_lines, row_id, direct_nav)
        normalized_count += changed
        add_dataset_row(rows, row_id, data.get("user_message") or "", "\n".join(target_lines))
    return rows, normalized_count


def ast_parse_target(code, context, errors):
    try:
        return ast.parse(code)
    except SyntaxError as error:
        errors.append(f"{context}: {error}")
        return None


def analyze_target_tree(tree):
    analysis = {
        "client_commands": [],
        "z_signs": [],
        "has_client_thread": False,
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name):
            continue
        if node.func.id == "client_thread_on":
            analysis["has_client_thread"] = True
            for keyword in node.keywords:
                if (
                    keyword.arg == "command"
                    and isinstance(keyword.value, ast.Constant)
                    and isinstance(keyword.value.value, str)
                ):
                    analysis["client_commands"].append(keyword.value.value)
        elif node.func.id == "avoid_api_move":
            for keyword in node.keywords:
                if keyword.arg == "z":
                    analysis["z_signs"].append(expression_sign(keyword.value))
    return analysis


def cached_target_analysis(code, context, stats, cache):
    if code in cache:
        return cache[code]
    tree = ast_parse_target(code, context, stats["target_code_ast_errors"])
    if tree is None:
        cache[code] = None
        return None
    analysis = analyze_target_tree(tree)
    cache[code] = analysis
    return analysis


def expression_sign(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if node.value > 0:
            return 1
        if node.value < 0:
            return -1
        return 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        sign = expression_sign(node.operand)
        return -1 if sign is None else -sign
    if isinstance(node, ast.Name):
        return 1
    if isinstance(node, ast.BinOp):
        left = expression_sign(node.left)
        right = expression_sign(node.right)
        if isinstance(node.op, (ast.Mult, ast.Div)):
            if left is None:
                return None
            if right is None:
                return left
            return left * right
    return None


def direction_validation_text(natural_language, analysis):
    text = natural_language
    if not analysis["has_client_thread"]:
        return text
    for command in analysis["client_commands"]:
        text = text.replace(command, "")
    return text


def direction_flags(text):
    lowered = text.lower()
    left = bool(re.search(r"\bleft\b|\bcounterclockwise\b", lowered))
    right = bool(re.search(r"\bright\b|\bclockwise\b", lowered))
    return left, right


def validate_direction_sign(natural_language, analysis, context, violations):
    left, right = direction_flags(direction_validation_text(natural_language, analysis))
    if left == right:
        return
    for sign in analysis["z_signs"]:
        if sign is None or sign == 0:
            continue
        if left and sign < 0:
            violations.append(f"{context}: left/counterclockwise text uses negative z")
        if right and sign > 0:
            violations.append(f"{context}: right/clockwise text uses positive z")


def validate_dataset_row(row_item, borrowed_commands, context, stats, cache):
    if KOREAN_RE.search(row_item["natural_language"]):
        stats["korean_natural_language"].append(context)
    analysis = cached_target_analysis(row_item["target_code"], context, stats, cache)
    if analysis is None:
        return
    for command in analysis["client_commands"]:
        if command not in borrowed_commands:
            stats["command_borrowing_violations"].append(f"{context}: {command}")
    validate_direction_sign(
        row_item["natural_language"],
        analysis,
        context,
        stats["direction_sign_violations"],
    )


def validate_source_item(item, borrowed_commands, context, stats):
    if not isinstance(item.get("natural_language"), list) or not isinstance(item.get("target_code"), list):
        stats["jsonl_shape_errors"].append(context)
        return
    code = "\n".join(item["target_code"])
    tree = ast_parse_target(code, context, stats["target_code_ast_errors"])
    if tree is None:
        return
    analysis = analyze_target_tree(tree)
    for command in analysis["client_commands"]:
        if command not in borrowed_commands:
            stats["command_borrowing_violations"].append(f"{context}: {command}")
    for index, natural_language in enumerate(item["natural_language"], 1):
        if KOREAN_RE.search(natural_language):
            stats["korean_natural_language"].append(f"{context} nl {index}")
        validate_direction_sign(
            natural_language,
            analysis,
            f"{context} nl {index}",
            stats["direction_sign_violations"],
        )


def empty_validation_stats():
    return {
        "jsonl_parse_errors": [],
        "jsonl_shape_errors": [],
        "target_code_ast_errors": [],
        "command_borrowing_violations": [],
        "direction_sign_violations": [],
        "korean_natural_language": [],
    }


def summarize_validation_stats(stats):
    return {key: len(value) for key, value in stats.items()}


def fail_if_validation_errors(stats):
    errors = []
    for key, values in stats.items():
        if values:
            errors.append(f"{key}={len(values)}")
    if errors:
        details = []
        for key, values in stats.items():
            details.extend(f"{key}: {value}" for value in values[:5])
        raise SystemExit("validation failed: {}\n{}".format(", ".join(errors), "\n".join(details)))


def validate_source_jsonl(direct_nav):
    stats = empty_validation_stats()
    borrowed_commands = set(direct_nav)
    for path in sorted(SOURCES_DIR.glob("*/examples.jsonl")):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            context = f"{path}:{line_no}"
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                stats["jsonl_parse_errors"].append(f"{context}: {error}")
                continue
            validate_source_item(item, borrowed_commands, context, stats)
    fail_if_validation_errors(stats)
    return summarize_validation_stats(stats)


def validate_dataset_rows(rows, direct_nav):
    stats = empty_validation_stats()
    cache = {}
    borrowed_commands = set(direct_nav)
    for row_item in rows:
        validate_dataset_row(row_item, borrowed_commands, row_item["id"], stats, cache)
    fail_if_validation_errors(stats)
    return summarize_validation_stats(stats)


def validate_dataset_jsonl(direct_nav):
    stats = empty_validation_stats()
    cache = {}
    borrowed_commands = set(direct_nav)
    for path in sorted(DATASET_DIR.glob("*.jsonl")):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            context = f"{path}:{line_no}"
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                stats["jsonl_parse_errors"].append(f"{context}: {error}")
                continue
            validate_dataset_row(item, borrowed_commands, context, stats, cache)
    fail_if_validation_errors(stats)
    return summarize_validation_stats(stats)


def category_from_row_id(row_id):
    if row_id.startswith("source_direct_navigation_"):
        return "direct_navigation"
    if row_id.startswith("source_"):
        parts = row_id.split("_")
        return "_".join(parts[1:-2])
    if row_id.startswith("exp2_"):
        return "second_experiment"
    return "unknown"


def test_min_categories_from_setting(splits, setting):
    if setting == "all":
        categories = set()
        for split_rows in splits.values():
            for item in split_rows:
                category = category_from_row_id(item["id"])
                if category != "unknown":
                    categories.add(category)
        return sorted(categories)
    return setting or []


def enforce_test_min_categories(splits, category_setting):
    for category in test_min_categories_from_setting(splits, category_setting):
        if any(category_from_row_id(item["id"]) == category for item in splits["test"]):
            continue
        moved = False
        for source_split in ("val", "train"):
            for index, item in enumerate(splits[source_split]):
                if category_from_row_id(item["id"]) == category:
                    splits["test"].append(splits[source_split].pop(index))
                    moved = True
                    break
            if moved:
                break
    for split_rows in splits.values():
        split_rows.sort(key=lambda item: item["id"])


def write_dataset(rows, spec, direct_nav, allowed_client_commands, validation, second_experiment_normalized_count):
    train_threshold, val_threshold = split_thresholds(spec)
    splits = {"train": [], "val": [], "test": []}
    for row_item in sorted(rows, key=lambda item: item["id"]):
        bucket = int(hashlib.sha1(row_item["id"].encode("utf-8")).hexdigest()[:8], 16) % 100
        if bucket < train_threshold:
            split = "train"
        elif bucket < val_threshold:
            split = "val"
        else:
            split = "test"
        splits[split].append(row_item)
    enforce_test_min_categories(splits, spec["settings"].get("test_min_categories", []))

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    for split, split_rows in splits.items():
        with (DATASET_DIR / (f"{split}.jsonl")).open("w", encoding="utf-8") as file:
            for item in split_rows:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")

    counts = Counter()
    for item in rows:
        counts[category_from_row_id(item["id"])] += 1

    manifest = {
        "source_examples_dir": project_path(SOURCES_DIR),
        "direct_navigation_source_file": project_path(DIRECT_NAVIGATION_PATH),
        "processed_second_experiment_dir": project_path(PROCESSED_EXP2_DIR),
        "dataset_dir": project_path(DATASET_DIR),
        "generator": project_path(RESOURCES_DIR / "generate_symbolic_dataset.py"),
        "symbolic_spec": project_path(SPEC_PATH),
        "direct_navigation_limit": direct_navigation_limit(spec),
        "client_thread_command_pool_count": len(allowed_client_commands),
        "total_rows": len(rows),
        "splits": {split: len(split_rows) for split, split_rows in splits.items()},
        "category_rows": dict(sorted(counts.items())),
        "validation": validation,
        "second_experiment_normalized_client_thread_commands": second_experiment_normalized_count,
    }
    (DATASET_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (DATASET_DIR / "README.md").write_text(
        "# RobotCodeGenerator Dataset\n\n"
        "Generated by `resources/generate_symbolic_dataset.py` from "
        "`resources/symbolic_spec.yaml`, "
        "`resources/sources/direct_navigation/interndata_n1_r2r_train_instructions.txt`, "
        "and bundled `resources/processed_second_experiment` logs.\n\n"
        "Schema:\n"
        "```json\n"
        "{\"id\": \"...\", \"natural_language\": \"...\", \"target_code\": \"...\"}\n"
        "```\n",
        encoding="utf-8",
    )
    return manifest


def main():
    spec = load_spec()
    all_direct_nav = read_all_direct_navigation()
    direct_nav = read_direct_navigation(direct_navigation_limit(spec), all_direct_nav)
    symbolic_rows = build_symbolic_rows(spec, direct_nav, all_direct_nav)
    write_sources(symbolic_rows)
    source_validation = validate_source_jsonl(all_direct_nav)
    refresh_second_experiment_logs()
    source_rows = collect_source_dataset_rows(direct_nav)
    exp2_rows, normalized_count = collect_second_experiment_rows(all_direct_nav)
    rows = source_rows + exp2_rows
    dataset_memory_validation = validate_dataset_rows(rows, all_direct_nav)
    manifest = write_dataset(
        rows,
        spec,
        direct_nav,
        all_direct_nav,
        {
            "sources": source_validation,
            "dataset_rows_before_write": dataset_memory_validation,
        },
        normalized_count,
    )
    dataset_file_validation = validate_dataset_jsonl(all_direct_nav)
    manifest["validation"]["dataset_jsonl_after_write"] = dataset_file_validation
    (DATASET_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
