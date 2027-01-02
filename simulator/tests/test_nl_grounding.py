import json
from pathlib import Path
import unittest

from simulator.interaction.nl_grounding import (
    NL_SKILL_SCHEMA_PROMPT,
    describe_entity_nl,
    find_sim_id_leaks,
    format_held_nl,
    format_preempted_walk_nl,
    parse_and_resolve_nl_skills,
    resolve_nl_target,
    sanitize_action_error_nl,
    visible_candidate_keys,
)
from simulator.interaction.prompts import assistant_goal
from simulator.transport.isaac_sim_server import serialize_observation


class NLResolutionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.object_desc = {
            "item_1": "carton of milk; visually rendered as white cardboard carton, in kitchen",
            "item_2": "red ceramic mug",
            "item_3": "blue ceramic mug",
            "item_4": "soda can",
            "item_5": "soda can",
            "fridge_dszchb_0": "silver stainless steel fridge, in kitchen",
            "trash_can_1": "black plastic trash can, in kitchen",
            "countertop_tpuwys_3": "white marble countertop, in kitchen",
            "cabinet_abcdef_0": "upper wood cabinet, in kitchen",
            "cabinet_ghijkl_1": "lower wood cabinet, in kitchen",
            "item_hidden": "golden apple",
        }
        self.base_obs = {
            "objects": list(self.object_desc.keys()),
            "objects_are_visible_only": False,
            "_visible_object_keys_full": [
                k for k in self.object_desc if k != "item_hidden"
            ],
            "_visible_object_spatial": {
                "item_4": {"ndc_x": -0.52, "ndc_y": 0.1, "dist_m": 1.8},
                "item_5": {"ndc_x": 0.58, "ndc_y": 0.1, "dist_m": 1.1},
                "cabinet_abcdef_0": {"ndc_x": 0.0, "ndc_y": 0.65, "dist_m": 2.0},
                "cabinet_ghijkl_1": {"ndc_x": 0.0, "ndc_y": -0.45, "dist_m": 2.0},
            },
            "held": [],
            "put_verb": "PutInside",
        }

    def test_schema_prompt_has_zero_sim_id_leaks(self) -> None:
        self.assertEqual(find_sim_id_leaks(NL_SKILL_SCHEMA_PROMPT), [])

    def test_exact_attribute_semantic_synonym_and_trigram_matching(self) -> None:
        # Live semantic description for anonymized item_1
        r_milk = resolve_nl_target("carton of milk", self.base_obs, self.object_desc)
        self.assertTrue(r_milk.ok)
        self.assertEqual(r_milk.entity_key, "item_1")

        # Attribute disambiguation
        r_red = resolve_nl_target("the red mug", self.base_obs, self.object_desc)
        self.assertTrue(r_red.ok)
        self.assertEqual(r_red.entity_key, "item_2")

        r_blue = resolve_nl_target("blue cup", self.base_obs, self.object_desc)
        self.assertTrue(r_blue.ok)
        self.assertEqual(r_blue.entity_key, "item_3")

        # Synonyms
        r_fridge = resolve_nl_target("refrigerator", self.base_obs, self.object_desc)
        self.assertTrue(r_fridge.ok)
        self.assertEqual(r_fridge.entity_key, "fridge_dszchb_0")

        r_bin = resolve_nl_target("garbage bin", self.base_obs, self.object_desc)
        self.assertTrue(r_bin.ok)
        self.assertEqual(r_bin.entity_key, "trash_can_1")

        # Typo / trigram fallback
        r_typo = resolve_nl_target("refridgerator", self.base_obs, self.object_desc)
        self.assertTrue(r_typo.ok)
        self.assertEqual(r_typo.entity_key, "fridge_dszchb_0")

    def test_strict_visibility_enforcement(self) -> None:
        # Hidden item present in obs["objects"] but absent from _visible_object_keys_full
        r_hid = resolve_nl_target("golden apple", self.base_obs, self.object_desc)
        self.assertFalse(r_hid.ok)
        self.assertEqual(r_hid.error_kind, "not_visible")
        self.assertEqual(find_sim_id_leaks(r_hid.error_message), [])

        # objects_are_visible_only=False with no vischeck -> empty candidate list
        obs_opaque = {
            "objects": ["item_1", "item_hidden"],
            "objects_are_visible_only": False,
        }
        self.assertEqual(visible_candidate_keys(obs_opaque), [])
        r_op = resolve_nl_target("carton of milk", obs_opaque, self.object_desc)
        self.assertFalse(r_op.ok)
        self.assertEqual(r_op.error_kind, "not_visible")

        # Fallback to vischeck["visible"] when _visible_object_keys_full is absent
        obs_vc = {
            "objects": ["item_1", "item_hidden"],
            "objects_are_visible_only": False,
            "vischeck": {"visible": ["item_1"]},
        }
        self.assertEqual(visible_candidate_keys(obs_vc), ["item_1"])
        self.assertTrue(resolve_nl_target("milk", obs_vc, self.object_desc).ok)
        self.assertFalse(resolve_nl_target("golden apple", obs_vc, self.object_desc).ok)

    def test_spatial_tiebreak_and_ambiguity_hints(self) -> None:
        # Ambiguous identical soda cans -> left/right hint, zero IDs
        r_amb = resolve_nl_target("soda can", self.base_obs, self.object_desc)
        self.assertFalse(r_amb.ok)
        self.assertEqual(r_amb.error_kind, "ambiguous")
        self.assertIn("left and right", r_amb.error_message)
        self.assertEqual(find_sim_id_leaks(r_amb.error_message), [])

        # Spatial tie-breakers
        r_left = resolve_nl_target("left soda can", self.base_obs, self.object_desc)
        self.assertTrue(r_left.ok)
        self.assertEqual(r_left.entity_key, "item_4")
        self.assertEqual(r_left.spatial_tiebreak, "left")

        r_right = resolve_nl_target("soda can on the right", self.base_obs, self.object_desc)
        self.assertTrue(r_right.ok)
        self.assertEqual(r_right.entity_key, "item_5")
        self.assertEqual(r_right.spatial_tiebreak, "right")

        r_close = resolve_nl_target("closest soda can", self.base_obs, self.object_desc)
        self.assertTrue(r_close.ok)
        self.assertEqual(r_close.entity_key, "item_5")
        self.assertEqual(r_close.spatial_tiebreak, "closest")

        r_far = resolve_nl_target("farthest soda can", self.base_obs, self.object_desc)
        self.assertTrue(r_far.ok)
        self.assertEqual(r_far.entity_key, "item_4")
        self.assertEqual(r_far.spatial_tiebreak, "farthest")

        # Top / bottom tie-break
        r_top = resolve_nl_target("top cabinet", self.base_obs, self.object_desc)
        self.assertTrue(r_top.ok)
        self.assertEqual(r_top.entity_key, "cabinet_abcdef_0")
        r_bot = resolve_nl_target("bottom cabinet", self.base_obs, self.object_desc)
        self.assertTrue(r_bot.ok)
        self.assertEqual(r_bot.entity_key, "cabinet_ghijkl_1")

    def test_place_prepositions_container_fallback_and_hand_guards(self) -> None:
        # Empty hands
        res_empty = parse_and_resolve_nl_skills(
            'place("on the counter")',
            self.base_obs,
            self.object_desc,
        )
        self.assertEqual(res_empty.sim_commands, ())
        self.assertIn("aren't holding anything", res_empty.error_message.lower())
        self.assertEqual(find_sim_id_leaks(res_empty.error_message), [])

        obs_holding = {**self.base_obs, "held": ["item_1"]}
        # Explicit prepositions
        res_in = parse_and_resolve_nl_skills(
            'place("in the fridge")',
            obs_holding,
            self.object_desc,
        )
        self.assertEqual(res_in.sim_commands, ("[PutInside] <item_1> (1) <fridge_dszchb_0> (1)",))

        res_on = parse_and_resolve_nl_skills(
            'place("on the counter")',
            obs_holding,
            self.object_desc,
        )
        self.assertEqual(res_on.sim_commands, ("[Put] <item_1> (1) <countertop_tpuwys_3> (1)",))

        # No preposition -> container_keys / surface_keys
        res_cont = parse_and_resolve_nl_skills(
            'place("top cabinet")',
            obs_holding,
            self.object_desc,
            container_keys=("cabinet_abcdef_0", "fridge_dszchb_0"),
            surface_keys=("countertop_tpuwys_3",),
        )
        self.assertEqual(res_cont.sim_commands, ("[PutInside] <item_1> (1) <cabinet_abcdef_0> (1)",))

        res_surf = parse_and_resolve_nl_skills(
            'place("counter")',
            obs_holding,
            self.object_desc,
            container_keys=("cabinet_abcdef_0", "fridge_dszchb_0"),
            surface_keys=("countertop_tpuwys_3",),
        )
        self.assertEqual(res_surf.sim_commands, ("[Put] <item_1> (1) <countertop_tpuwys_3> (1)",))

        # Pick with hands full -> ID-free error naming NL held item
        res_full = parse_and_resolve_nl_skills(
            'pick("red mug")',
            obs_holding,
            self.object_desc,
        )
        self.assertEqual(res_full.sim_commands, ())
        self.assertIn("carton of milk", res_full.error_message)
        self.assertEqual(find_sim_id_leaks(res_full.error_message), [])

    def test_all_skills_and_reject_raw_bracketed_commands(self) -> None:
        res = parse_and_resolve_nl_skills(
            "\n".join(
                [
                    'go_to("refrigerator")',
                    'open("fridge")',
                    'pick("carton of milk")',
                    'close("refrigerator")',
                    'look_at("red mug")',
                    "turn_left(30)",
                    "turn_right()",
                    "forward(2)",
                    "look_around()",
                    "look_scan",
                    'speak("Heading over.")',
                ]
            ),
            self.base_obs,
            self.object_desc,
        )
        self.assertEqual(res.error_message, "")
        self.assertEqual(
            res.sim_commands,
            (
                "[Walk] <fridge_dszchb_0> (1)",
                "[Open] <fridge_dszchb_0> (1)",
                "[Grab] <item_1> (1)",
                "[Close] <fridge_dszchb_0> (1)",
                "[LookAt] <item_2> (1)",
                "[TurnLeft] 30",
                "[TurnRight]",
                "[Forward] 2",
                "[LookAround]",
                "[LookScan]",
            ),
        )
        self.assertEqual(res.inline_speak, "Heading over.")

        res_stop = parse_and_resolve_nl_skills("stop()\nlook_around()", self.base_obs, self.object_desc)
        self.assertTrue(res_stop.stop_requested)
        self.assertEqual(res_stop.sim_commands, ())

        res_done = parse_and_resolve_nl_skills("done", self.base_obs, self.object_desc)
        self.assertTrue(res_done.done_requested)
        self.assertEqual(res_done.sim_commands, ())

        # Raw bracketed sim command must be rejected cleanly
        res_bad = parse_and_resolve_nl_skills("[Walk] <item_1> (1)", self.base_obs, self.object_desc)
        self.assertEqual(res_bad.sim_commands, ())
        self.assertTrue(res_bad.error_message)
        self.assertEqual(find_sim_id_leaks(res_bad.error_message), [])

    def test_sanitizers_and_assistant_goal_target_pseudo_key(self) -> None:
        self.assertEqual(describe_entity_nl("item_99", {}), "object")
        self.assertEqual(describe_entity_nl("unit_a", {}), "object")
        self.assertEqual(describe_entity_nl("surf_2", {}), "object")
        self.assertNotIn("in kitchen", describe_entity_nl("item_1", self.object_desc))

        held_str = format_held_nl(["item_1", "item_99"], self.object_desc)
        self.assertIn("carton of milk", held_str)
        self.assertEqual(find_sim_id_leaks(held_str), [])

        pw_str = format_preempted_walk_nl("[Walk] <fridge_dszchb_0> (1)", self.object_desc)
        self.assertIn("silver stainless steel fridge", pw_str)
        self.assertEqual(find_sim_id_leaks(pw_str), [])

        for raw_err in (
            "ALREADY standing at <item_1> (1) (walk_no_motion)",
            "RuntimeError: [Grab] <item_1> (1) failed: OUT_OF_REACH",
            "CommandParseError: human_action_wrong_arity on fridge_dszchb_0",
            "NOT_VISIBLE: <surf_4> (1)",
            "ALREADY_HOLDING <item_2> (1)",
            "BLOCKED moving toward <unit_b> (1)",
        ):
            san = sanitize_action_error_nl(raw_err, object_desc=self.object_desc)
            self.assertEqual(find_sim_id_leaks(san), [], f"leak in {san!r} from {raw_err!r}")

        # prompts.assistant_goal must suppress checklist phrasing when target is a pseudo key
        g = assistant_goal(
            "sort the bottles",
            [{"obj": "bottle_1", "target": "unit_a", "kind": "inside"}],
        )
        self.assertEqual(g, "sort the bottles")

    def test_serialize_observation_hides_spatial_from_agent_profile(self) -> None:
        obs = {
            "held": [],
            "objects": ["item_1"],
            "objects_are_visible_only": True,
            "_visible_object_keys_full": ["item_1"],
            "_visible_object_spatial": {"item_1": {"ndc_x": 0.1, "ndc_y": 0.2, "dist_m": 1.5}},
        }
        agent_out = serialize_observation(obs, profile="agent")
        debug_out = serialize_observation(obs, profile="debug")
        self.assertNotIn("_visible_object_spatial", agent_out)
        self.assertNotIn("_visible_object_keys_full", agent_out)
        self.assertEqual(debug_out["_visible_object_spatial"], obs["_visible_object_spatial"])

    def test_taskpack_spec_exposes_container_and_surface_keys(self) -> None:
        from simulator.interaction.taskpack_interaction import adapt_taskpack, load_opening_catalog

        repo_root = Path(__file__).resolve().parents[2]
        catalog_path = repo_root / "benchmark" / "tasks" / "interaction_openings.json"
        self.assertTrue(catalog_path.is_file(), f"missing opening catalog: {catalog_path}")
        opening_catalog = load_opening_catalog(str(catalog_path))
        packs = sorted((repo_root / "benchmark" / "tasks").rglob("*.taskpack.json"))
        self.assertTrue(packs, "expected at least one .taskpack.json")
        tested = 0
        for p in packs:
            raw = json.loads(p.read_text(encoding="utf-8"))
            world = (raw.get("executable_spec") or {}).get("world") or {}
            if not (world.get("containers") or {}) and not (world.get("fixtures") or {}):
                continue
            spec = adapt_taskpack(raw, opening_catalog)
            self.assertIsInstance(spec.container_keys, tuple)
            self.assertIsInstance(spec.surface_keys, tuple)
            self.assertEqual(len(spec.container_keys), len(world.get("containers") or {}))
            self.assertEqual(len(spec.surface_keys), len(world.get("fixtures") or {}))
            tested += 1
            if tested >= 2:
                break
        self.assertGreaterEqual(tested, 1, "expected at least one taskpack with containers/fixtures")

    def test_audit_round1_regressions(self) -> None:
        from simulator.interaction.nl_grounding import parse_nl_action_lines
        from simulator.interaction.taskpack_interaction import _without_private_outcome_state

        # 1. Expanded pseudo-ID and hash-ID leak detection and scrubbing
        leaked_ids = (
            "unit_a_2",
            "target_1",
            "dest_2",
            "landmark_3",
            "object_1",
            "prop_5",
            "entity_7",
            "surface_2",
            "coffee_table_abcdef_0",
            "wall_mounted_shelf_xyzabc_1",
            "item_doc_2",
            "surf_start",
        )
        for bad_id in leaked_ids:
            self.assertTrue(find_sim_id_leaks(bad_id), f"missed leak for {bad_id!r}")
            san = sanitize_action_error_nl(f"failed on {bad_id}", object_desc={})
            self.assertEqual(find_sim_id_leaks(san), [], f"scrub failed for {bad_id!r}: {san!r}")

        # 2. describe_entity_nl catches embedded IDs BEFORE underscore replacement
        #    and preserves legitimate 'in <phrase>' modifiers without a comma
        desc_map = {
            "x1": "red mug (item_12)",
            "x2": "fridge_dszchb_0",
            "x3": "put in sink",
            "x4": "jar with label in blue",
            "x5": "bottle in red",
        }
        for k in ("x1", "x2"):
            d = describe_entity_nl(k, desc_map)
            self.assertEqual(find_sim_id_leaks(d), [], f"leak in {d!r}")
            self.assertNotIn("item 12", d)
            self.assertNotIn("fridge dszchb 0", d)
        self.assertEqual(describe_entity_nl("x3", desc_map), "put in sink")
        self.assertEqual(describe_entity_nl("x4", desc_map), "jar with label in blue")
        self.assertEqual(describe_entity_nl("x5", desc_map), "bottle in red")

        # 3. prompts.assistant_goal suppresses target/obj pseudo keys
        for goal_entry in (
            {"obj": "apple", "target": "target_1", "kind": "inside"},
            {"obj": "apple", "target": "unit_a_2", "kind": "inside"},
            {"obj": "container_3", "target": "sink", "kind": "on"},
        ):
            self.assertEqual(
                assistant_goal("tidy the kitchen", [goal_entry]),
                "tidy the kitchen",
            )

        # 4. Widened _EXC_PREFIX_RE strips non-standard exception prefixes
        for prefix in ("CustomErr", "OddFailure", "RuntimeErrorSub"):
            san = sanitize_action_error_nl(f"{prefix}: cannot open drawer")
            self.assertEqual(san, "cannot open drawer")

        # 5. Authoritative object_desc not diluted by _readable(key),
        #    error_message scrubbed, bool/NaN/missing spatial rows rejected,
        #    spatial contradiction rejected ("front door" vs "back door")
        door_desc = {
            "front_door_entity": "wooden door",
            "item_12": "blue cup",
            "back_door_key": "back door",
            "front_door_key": "front door",
        }
        door_obs = {
            "objects": list(door_desc.keys()),
            "objects_are_visible_only": False,
            "_visible_object_keys_full": ["front_door_entity", "back_door_key", "front_door_key"],
            "_visible_object_spatial": {},
        }
        r_fd = resolve_nl_target("front door", door_obs, door_desc)
        self.assertTrue(r_fd.ok)
        self.assertEqual(r_fd.entity_key, "front_door_key")

        # Only back door visible -> "front door" must NOT collide with "back door"
        only_back_obs = {
            "objects": ["back_door_key"],
            "objects_are_visible_only": False,
            "_visible_object_keys_full": ["back_door_key"],
            "_visible_object_spatial": {},
        }
        r_nb = resolve_nl_target("front door", only_back_obs, door_desc)
        self.assertFalse(r_nb.ok)
        self.assertEqual(r_nb.error_kind, "not_visible")

        # Error message from unresolved pseudo-ID query must not leak the ID
        r_leak_q = resolve_nl_target("item_12", door_obs, door_desc)
        self.assertFalse(r_leak_q.ok)
        self.assertEqual(find_sim_id_leaks(r_leak_q.error_message), [])

        # Bool / NaN / missing spatial rows refuse tie-break instead of dropping candidates
        for bad_spatial in (
            {
                "item_4": {"ndc_x": True, "ndc_y": 0.0, "dist_m": 1.0},
                "item_5": {"ndc_x": 0.5, "ndc_y": 0.0, "dist_m": 1.0},
            },
            {
                "item_4": {"ndc_x": float("nan"), "ndc_y": 0.0, "dist_m": 1.0},
                "item_5": {"ndc_x": 0.5, "ndc_y": 0.0, "dist_m": 1.0},
            },
            {
                "item_4": {"ndc_x": -0.5, "ndc_y": 0.0, "dist_m": 1.0},
            },
        ):
            bad_obs = {**self.base_obs, "_visible_object_spatial": bad_spatial}
            r_bad_sp = resolve_nl_target("left soda can", bad_obs, self.object_desc)
            self.assertFalse(r_bad_sp.ok)
            self.assertEqual(r_bad_sp.error_kind, "ambiguous")

        # 6. Action parser hardening
        for bad_line in (
            'go_to("red mug"); turn_left(10)',
            "pick(\"red mug')",
        ):
            acts, err = parse_nl_action_lines(bad_line)
            self.assertEqual(acts, [])
            self.assertTrue(err, f"expected error for {bad_line!r}")

        acts_sp, err_sp = parse_nl_action_lines('speak("hello (world)")')
        self.assertEqual(err_sp, "")
        self.assertEqual(len(acts_sp), 1)
        self.assertEqual(acts_sp[0].verb, "speak")
        self.assertEqual(acts_sp[0].arg, "hello (world)")

        res_under = parse_and_resolve_nl_skills("forward(1_0)", self.base_obs, self.object_desc)
        self.assertEqual(res_under.sim_commands, ())
        self.assertTrue(res_under.error_message)

        # 7. Multi-line held_sim tracking and stop() discarding earlier commands
        res_double_pick = parse_and_resolve_nl_skills(
            'pick("carton of milk")\npick("red mug")',
            self.base_obs,
            self.object_desc,
        )
        self.assertEqual(res_double_pick.sim_commands, ())
        self.assertTrue(res_double_pick.error_message)
        self.assertEqual(find_sim_id_leaks(res_double_pick.error_message), [])

        res_pick_place = parse_and_resolve_nl_skills(
            'pick("carton of milk")\nplace("on the counter")',
            self.base_obs,
            self.object_desc,
        )
        self.assertEqual(res_pick_place.error_message, "")
        self.assertEqual(
            res_pick_place.sim_commands,
            (
                "[Grab] <item_1> (1)",
                "[Put] <item_1> (1) <countertop_tpuwys_3> (1)",
            ),
        )

        res_stop_late = parse_and_resolve_nl_skills(
            'go_to("counter")\nstop()',
            self.base_obs,
            self.object_desc,
        )
        self.assertTrue(res_stop_late.stop_requested)
        self.assertEqual(res_stop_late.sim_commands, ())

        # 8. _without_private_outcome_state strips _visible_object_spatial
        stripped = _without_private_outcome_state(
            {
                "held": [],
                "_visible_object_spatial": {"item_1": {"ndc_x": 0.0, "ndc_y": 0.0, "dist_m": 1.0}},
                "_visible_object_keys_full": ["item_1"],
            }
        )
        self.assertNotIn("_visible_object_spatial", stripped)
        self.assertNotIn("_visible_object_keys_full", stripped)
        self.assertEqual(stripped, {"held": []})

    def test_audit_round2_regressions(self) -> None:
        from simulator.interaction.nl_grounding import parse_nl_action_lines

        # 1. Unknown-verb errors must not leak guard/pseudo/hash IDs
        for bad_call in (
            'human_action_bad("x")',
            'item_1("x")',
            'fridge_dszchb_0("x")',
        ):
            acts, err = parse_nl_action_lines(bad_call)
            self.assertEqual(acts, [])
            self.assertTrue(err)
            self.assertEqual(find_sim_id_leaks(err), [], f"leak in {err!r} from {bad_call!r}")

        # 2. Angle-bracket handles with whitespace must be scrubbed everywhere
        san_ws = sanitize_action_error_nl("failed on <foo bar>")
        self.assertEqual(find_sim_id_leaks(san_ws), [])
        r_ws = resolve_nl_target("red <foo bar>", self.base_obs, self.object_desc)
        self.assertFalse(r_ws.ok)
        self.assertEqual(find_sim_id_leaks(r_ws.error_message), [])
        d_ws = describe_entity_nl("k1", {"k1": "mug <a b>"})
        self.assertEqual(find_sim_id_leaks(d_ws), [])
        self.assertNotEqual(d_ws, "k1")

        # 3. Unquoted speak(...) must not swallow extra commands on the same line
        for bad_speak in (
            "speak(hello) turn_left(90)",
            "speak(first) extra speak(second)",
        ):
            acts, err = parse_nl_action_lines(bad_speak)
            self.assertEqual(acts, [])
            self.assertTrue(err, f"expected error for {bad_speak!r}")

        # 4. Symmetric _OPPOSING_SPATIAL rejects backmost/frontmost/bottommost contradictions
        for query, desc_text in (
            ("front door", "backmost door"),
            ("back door", "frontmost door"),
            ("top shelf", "bottommost shelf"),
            ("bottom shelf", "topmost shelf"),
        ):
            obs_one = {
                "objects": ["a"],
                "objects_are_visible_only": False,
                "_visible_object_keys_full": ["a"],
                "_visible_object_spatial": {},
            }
            r_opp = resolve_nl_target(query, obs_one, {"a": desc_text})
            self.assertFalse(r_opp.ok, f"expected rejection for {query!r} vs {desc_text!r}")

        # 5. Unambiguous full-query spatial matches succeed even on longer descriptions
        long_desc = {
            "d1": "front wooden door, large dark oak frame",
            "d2": "wooden door, large dark oak frame",
            "c1": "upper cabinet on the left wall",
            "c2": "cabinet on the right wall",
        }
        long_obs = {
            "objects": list(long_desc.keys()),
            "objects_are_visible_only": False,
            "_visible_object_keys_full": list(long_desc.keys()),
            "_visible_object_spatial": {},
        }
        r_ld = resolve_nl_target("front wooden door", long_obs, long_desc)
        self.assertTrue(r_ld.ok)
        self.assertEqual(r_ld.entity_key, "d1")
        r_lc = resolve_nl_target("upper cabinet", long_obs, long_desc)
        self.assertTrue(r_lc.ok)
        self.assertEqual(r_lc.entity_key, "c1")

        # 6. done() clears earlier sim_commands and preserves trailing speak(...)
        res_done_early = parse_and_resolve_nl_skills(
            'go_to("red mug")\ndone()',
            self.base_obs,
            self.object_desc,
        )
        self.assertTrue(res_done_early.done_requested)
        self.assertEqual(res_done_early.sim_commands, ())

        res_done_speak = parse_and_resolve_nl_skills(
            'done()\nspeak("all done")',
            self.base_obs,
            self.object_desc,
        )
        self.assertTrue(res_done_speak.done_requested)
        self.assertEqual(res_done_speak.sim_commands, ())
        self.assertEqual(res_done_speak.inline_speak, "all done")

        # 7. Partial errors return empty sim_commands atomically
        for bad_block in (
            'go_to("red mug")\nforward(1_0)',
            'pick("red mug")\nplace("hidden shelf")',
        ):
            res_part = parse_and_resolve_nl_skills(bad_block, self.base_obs, self.object_desc)
            self.assertEqual(res_part.sim_commands, (), f"non-empty cmds for {bad_block!r}")
            self.assertTrue(res_part.error_message)

    def test_audit_round3_regressions(self) -> None:
        # 1. prefer_containers +0.03 boost must not push partial matches past raw 0.85
        q_long = "front w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 cabinet"
        d_long = "back w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 cabinet"
        obs_c = {
            "objects": ["c1"],
            "objects_are_visible_only": False,
            "_visible_object_keys_full": ["c1"],
            "_visible_object_spatial": {},
        }
        res_open = parse_and_resolve_nl_skills(
            f'open("{q_long}")', obs_c, {"c1": d_long}, container_keys=("c1",)
        )
        self.assertEqual(res_open.sim_commands, ())
        self.assertTrue(res_open.error_message)

        # 2. parse_nl_action_lines rejects angle-bracket handles containing whitespace
        for bad_angle in ('go_to("<red mug>")', 'go_to("<item_1 >")', 'speak("<foo bar>")'):
            res_ang = parse_and_resolve_nl_skills(bad_angle, self.base_obs, self.object_desc)
            self.assertEqual(res_ang.sim_commands, (), f"should reject {bad_angle!r}")
            self.assertTrue(res_ang.error_message, f"expected error for {bad_angle!r}")

        # 3. Symmetric cue/opposite rules for rear, uppermost, lowermost
        for query, desc_text in (
            ("rear door", "front door"),
            ("front door", "rear door"),
            ("uppermost shelf", "lower shelf"),
            ("lowermost shelf", "upper shelf"),
            ("bottom shelf", "uppermost shelf"),
            ("top shelf", "lowermost shelf"),
        ):
            obs_one = {
                "objects": ["a"],
                "objects_are_visible_only": False,
                "_visible_object_keys_full": ["a"],
                "_visible_object_spatial": {},
            }
            r_opp = resolve_nl_target(query, obs_one, {"a": desc_text})
            self.assertFalse(r_opp.ok, f"expected rejection for {query!r} vs {desc_text!r}")

        # 4. IEEE 754 rounding at 1.0 - 0.95 must still tie exact-token word-order matches
        obs_m = {
            "objects": ["m1", "m2"],
            "objects_are_visible_only": False,
            "_visible_object_keys_full": ["m1", "m2"],
            "_visible_object_spatial": {},
        }
        r_tie = resolve_nl_target("red mug", obs_m, {"m1": "red mug", "m2": "mug red"})
        self.assertFalse(r_tie.ok)
        self.assertEqual(r_tie.error_kind, "ambiguous")
        self.assertEqual(set(r_tie.candidates), {"m1", "m2"})

    def test_audit_round4_regressions(self) -> None:
        # 1. Spatial-cue query must NOT match unrelated object class via spatial token alone
        for query, desc_text in (
            ("front mug", "front bowl"),
            ("left bottle", "left trash can"),
            ("top plate", "top cabinet"),
            ("back apple", "back door"),
            ("rear cup", "rear shelf"),
        ):
            obs_one = {
                "objects": ["x"],
                "objects_are_visible_only": False,
                "_visible_object_keys_full": ["x"],
                "_visible_object_spatial": {},
            }
            r_cls = resolve_nl_target(query, obs_one, {"x": desc_text})
            self.assertFalse(r_cls.ok, f"{query!r} wrongly matched {desc_text!r}")

        # 2. Leak-bearing raw keys must NOT match via _readable(key) fallback
        obs_lk = {
            "objects": ["back_door-item_1", "foo-fridge_dszchb_0"],
            "objects_are_visible_only": False,
            "_visible_object_keys_full": ["back_door-item_1", "foo-fridge_dszchb_0"],
            "_visible_object_spatial": {},
        }
        for bad_q in ("item_1", "front door", "fridge_dszchb_0"):
            r_lk = resolve_nl_target(bad_q, obs_lk, {})
            self.assertFalse(r_lk.ok, f"{bad_q!r} wrongly matched redacted key: {r_lk}")

        # 3. Multiple spatial cues must ALL be checked for contradictions
        for query, desc_text in (
            ("upper right cabinet", "lower right cabinet"),
            ("leftmost top shelf", "leftmost bottom shelf"),
            ("front left mug", "back left mug"),
        ):
            obs_one = {
                "objects": ["x"],
                "objects_are_visible_only": False,
                "_visible_object_keys_full": ["x"],
                "_visible_object_spatial": {},
            }
            r_ms = resolve_nl_target(query, obs_one, {"x": desc_text})
            self.assertFalse(r_ms.ok, f"{query!r} wrongly matched {desc_text!r}")

        # 4. Nested angle brackets <<...>> must be scrubbed everywhere without stray '<' or '>'
        san_nest = sanitize_action_error_nl("ALREADY standing at <<apple>> (1)")
        self.assertNotIn("<", san_nest)
        self.assertNotIn(">", san_nest)
        pw_nest = format_preempted_walk_nl("[Walk] <<apple>> (1)")
        self.assertNotIn("<", pw_nest)
        self.assertNotIn(">", pw_nest)
        san_nest2 = sanitize_action_error_nl("failed on <<item_1>>")
        self.assertNotIn("<", san_nest2)
        self.assertNotIn(">", san_nest2)

        # 5. Zero-arg skills reject unexpected arguments
        for bad_zero in ('done("wait no")', 'look_around("item_1")', 'stop("now")', "look_scan(1)"):
            res_z = parse_and_resolve_nl_skills(bad_zero, self.base_obs, self.object_desc)
            self.assertEqual(res_z.sim_commands, (), f"should reject {bad_zero!r}")
            self.assertFalse(res_z.done_requested, f"should reject {bad_zero!r}")
            self.assertFalse(res_z.stop_requested, f"should reject {bad_zero!r}")
            self.assertTrue(res_z.error_message, f"expected error for {bad_zero!r}")

    def test_audit_round5_regressions(self) -> None:
        # 1. Asymmetric/deeply nested and unmatched angle brackets leave no stray '<' or '>'
        for raw_err in (
            "failed on <a <b c>>",
            "failed on <a<b<c>>>",
            "failed on <foo>>",
            "failed on <<foo>",
        ):
            san = sanitize_action_error_nl(raw_err)
            self.assertNotIn("<", san, f"stray '<' in {san!r} from {raw_err!r}")
            self.assertNotIn(">", san, f"stray '>' in {san!r} from {raw_err!r}")
        pw = format_preempted_walk_nl("[Walk] <item_1> (1)", {"item_1": "red <a <b c>>"})
        self.assertNotIn("<", pw)
        self.assertNotIn(">", pw)

        # 2. Multi-cue spatial tie-break resolves the right quadrant
        quad_obs = {
            "objects": ["ul", "ur", "lr", "ll"],
            "objects_are_visible_only": False,
            "_visible_object_keys_full": ["ul", "ur", "lr", "ll"],
            "_visible_object_spatial": {
                "ul": {"ndc_x": -0.5, "ndc_y": 0.5, "dist_m": 2.0},
                "ur": {"ndc_x": 0.4, "ndc_y": 0.5, "dist_m": 2.0},
                "lr": {"ndc_x": 0.6, "ndc_y": -0.5, "dist_m": 2.0},
                "ll": {"ndc_x": -0.6, "ndc_y": -0.5, "dist_m": 2.0},
            },
        }
        quad_desc = {k: "wood cabinet" for k in ("ul", "ur", "lr", "ll")}
        r_ur = resolve_nl_target("upper right cabinet", quad_obs, quad_desc)
        self.assertTrue(r_ur.ok)
        self.assertEqual(r_ur.entity_key, "ur")
        r_ul = resolve_nl_target("upper left cabinet", quad_obs, quad_desc)
        self.assertTrue(r_ul.ok)
        self.assertEqual(r_ul.entity_key, "ul")

        # 3. Underscore-prefixed pseudo-IDs and guard enums are caught and scrubbed
        for bad_tok in ("kitchen_item_1", "foo_item_1_bar", "my_human_action_bad"):
            self.assertTrue(find_sim_id_leaks(bad_tok), f"missed leak: {bad_tok!r}")
            san = sanitize_action_error_nl(f"err {bad_tok}")
            self.assertEqual(find_sim_id_leaks(san), [], f"scrub failed: {san!r}")
        self.assertEqual(describe_entity_nl("kitchen_item_1", {}), "object")
        r_pref = resolve_nl_target(
            "item 1",
            {
                "objects": ["kitchen_item_1"],
                "objects_are_visible_only": False,
                "_visible_object_keys_full": ["kitchen_item_1"],
                "_visible_object_spatial": {},
            },
            {},
        )
        self.assertFalse(r_pref.ok)

        # 4. Pure prepositional spatial queries do not match unrelated objects via 'in'/'on'
        for q_pure, d_text in (
            ("in the back", "in the front mug"),
            ("in front", "in the back mug"),
            ("on the left", "on the right bowl"),
            ("on the right", "on the left bowl"),
            ("in the back", "in the mug"),
        ):
            r_pure = resolve_nl_target(
                q_pure,
                {
                    "objects": ["a"],
                    "objects_are_visible_only": False,
                    "_visible_object_keys_full": ["a"],
                    "_visible_object_spatial": {},
                },
                {"a": d_text},
            )
            self.assertFalse(r_pure.ok, f"{q_pure!r} wrongly matched {d_text!r}")

    def test_audit_round6_regressions(self) -> None:
        # Pure prepositional spatial phrases must fail closed instead of matching 'in'/'on'
        for q_pure, d_text in (
            ("in the front", "in the fridge"),
            ("on the top", "mug on the table"),
            ("on the bottom", "mug on the table"),
            ("on the back", "mug on the table"),
            ("on top", "mug on the table"),
            ("in the upper left", "in the fridge"),
            ("in the lower right", "in the fridge"),
            ("the left", "the mug"),
        ):
            r_pure = resolve_nl_target(
                q_pure,
                {
                    "objects": ["a"],
                    "objects_are_visible_only": False,
                    "_visible_object_keys_full": ["a"],
                    "_visible_object_spatial": {},
                },
                {"a": d_text},
            )
            self.assertFalse(r_pure.ok, f"{q_pure!r} wrongly matched {d_text!r}")

        # Non-place prepositional target queries ignore 'in'/'on'
        obs_s = {
            "objects": ["s", "m"],
            "objects_are_visible_only": False,
            "_visible_object_keys_full": ["s", "m"],
            "_visible_object_spatial": {},
            "held": [],
        }
        r_sink = resolve_nl_target("in the sink", obs_s, {"s": "steel sink", "m": "mug in trash"})
        self.assertTrue(r_sink.ok)
        self.assertEqual(r_sink.entity_key, "s")
        res_bad_go = parse_and_resolve_nl_skills(
            'go_to("in sink")',
            {**obs_s, "_visible_object_keys_full": ["m"]},
            {"m": "red mug in trash"},
        )
        self.assertEqual(res_bad_go.sim_commands, ())
        self.assertTrue(res_bad_go.error_message)

    def test_isaac_env_vis_record_resets_vis_spatial(self) -> None:
        try:
            import numpy  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("requires numpy")

        from contextlib import nullcontext
        from simulator.environment.isaac_env import IsaacEnv

        env_stub = object.__new__(IsaacEnv)
        env_stub._vis_full = {"item_1"}
        env_stub._vis_spatial = {"item_1": {"ndc_x": 0.0, "ndc_y": 0.0, "dist_m": 1.0}}
        env_stub.collect_camera = False
        env_stub._vis_mode = lambda: "on"
        env_stub.scene_obj = object()
        self.assertIsNone(env_stub._vis_record())
        self.assertIsNone(env_stub._vis_spatial)
        self.assertIsNone(env_stub._vis_full)

        def _boom():
            env_stub._vis_spatial = {"stale": {"ndc_x": 0.0, "ndc_y": 0.0, "dist_m": 1.0}}
            raise RuntimeError("vischeck boom")

        env_stub.collect_camera = True
        env_stub._vis_spatial = {"item_1": {"ndc_x": 0.0, "ndc_y": 0.0, "dist_m": 1.0}}
        env_stub._timed = lambda _name: nullcontext()
        env_stub._vis_compute = _boom
        rec_err = env_stub._vis_record()
        self.assertIn("error", rec_err)
        self.assertIsNone(env_stub._vis_spatial)
        self.assertIsNone(env_stub._vis_full)

    def test_nav_memory_keys_only_for_go_to_and_no_spatial_tiebreak(self) -> None:
        desc = {
            "breakfast_table": "breakfast table, in dining room 0",
            "drink_counter": "countertop, in kitchen 0",
            "can_a": "soda can, in kitchen 0",
            "can_b": "soda can, in kitchen 0",
            "fridge_1": "silver fridge, in kitchen 0",
            "mug_1": "red mug, in kitchen 0",
        }
        cur_obs = {
            "objects": ["drink_counter", "mug_1"],
            "objects_are_visible_only": True,
            "_visible_object_keys_full": ["drink_counter"],
            # Deliberate spatial entries for out-of-view memory keys to prove they are ignored.
            "_visible_object_spatial": {
                "can_a": {"ndc_x": -0.6, "ndc_y": 0.0, "dist_m": 1.0},
                "can_b": {"ndc_x": 0.6, "ndc_y": 0.0, "dist_m": 1.0},
            },
            "held": [],
        }
        nav_mem = frozenset({"breakfast_table", "can_a", "can_b", "fridge_1", "mug_1"})

        # go_to resolves previously seen out-of-view landmark
        r_go = parse_and_resolve_nl_skills(
            'go_to("breakfast table")', cur_obs, desc, nav_memory_keys=nav_mem
        )
        self.assertEqual(r_go.error_message, "")
        self.assertEqual(r_go.sim_commands, ("[Walk] <breakfast_table> (1)",))
        self.assertTrue(r_go.grounding_results[0].ok)

        # go_to ignores current-frame spatial cues on memory targets -> ambiguous
        r_amb = parse_and_resolve_nl_skills(
            'go_to("left soda can")', cur_obs, desc, nav_memory_keys=nav_mem
        )
        self.assertEqual(r_amb.sim_commands, ())
        self.assertEqual(r_amb.grounding_results[0].error_kind, "ambiguous")

        # go_to rejects never-seen target
        r_unseen = parse_and_resolve_nl_skills(
            'go_to("garage shelf")', cur_obs, desc, nav_memory_keys=nav_mem
        )
        self.assertEqual(r_unseen.sim_commands, ())
        self.assertEqual(r_unseen.grounding_results[0].error_kind, "not_visible")

        # Non-navigation verbs MUST NOT resolve via nav_memory_keys
        for cmd, held in (
            ('pick("red mug")', []),
            ('place("on breakfast table")', ["mug_1"]),
            ('open("silver fridge")', []),
            ('close("silver fridge")', []),
            ('look_at("breakfast table")', []),
        ):
            r_no = parse_and_resolve_nl_skills(
                cmd, {**cur_obs, "held": held}, desc, nav_memory_keys=nav_mem
            )
            self.assertEqual(r_no.sim_commands, (), f"unexpected resolve for {cmd!r}")
            self.assertEqual(
                r_no.grounding_results[0].error_kind,
                "not_visible",
                f"wrong error_kind for {cmd!r}: {r_no}",
            )

    def test_sanitize_action_error_strips_pose_yaw_and_action_num(self) -> None:
        raw = (
            "Your last command '[Forward] 3' did NOT fully succeed "
            "(forward 1.80 m from (5.88,-0.95) yaw=-54: only 0.75 m clear ahead (wall/furniture))."
        )
        san = sanitize_action_error_nl(raw)
        self.assertEqual(san, "The path ahead is blocked; try turning or moving around.")
        self.assertNotIn("yaw", san.lower())
        self.assertNotIn("5.88", san)

        from simulator.interaction.nl_grounding import _scrub_sim_tokens

        scrubbed = _scrub_sim_tokens(
            "Your last command '[Forward] 3' stopped from (4.69, -1.08) yaw=-114"
        )
        self.assertNotIn("action 3", scrubbed.lower())
        self.assertNotIn("4.69", scrubbed)
        self.assertNotIn("yaw", scrubbed.lower())
        self.assertNotIn("from", scrubbed.lower())

    def test_gate_c_1121476_head_scoring_multiframe_spatial_and_error_label(self) -> None:
        # 1. Verbose query with relational head matches head noun strongly, NOT tied at 0.72 with modifier nouns.
        obs = {
            "_visible_object_keys_full": ["drink_counter", "vodka_bottle", "wall_cabinet"],
            "_visible_object_spatial": {
                "drink_counter": {"ndc_x": -0.5, "ndc_y": 0.0, "dist_m": 2.0},
                "vodka_bottle": {"ndc_x": 0.0, "ndc_y": 0.0, "dist_m": 1.8},
                "wall_cabinet": {"ndc_x": 0.4, "ndc_y": 0.3, "dist_m": 2.2},
            },
        }
        desc = {
            "drink_counter": "wooden countertop",
            "vodka_bottle": "silver bottle",
            "wall_cabinet": "wall cabinet",
        }
        q = "counter with the dark bottle and the silver bottle on the wooden countertop near the cabinets on the left side of the room"
        res = resolve_nl_target(q, obs, desc)
        self.assertTrue(res.ok, res)
        self.assertEqual(res.entity_key, "drink_counter")

        # 2. Ambiguous / unseen error labels use ungarbled raw_query (no mid-phrase cue excision).
        obs_amb = {
            "_visible_object_keys_full": ["c_left", "c_right"],
            "_visible_object_spatial": {
                "c_left": {"ndc_x": -0.4, "ndc_y": 0.0, "dist_m": 2.0},
                "c_right": {"ndc_x": 0.4, "ndc_y": 0.0, "dist_m": 2.0},
            },
        }
        desc_amb = {"c_left": "wooden counter", "c_right": "wooden counter"}
        res_unseen = resolve_nl_target(
            "red mug near the cabinets on the left side of the room", obs_amb, desc_amb
        )
        self.assertFalse(res_unseen.ok)
        self.assertIn("left side of the room", res_unseen.error_message)
        self.assertNotIn("cabinets side of the room", res_unseen.error_message)

        # 3. Absent head noun with matching modifier MUST return not_visible (no false match).
        for q_bad, v_desc in (
            ("bottle near counter", {"c1": "wooden counter"}),
            ("silver bottle by the counter", {"c1": "wooden counter"}),
            ("mug with water inside", {"w1": "bottle of water"}),
            ("glass beside the bottle", {"b1": "bottle of water"}),
            ("bottle of water in the blue sink", {"s1": "blue sink"}),
            ("glass on the blue table", {"t1": "blue table"}),
            ("bottle of water with red cap", {"v1": "bottle of vodka"}),
            ("blue mug with white handle", {"m1": "red mug"}),
        ):
            r_bad = resolve_nl_target(
                q_bad,
                {"_visible_object_keys_full": list(v_desc.keys())},
                v_desc,
            )
            self.assertFalse(r_bad.ok, f"expected reject for {q_bad!r} vs {v_desc}, got {r_bad}")

    def test_gate_c_1121476_multiframe_visible_names_spatial(self) -> None:
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("requires numpy")
        from unittest.mock import patch
        from simulator.environment.isaac_env import IsaacEnv

        desc_amb = {"c_left": "wooden counter", "c_right": "wooden counter"}
        env = IsaacEnv.__new__(IsaacEnv)
        env.ctx = {"W": 960, "Hh": 760}

        class _FakeScene:
            nav_grid = None
            wall_sdf_grid = None

            @staticmethod
            def entity_aabbs(names):
                aabbs = {
                    "c_left": (np.array([-2.1, 2.0, 0.8]), np.array([-1.9, 2.2, 1.0])),
                    "c_right": (np.array([1.9, 2.0, 0.8]), np.array([2.1, 2.2, 1.0])),
                }
                return {n: aabbs[n] for n in names if n in aabbs}

        env.scene_obj = _FakeScene()

        def _fake_vis_frame_hits(eye, look, focal_mm, pts, owner, n_ent, grid, w, h, *, out_spatial=None):
            # Pose 0 sees only c_left; Pose 1 (last) sees only c_right.
            if look[0] < 0:
                res_arr = np.array([True, False], dtype=bool)
                if out_spatial is not None:
                    out_spatial[0] = {"ndc_x": 0.0, "ndc_y": 0.0, "dist_m": 2.8}
                return res_arr
            res_arr = np.array([False, True], dtype=bool)
            if out_spatial is not None:
                out_spatial[1] = {"ndc_x": 0.2, "ndc_y": 0.0, "dist_m": 2.8}
            return res_arr

        with patch.object(env, "_vis_frame_hits", side_effect=_fake_vis_frame_hits):
            vis = env._visible_names(
                [
                    (np.array([0.0, 0.0, 1.5]), np.array([-1.0, 1.0, 0.0])),
                    (np.array([0.0, 0.0, 1.5]), np.array([1.0, 1.0, 0.0])),
                ],
                ["c_left", "c_right"],
            )
        self.assertEqual(vis, ["c_left", "c_right"])
        self.assertIn("c_left", env._vis_spatial)
        self.assertIn("c_right", env._vis_spatial)
        self.assertLess(env._vis_spatial["c_left"]["ndc_x"], -1.0)
        res_mf = resolve_nl_target(
            "wooden counter on the left",
            {"_visible_object_keys_full": vis, "_visible_object_spatial": env._vis_spatial},
            desc_amb,
        )
        self.assertTrue(res_mf.ok, res_mf)
        self.assertEqual(res_mf.entity_key, "c_left")

        # 4. Fallback ndc_x/ndc_y match frustum units (no dead-center jump, no top/bottom radian inversion).
        env_ord = IsaacEnv.__new__(IsaacEnv)
        env_ord.ctx = {"W": 960, "Hh": 760}

        class _OrdScene:
            nav_grid = None
            wall_sdf_grid = None

            @staticmethod
            def entity_aabbs(names):
                aabbs = {
                    "clip_center": (np.array([-0.1, 2.0, 3.6]), np.array([0.0, 2.1, 3.7])),
                    "in_left": (np.array([-2.2, 2.0, 1.5]), np.array([-2.0, 2.1, 1.6])),
                    "above_top": (np.array([0.0, 2.0, 3.6]), np.array([0.1, 2.1, 3.7])),
                    "in_high": (np.array([0.0, 2.0, 3.1]), np.array([0.1, 2.1, 3.2])),
                }
                return {n: aabbs[n] for n in names if n in aabbs}

        env_ord.scene_obj = _OrdScene()

        def _ord_hits(eye, look, focal_mm, pts, owner, n_ent, grid, w, h, *, out_spatial=None):
            if out_spatial is not None:
                out_spatial[1] = {"ndc_x": -0.97, "ndc_y": 0.0, "dist_m": 2.9}
                out_spatial[3] = {"ndc_x": 0.0, "ndc_y": 0.90, "dist_m": 2.6}
                return np.array([False, True, False, True], dtype=bool)
            return np.array([True, False, True, False], dtype=bool)

        with patch.object(env_ord, "_vis_frame_hits", side_effect=_ord_hits):
            env_ord._visible_names(
                [
                    (np.array([0.0, 0.0, 1.5]), np.array([0.0, 1.0, 1.0])),
                    (np.array([0.0, 0.0, 1.5]), np.array([0.0, 1.0, 0.0])),
                ],
                ["clip_center", "in_left", "above_top", "in_high"],
            )
        # Near-center clipped object stays near x=0 (NOT jumped to <= -1.0 left of in_left)
        self.assertGreater(
            env_ord._vis_spatial["clip_center"]["ndc_x"],
            env_ord._vis_spatial["in_left"]["ndc_x"],
        )
        # Object above top edge stays above in-frustum high object (no radian vs tan_v inversion)
        self.assertGreater(
            env_ord._vis_spatial["above_top"]["ndc_y"],
            env_ord._vis_spatial["in_high"]["ndc_y"],
        )

        # Off-axis ndc_y continuity across half_vfov and no blowup near fwd=0 (incl. focal_mm=None).
        tan_v = (36.0 * (760.0 / 960.0) * 0.5) / 16.0
        half_vfov = float(np.arctan(tan_v))
        z_lo = 1.5 + float(np.tan(half_vfov - 1e-4))
        z_hi = 1.5 + float(np.tan(half_vfov + 1e-4))

        class _OffAxisScene:
            nav_grid = None
            wall_sdf_grid = None

            @staticmethod
            def entity_aabbs(names):
                aabbs = {
                    "lo": (np.array([0.95, 0.95, z_lo - 0.05]), np.array([1.05, 1.05, z_lo + 0.05])),
                    "hi": (np.array([0.95, 0.95, z_hi - 0.05]), np.array([1.05, 1.05, z_hi + 0.05])),
                    "near_plane": (np.array([0.95, 1e-5 - 0.05, 1.501 - 0.05]), np.array([1.05, 1e-5 + 0.05, 1.501 + 0.05])),
                }
                return {n: aabbs[n] for n in names if n in aabbs}

        env_ord.scene_obj = _OffAxisScene()
        with patch.object(
            env_ord,
            "_vis_frame_hits",
            side_effect=lambda *a, **kw: np.array([True, True, True], dtype=bool)
            if kw.get("out_spatial") is None
            else np.array([False, False, False], dtype=bool),
        ):
            env_ord._visible_names(
                [
                    (np.array([0.0, 0.0, 1.5]), np.array([1.0, 0.0, 0.0]), None),
                    (np.array([0.0, 0.0, 1.5]), np.array([0.0, 1.0, 0.0]), None),
                ],
                ["lo", "hi", "near_plane"],
            )
        self.assertLess(
            abs(env_ord._vis_spatial["hi"]["ndc_y"] - env_ord._vis_spatial["lo"]["ndc_y"]),
            0.05,
        )
        self.assertLess(abs(env_ord._vis_spatial["near_plane"]["ndc_y"]), 5.0)

    def test_gate_c_bc17299_preempted_action_verbs_and_memory_ambiguity(self) -> None:
        desc = {
            "glass_spiked": "water glass",
            "guest_table": "breakfast table",
            "fridge_1": "silver fridge",
            "item_1": "carton of milk",
            "door_1": "pantry door",
            "adult_counter": "countertop",
            "drink_counter": "countertop",
        }
        self.assertEqual(
            format_preempted_walk_nl("[Put] <glass_spiked> (1) <guest_table> (1)", desc),
            "placing water glass on breakfast table",
        )
        self.assertEqual(
            format_preempted_walk_nl("[PutInside] <item_1> (1) <fridge_1> (1)", desc),
            "placing carton of milk inside silver fridge",
        )
        self.assertEqual(
            format_preempted_walk_nl("[Grab] <item_1> (1)", desc),
            "picking up carton of milk",
        )
        self.assertEqual(
            format_preempted_walk_nl("[Open] <door_1> (1)", desc),
            "opening pantry door",
        )
        self.assertEqual(
            format_preempted_walk_nl("[Close] <door_1> (1)", desc),
            "closing pantry door",
        )
        self.assertEqual(
            format_preempted_walk_nl("[Walk] <guest_table> (1)", desc),
            "moving toward breakfast table",
        )
        self.assertEqual(format_preempted_walk_nl("[Forward] 3", desc), "moving forward")
        self.assertEqual(format_preempted_walk_nl("[TurnLeft] 90", desc), "turning")

        # nav_memory_keys ambiguity MUST NOT claim off-screen entities "are visible"
        res_mem = parse_and_resolve_nl_skills(
            'go_to("counter")',
            {"_visible_object_keys_full": ["guest_table"], "_visible_object_spatial": {}},
            desc,
            nav_memory_keys=("adult_counter", "drink_counter"),
        )
        self.assertEqual(res_mem.sim_commands, ())
        self.assertEqual(res_mem.grounding_results[0].error_kind, "ambiguous")
        self.assertNotIn("are visible", res_mem.error_message.lower())
        self.assertIn("memory", res_mem.error_message.lower())
        self.assertIn("look around", res_mem.error_message.lower())

    def test_sanitize_action_error_blocks_ego_guided_leak(self) -> None:
        raw = (
            "Your last command '[Walk] <adult_counter> (1)' did NOT fully succeed "
            "(ego-guided body may not be carried to <adult_counter> (1) (1.20,3.40): "
            "the guidance was to leave it at (0.00,0.00) and it is at (3.00,3.00), "
            "4.24 m short (budget 1.25 m))."
        )
        out = sanitize_action_error_nl(
            raw,
            nl_action='go_to("kitchen counter")',
            object_desc={"adult_counter": "countertop"},
        )
        self.assertEqual(out, "You are too far from that target; move closer first.")
        # Fallback filter catches broken internal fragments even without ego-guided wording
        raw2 = (
            "Your last command 'action countertop ' did NOT fully succeed "
            "(the guidance was to leave it at and it is at , 4.24 m short (budget 1.25 m))."
        )
        out2 = sanitize_action_error_nl(raw2, nl_action='go_to("kitchen counter")')
        self.assertEqual(out2, 'Could not complete go_to("kitchen counter").')
        self.assertNotIn("guidance was", out2.lower())
        self.assertNotIn("budget", out2.lower())
        self.assertNotIn("m short", out2.lower())

    def test_place_naming_held_item_returns_invalid_state_not_duplicate(self) -> None:
        desc = {
            "glass_spiked": "water glass",
            "glass_plain": "water glass",
            "table_lamp": "table lamp",
            "dining_table": "dining table",
            "box_small": "small box",
            "box_big": "large box",
            "kitchen_counter": "kitchen counter",
        }
        # Solo held item -> invalid_state (not not_visible)
        res_solo = parse_and_resolve_nl_skills(
            'place("water glass")',
            {"_visible_object_keys_full": ["kitchen_counter"], "held": ["glass_spiked"]},
            desc,
            surface_keys=["kitchen_counter"],
        )
        self.assertEqual(res_solo.sim_commands, ())
        self.assertEqual(res_solo.grounding_results[0].error_kind, "invalid_state")
        self.assertEqual(find_sim_id_leaks(res_solo.error_message), [])

        # Duplicate water glass visible (WATCH-14014 pattern) -> MUST NOT PutInside glass_plain!
        res_dup = parse_and_resolve_nl_skills(
            'place("water glass")',
            {"_visible_object_keys_full": ["glass_plain", "kitchen_counter"], "held": ["glass_spiked"]},
            desc,
            surface_keys=["kitchen_counter"],
        )
        self.assertEqual(res_dup.sim_commands, ())
        self.assertEqual(res_dup.grounding_results[0].error_kind, "invalid_state")
        self.assertNotIn("glass_plain", res_dup.error_message)

        # Held table_lamp + place("table") -> still grounds to dining_table surface!
        res_tbl = parse_and_resolve_nl_skills(
            'place("table")',
            {"_visible_object_keys_full": ["dining_table"], "held": ["table_lamp"]},
            desc,
            surface_keys=["dining_table"],
        )
        self.assertEqual(res_tbl.sim_commands, ("[Put] <table_lamp> (1) <dining_table> (1)",))

        # Held box_small + place("box") -> still grounds to box_big container!
        res_box = parse_and_resolve_nl_skills(
            'place("box")',
            {"_visible_object_keys_full": ["box_big"], "held": ["box_small"]},
            desc,
            container_keys=["box_big"],
        )
        self.assertEqual(res_box.sim_commands, ("[PutInside] <box_small> (1) <box_big> (1)",))

        # 2-arg place("water glass", "counter") -> clean single-arg hint
        res_2arg = parse_and_resolve_nl_skills(
            'place("water glass", "counter")',
            {"_visible_object_keys_full": ["kitchen_counter"], "held": ["glass_spiked"]},
            desc,
            surface_keys=["kitchen_counter"],
        )
        self.assertEqual(res_2arg.sim_commands, ())
        self.assertIn("single destination", res_2arg.error_message.lower())

    def test_spatial_cue_strips_trailing_side_on_disambiguated_query(self) -> None:
        obs = {
            "_visible_object_keys_full": ["left_counter", "right_counter"],
            "_visible_object_spatial": {
                "left_counter": {"ndc_x": -0.55, "ndc_y": 0.0, "dist_m": 2.0},
                "right_counter": {"ndc_x": 0.60, "ndc_y": 0.0, "dist_m": 2.0},
            },
        }
        desc = {"left_counter": "countertop", "right_counter": "countertop"}
        res = parse_and_resolve_nl_skills(
            'go_to("counter on the right side of the room, near the window with the outdoor view")',
            obs,
            desc,
        )
        self.assertEqual(res.sim_commands, ("[Walk] <right_counter> (1)",))
        self.assertEqual(res.grounding_results[0].spatial_tiebreak, "right")


if __name__ == "__main__":
    unittest.main()
