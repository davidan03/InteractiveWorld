# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Real-localhost HTTP & end-to-end tests for Cluster 4 InteractiveHumanGateway."""

from __future__ import annotations

import base64
import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from simulator.interaction.assistant_backend import open_url_bypassing_loopback_proxy
from simulator.interaction.audio import AudioUtterance
from simulator.interaction.episode_loop import eval_counters, probe_human, run_episode
from simulator.interaction.interactive_human import (
    InteractiveHumanGateway,
    extract_turn_view,
    format_human_xml,
    wav_bytes_from_utterance,
)
from simulator.tests.test_latency import (
    _DummyLogger,
    _MockBackend,
    _MockEnv,
    _MockProto,
    _make_args,
)


def _http_get(url: str) -> tuple[int, bytes, str]:
    req = urllib.request.Request(url, method="GET")
    with open_url_bypassing_loopback_proxy(req, 10.0) as resp:
        return resp.status, resp.read(), resp.headers.get("Content-Type", "")


def _http_post_json(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with open_url_bypassing_loopback_proxy(req, 10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


class InteractiveHumanGatewayTest(unittest.TestCase):
    def test_format_and_extract_turn_view(self) -> None:
        xml = format_human_xml(
            action="[Grab] <mug> (1)",
            speak="Got the mug!",
            reasoning="Seeing mug on counter.",
        )
        self.assertIn("<reasoning>Seeing mug on counter.</reasoning>", xml)
        self.assertIn("<action>[Grab] <mug> (1)</action>", xml)
        self.assertIn("<speak>Got the mug!</speak>", xml)

        req = {
            "system": "Task briefing: place the mug on the prep table.",
            "messages": [
                {
                    "role": "user",
                    "text": "Assistant: Put <mug> on <prep_table>.\nVisible: <mug>, <towel>, <prep_table>",
                    "images_b64": [base64.b64encode(b"\x89PNGfake").decode("ascii")],
                }
            ]
        }
        view = extract_turn_view(req)
        self.assertIn("place the mug", view["system"])
        self.assertEqual(len(view["images_b64"]), 1)
        self.assertIn("Put <mug> on <prep_table>", view["assistant_say"])
        self.assertEqual(view["visible_objects"], ["mug", "prep_table", "towel"])

        tp_req = {
            "system": "TaskPack human",
            "messages": [
                {
                    "role": "user",
                    "text": (
                        "TASK CONTEXT: Find oil.\n"
                        "NEW ASSISTANT SPEECH: (none)\n"
                        'ASSISTANT CURRENTLY SPEAKING (live streaming, heard so far): "Head to the..."\n'
                    ),
                }
            ],
        }
        tp_view = extract_turn_view(tp_req)
        self.assertNotIn("NEW ASSISTANT SPEECH: (none)", tp_view["assistant_say"])
        self.assertIn("ASSISTANT CURRENTLY SPEAKING", tp_view["assistant_say"])

        tp_req2 = {
            "system": "TaskPack human",
            "messages": [
                {
                    "role": "user",
                    "text": 'NEW ASSISTANT SPEECH: "Turn left toward the cabinet."\n',
                }
            ],
        }
        tp_view2 = extract_turn_view(tp_req2)
        self.assertIn("Turn left toward the cabinet.", tp_view2["assistant_say"])

    def test_localhost_http_web_ui_audio_probe_and_turn_submission(self) -> None:
        with InteractiveHumanGateway(host="127.0.0.1", port=0, mode="web", timeout_s=10.0) as gw:
            # 1. Probe answers immediately without blocking
            self.assertEqual(probe_human(gw.url, timeout_s=5.0), "OK")

            # 2. Web UI serves HTML5 page
            st, html_bytes, ctype = _http_get(gw.ui_url)
            self.assertEqual(st, 200)
            self.assertIn("text/html", ctype)
            self.assertIn(b"InteractiveWorld", html_bytes)

            # 3. Live audio clip served over /api/audio/<id>.wav
            utt = AudioUtterance(
                speaker="assistant",
                text="Pick up the red mug.",
                sample_rate=24000,
                duration_s=0.25,
                pcm_bytes=b"\x00\x00" * 6000,
            )
            wav_bytes = wav_bytes_from_utterance(utt)
            self.assertIsNotNone(wav_bytes)
            gw.update_live_context(
                sim_time_s=4.5,
                task_id="WATCH-103004",
                assistant_wav_bytes=wav_bytes,
                assistant_text="Pick up the red mug.",
            )
            st_a, raw_wav, ct_a = _http_get(f"{gw.ui_url}api/audio/1.wav")
            self.assertEqual(st_a, 200)
            self.assertEqual(ct_a, "audio/wav")
            self.assertTrue(raw_wav.startswith(b"RIFF"))

            # 4. Concurrent /generate + browser /api/state + /api/submit roundtrip
            sim_result: dict = {}

            def _sim_call() -> None:
                code, out = _http_post_json(
                    gw.url,
                    {
                        "messages": [
                            {
                                "role": "user",
                                "text": "Assistant: Grab <mug> (1) now.",
                                "images_b64": [base64.b64encode(b"PNGDATA").decode("ascii")],
                            }
                        ]
                    },
                )
                sim_result["code"] = code
                sim_result["out"] = out

            t = threading.Thread(target=_sim_call, daemon=True)
            t.start()

            # Poll /api/state until pending_turn appears
            pending = None
            for _ in range(50):
                _, state_raw, _ = _http_get(f"{gw.ui_url}api/state")
                state = json.loads(state_raw.decode("utf-8"))
                if state.get("pending_turn"):
                    pending = state["pending_turn"]
                    self.assertEqual(state["task_id"], "WATCH-103004")
                    self.assertAlmostEqual(state["sim_time_s"], 4.5, places=2)
                    self.assertEqual(state["audio_id"], 1)
                    break
                time.sleep(0.02)
            self.assertIsNotNone(pending)
            self.assertEqual(pending["visible_objects"], ["mug"])

            # Wrong turn_id rejected with 409
            bad_code, bad_out = _http_post_json(
                f"{gw.ui_url}api/submit",
                {"turn_id": 999, "action": "[Wait]", "speak": ""},
            )
            self.assertEqual(bad_code, 409)
            self.assertFalse(bad_out["ok"])

            # Wait briefly so measured reaction_s > 0
            time.sleep(0.05)
            ok_code, ok_out = _http_post_json(
                f"{gw.ui_url}api/submit",
                {
                    "turn_id": pending["turn_id"],
                    "action": "[Grab] <mug> (1)",
                    "speak": "On it!",
                },
            )
            self.assertEqual(ok_code, 200)
            self.assertTrue(ok_out["ok"])
            self.assertGreaterEqual(ok_out["reaction_s"], 0.04)

            t.join(timeout=5.0)
            self.assertEqual(sim_result["code"], 200)
            self.assertTrue(sim_result["out"]["ok"])
            self.assertIn("<action>[Grab] <mug> (1)</action>", sim_result["out"]["text"])
            self.assertIn("<speak>On it!</speak>", sim_result["out"]["text"])
            summary = gw.summary()
            self.assertEqual(summary["turns"], 1)
            self.assertGreaterEqual(summary["mean_reaction_s"], 0.04)

    def test_cli_mode_and_episode_loop_measured_reaction_integration(self) -> None:
        answers = iter(["[Walk] <desk> (1)", "Walking over now.", "[Wait]", ""])
        with InteractiveHumanGateway(
            host="127.0.0.1",
            port=0,
            mode="cli",
            timeout_s=10.0,
            input_fn=lambda _prompt: next(answers, ""),
        ) as gw:
            class _GatewayCallingProto(_MockProto):
                def __init__(self, url: str) -> None:
                    super().__init__(max_ticks=2)
                    self._url = url

                def _human_command(self, obs, say, frames):
                    del obs, frames
                    _, resp = _http_post_json(
                        self._url,
                        {"messages": [{"role": "user", "text": f"Assistant: {say}"}]},
                    )
                    import re

                    txt = str(resp.get("text") or "")
                    am = re.search(r"<action>(.*?)</action>", txt, re.S)
                    sm = re.search(r"<speak>(.*?)</speak>", txt, re.S)
                    self._last_human_say = sm.group(1).strip() if sm else ""
                    return am.group(1).strip() if am else ""

            env = _MockEnv(frames_per_step=12)
            proto = _GatewayCallingProto(gw.url)
            proto._interactive_human_gateway = gw
            backend = _MockBackend(["$interrupt$Please walk to the desk.", "$done$"])
            args = _make_args(
                latency_mode="fixed",
                fixed_latency_s=0.5,
                human_reaction_mode="measured",
                human_reaction_min_s=0.1,
                tts_mode="estimated",
            )
            run_episode(
                env,
                proto,
                backend,
                _DummyLogger(),
                args,
                {"frames": ["init_0"], "held": [], "score": {"success": False}},
            )
            counters = eval_counters(proto, backend)
            self.assertIn("interactive_human", counters)
            self.assertEqual(counters["interactive_human"]["mode"], "cli")
            self.assertGreaterEqual(counters["interactive_human"]["turns"], 1)
            self.assertGreater(
                counters["latency"].get("total_human_reaction_time_s", 0.0), 0.0
            )

    def test_run_taskpack_cli_accepts_interactive_human_flags(self) -> None:
        from benchmark.evaluation.run_taskpack import _parse_args

        args = _parse_args(
            [
                "--task-id",
                "WATCH-103004",
                "--assistant",
                "oracle-verbal",
                "--interactive-human",
                "--interactive-human-port",
                "8899",
                "--interactive-human-mode",
                "web",
                "--human-reaction-mode",
                "measured",
                "--output-dir",
                "/tmp/iw_ih_cli_test",
            ]
        )
        self.assertEqual(args.human_provider, "interactive")
        self.assertEqual(args.human_model, "real-human/interactive")
        self.assertEqual(args.human_policy_mode, "natural")
        self.assertEqual(args.interactive_human_port, 8899)

    def test_gateway_mode2_supervisor_http_roundtrip_and_directive_parse(self) -> None:
        from simulator.interaction.agent_protocol import IsaacAgentLoop
        from simulator.interaction.interactive_human import format_supervisor_directive

        self.assertEqual(format_supervisor_directive(supervisor_mode="silent"), "$silent$")
        self.assertEqual(format_supervisor_directive(supervisor_mode="done"), "$done$")
        self.assertEqual(
            format_supervisor_directive(supervisor_mode="interrupt", speak="Check the counter."),
            "$interrupt$ Check the counter.",
        )
        self.assertEqual(
            format_supervisor_directive(supervisor_mode="error", speak="Stop right now!"),
            "$error$ Stop right now!",
        )
        self.assertEqual(
            format_supervisor_directive(supervisor_mode="error", speak=""),
            "$silent$",
        )

        proto = object.__new__(IsaacAgentLoop)
        proto._n = {}
        proto._supervisor_history = []
        proto.frame_max_side = 0
        proto.human_timeout_s = 10.0
        proto._human_persona = None
        cases = [
            ("silent", "", "silence"),
            ("interrupt", "Turn left.", "interrupt"),
            ("error", "Stop immediately!", "error"),
            ("done", "", "done"),
        ]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with InteractiveHumanGateway(host="127.0.0.1", port=0, mode="web", timeout_s=10.0) as gw:
            proto.human_server = gw.url
            for sup_mode, speak, expected_parsed_mode in cases:
                out_holder: list[dict] = []

                def _call_sim() -> None:
                    out_holder.append(
                        proto._supervisor_turn(
                            {"frames": []},
                            "",
                            [],
                            supervisor_view="tpv",
                            goal_text="Put the water glass on the table.",
                        )
                    )

                th = threading.Thread(target=_call_sim, daemon=True)
                th.start()
                pending = None
                for _ in range(50):
                    with opener.open(f"{gw.ui_url}api/state", timeout=5.0) as sr:
                        st = json.loads(sr.read().decode("utf-8"))
                    if st.get("pending_turn"):
                        pending = st["pending_turn"]
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(pending)
                assert pending is not None
                self.assertEqual(pending["role_mode"], "embodied_assistant")
                self.assertEqual(pending["view_label"], "TPV Supervisor")
                sub_req = urllib.request.Request(
                    f"{gw.ui_url}api/submit",
                    data=json.dumps(
                        {
                            "turn_id": pending["turn_id"],
                            "supervisor_mode": sup_mode,
                            "speak": speak,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(sub_req, timeout=5.0) as sr2:
                    self.assertTrue(json.loads(sr2.read().decode("utf-8"))["ok"])
                th.join(timeout=5.0)
                self.assertEqual(len(out_holder), 1)
                self.assertEqual(out_holder[0]["mode"], expected_parsed_mode)
                self.assertEqual(out_holder[0]["done"], sup_mode == "done")

    def test_reset_episode_and_mode2_ui_controls(self) -> None:
        from simulator.interaction.interactive_human import InteractiveHumanGateway, _UI_HTML

        gw = InteractiveHumanGateway(mode="web", port=0)
        gw.turns.append({"turn_id": 1, "supervisor_mode": "silent"})
        gw.update_live_context(
            sim_time_s=4.5,
            task_id="NARRATE-12801",
            assistant_text="Hello",
            assistant_wav_bytes=b"RIFFfake",
        )
        gw.reset_episode()
        self.assertEqual(gw.turns, [])
        self.assertEqual(gw._task_id, "")
        self.assertEqual(gw._sim_time_s, 0.0)
        self.assertEqual(gw._live_assistant_text, "")
        self.assertEqual(gw._audio_clips, {})
        self.assertIn('id="taskDetails"', _UI_HTML)
        self.assertIn('taskDetails").open = isMode2', _UI_HTML)
        self.assertIn("supSubmitting", _UI_HTML)
        self.assertIn("rec.onerror", _UI_HTML)
        self.assertIn('submitSupervisor("error")', _UI_HTML)


if __name__ == "__main__":
    unittest.main()
