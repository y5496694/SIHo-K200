"""No card access. Run python3 -B -m unittest llm.test_qwen from the workspace."""
import io
import os
import re
import socket
import unittest
from unittest.mock import Mock, patch

from llm import qwen


def parse(*args):
    return qwen.parser().parse_args(list(args))


SDNN_READY = (qwen.MODEL.is_file() and qwen.PLUGIN.is_file()
              and (qwen.PREVIOUS / "k200-deploy/k200.py").is_file()
              and (qwen.CPU_BIN / "llama-server").is_file())


class TestLauncher(unittest.TestCase):
    def test_unguarded_launch_is_rejected(self):
        with patch.dict(os.environ, {"K200_GUARDED": ""}), patch.object(qwen, "probe") as probe:
            with self.assertRaisesRegex(RuntimeError, "./run"):
                qwen.build(parse("serve"))
        probe.assert_not_called()

    def test_cpu_environment_is_isolated(self):
        with patch.dict(os.environ, {"LD_PRELOAD": "old.so", "LLAMA_ARG_MODEL": "old.gguf",
                                    "GGML_BACKEND_PATH": "old", "KUNLUN_MOE_PANEL": "1"}):
            env = qwen.environment(True, 4)
        self.assertFalse(set(env) & {"LD_PRELOAD", "GGML_BACKEND_PATH", "LLAMA_ARG_MODEL", "KUNLUN_MOE_PANEL"})
        self.assertEqual(env["OMP_NUM_THREADS"], "4")
        self.assertEqual(env["LD_LIBRARY_PATH"], str(qwen.CPU_BIN))

    def test_computation_is_distinct_from_discovery_or_upload(self):
        lines = "KUNLUN Q6 SDNN upload PD0: K=2048\nKUNLUN1: Kunlun\nKUNLUN common totals PD1: gemv=0"
        self.assertEqual(qwen.dispatch(lines), [])
        lines += "\nKUNLUN affine Q4_K PD1: K=2048\nKUNLUN common dispatch PD0: ABI=1\n" * 2
        self.assertEqual(qwen.dispatch(lines), ["0", "1"])

    def test_ask_uses_model_id_and_greedy_chat(self):
        replies = [{"data": [{"id": "test"}]},
                   {"choices": [{"message": {"content": "서울"}}], "usage": {"completion_tokens": 2}}]
        with patch.object(qwen, "api", side_effect=replies) as api:
            result = qwen.ask(18462, "어디?", 12, "test")
        self.assertEqual(result["answer"], "서울")
        self.assertEqual(api.call_args.args[1], "/v1/chat/completions")
        self.assertEqual(api.call_args.args[2]["temperature"], 0)
        self.assertEqual(api.call_args.args[2]["model"], "test")

    def test_server_mismatch_is_rejected(self):
        with patch.object(qwen, "api", return_value={"data": [{"id": "wrong"}]}) as api:
            with self.assertRaises(RuntimeError):
                qwen.ask(18462, "어디?", 12, "test")
            self.assertEqual(api.call_count, 1)

    def test_chat_sends_one_question_and_stops_child_on_success_or_error(self):
        args = parse("chat", "한국어로 인사를 해줘.", "--tokens", "64", "--cpu")
        summary = {"argv": ["llama-server"], "backend": "cpu", "alias": "test-cpu"}
        for failure in (False, True):
            child = Mock(returncode=0)
            child.poll.return_value = None
            reply = {"answer": "안녕하세요!"}
            with self.subTest(failure=failure), \
                 patch.object(qwen, "check_port"), \
                 patch.object(qwen.subprocess, "Popen", return_value=child), \
                 patch.object(qwen, "api", return_value={"status": "ok"}), \
                 patch.object(qwen, "ask", return_value=reply) as ask:
                if failure:
                    ask.side_effect = RuntimeError("failed request")
                    with self.assertRaisesRegex(RuntimeError, "failed request"):
                        qwen.one_shot(summary, {}, args)
                else:
                    result = qwen.one_shot(summary, {}, args)
                    self.assertEqual(result["answer"], "안녕하세요!")
                ask.assert_called_once_with(args.port, args.prompt, 64, summary["alias"])
                child.terminate.assert_called_once()
                child.wait.assert_called_once()

    def test_chat_prints_only_the_answer(self):
        argv = ["qwen.py", "chat", "안녕"]
        with patch.object(qwen.sys, "argv", argv), \
             patch.object(qwen.sys, "stdout", new_callable=io.StringIO) as out, \
             patch.object(qwen, "build", return_value=({"cpus": [0]}, {})), \
             patch.object(qwen.os, "sched_setaffinity"), patch.object(qwen.signal, "signal"), \
             patch.object(qwen, "one_shot", return_value={"answer": "안녕하세요!"}):
            qwen.main()
            self.assertEqual(out.getvalue(), "안녕하세요!\n")

    def test_sdnn_rejects_unrelated_model_or_topology(self):
        for incompatible in (["--cards", "2"], ["--panel"], ["--model", "other.gguf"]):
            with self.subTest(incompatible=incompatible), self.assertRaises(ValueError):
                qwen.build(parse("serve", "--sdnn", "--dry-run", *incompatible))

    @unittest.skipUnless(SDNN_READY, "requires the external SDNN stack and model")
    def test_startup_profiles(self):
        for mode, extra, skip in [("chat", ["hi"], True), ("serve", [], False),
                                  ("chat", ["hi", "--repack"], False),
                                  ("serve", ["--no-repack"], True)]:
            with self.subTest(mode=mode, extra=extra):
                config, _ = qwen.build(parse(mode, *extra, "--dry-run"))
                self.assertEqual("--no-repack" in config["argv"], skip)

    def test_9_core_station_mask(self):
        deploy = Mock()
        deploy.cpu_list.side_effect = lambda spec: {int(spec)}
        with patch.object(qwen.os, "sched_getaffinity", return_value=set(range(12))), \
             patch.object(qwen.Path, "read_text", side_effect=map(str, range(12))):
            cpus = qwen.spread_cores(deploy, 9)
        self.assertEqual(sum(1 << cpu for cpu in cpus), 0x777)

    def test_port_probe_allows_quick_restart_but_not_existing_listener(self):
        with socket.socket() as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((qwen.HOST, 0))
            server.listen(1)
            port = server.getsockname()[1]
            with self.assertRaises(OSError):
                qwen.check_port(port)
            with socket.create_connection((qwen.HOST, port)) as client:
                conn, _ = server.accept()
                conn.close()
                self.assertEqual(client.recv(1), b"")
        qwen.check_port(port)
        qwen.check_port(port)

    @unittest.skipUnless(SDNN_READY, "requires the external SDNN stack and model")
    def test_sdnn_full_vocabulary_placement(self):
        with patch.object(qwen.subprocess, "Popen") as popen:
            plan, env = qwen.build(parse("smoke", "--dry-run", "--mtp", "--cores", "1"))
        popen.assert_not_called()
        self.assertEqual(plan["backend"], "kunlun-sdnn")
        self.assertFalse(plan["hardware_probed"])
        self.assertEqual(plan["pd"], ["KUNLUN0", "KUNLUN1"])
        self.assertEqual(sum(plan["planned_weight_mib"].values()) * qwen.MIB,
                         248320 * (2048 + 128 * 4))
        self.assertEqual(env["K200_SDNN_MODEL"], str(qwen.MODEL))
        self.assertEqual(env["LD_PRELOAD"], str(qwen.PLUGIN))
        self.assertNotIn("GGML_BACKEND_PATH", env)
        self.assertIn("draft-mtp", plan["argv"])
        self.assertEqual(plan["argv"][plan["argv"].index("--spec-draft-n-max") + 1], "1")
        self.assertEqual(plan["argv"][plan["argv"].index("--cors-origins") + 1], "localhost")

    @unittest.skipUnless(SDNN_READY, "requires the external SDNN stack and model")
    def test_default_and_no_pin(self):
        with patch.object(qwen, "spread_cores", return_value=[0,1,2,4,5,6,8,9,10]) as spread, \
             patch.object(qwen.planner(), "physical_cores", return_value=list(range(9))):
            default, _ = qwen.build(parse("chat", "안녕", "--dry-run"))
            unpinned, _ = qwen.build(parse("serve", "--dry-run", "--no-pin"))
            spread.assert_called_once_with(qwen.planner(), 9)
        self.assertEqual(default["backend"], "kunlun-sdnn")
        self.assertIn("0x777", default["argv"])
        self.assertNotIn("--spec-type", default["argv"])
        self.assertNotIn("--cpu-strict", unpinned["argv"])

    @unittest.skipUnless(qwen.MODEL.exists() and (qwen.GPU_BIN / "universal.json").exists(),
                         "requires the local Heretic GGUF and previous build")
    def test_one_card_offline_placement(self):
        with patch.object(qwen, "probe") as probe, patch.object(qwen.subprocess, "Popen") as popen:
            plan, env = qwen.build(parse("serve", "--ggml", "--dry-run", "--cores", "1"))
        probe.assert_not_called()
        popen.assert_not_called()
        self.assertFalse(plan["hardware_probed"])
        self.assertEqual(plan["pd"], ["KUNLUN0", "KUNLUN1"])
        self.assertEqual(plan["matrices"], 207)
        self.assertEqual(plan["host_expert_layers"], 41)
        self.assertEqual(env["KUNLUN_MOE_PANEL"], "0")
        self.assertEqual(env["KUNLUN_QSA_SHORT"], "1")
        self.assertEqual(plan["argv"][plan["argv"].index("--host")+1], "127.0.0.1")
        for pd, limit in zip(plan["pd"], plan["budget_mib"]):
            self.assertGreater(plan["planned_weight_mib"][pd], 0)
            self.assertLessEqual(plan["planned_weight_mib"][pd], limit)
        overrides = plan["argv"][plan["argv"].index("--override-tensor")+1]
        rules = [re.compile(rule.split("=")[0]) for rule in overrides.split(",")]
        for layer in range(41):
            for op in ("ffn_gate_shexp", "ffn_up_shexp"):
                self.assertEqual(sum(bool(r.match(f"blk.{layer}.{op}.weight")) for r in rules), 1)
            self.assertFalse(any(r.match(f"blk.{layer}.ffn_gate_exps.weight") for r in rules))


if __name__ == "__main__":
    unittest.main()
