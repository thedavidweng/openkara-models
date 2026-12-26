import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))


class RuntimeContractTests(unittest.TestCase):
    def test_forbidden_domains_gate_catches_nchwc(self):
        from onnx_runtime_contract import forbidden_domain_violations
        from onnx import helper, TensorProto

        inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
        out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
        bad_node = helper.make_node("Identity", ["x"], ["y"], domain="com.microsoft.nchwc")
        graph = helper.make_graph([bad_node], "g", [inp], [out])
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid("com.microsoft.nchwc", 1),
            ],
        )
        violations = forbidden_domain_violations(model)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0][0], "com.microsoft.nchwc")

    def test_forbidden_domains_gate_passes_clean_model(self):
        from onnx_runtime_contract import forbidden_domain_violations
        from onnx import helper, TensorProto

        inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
        out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
        node = helper.make_node("Identity", ["x"], ["y"])
        graph = helper.make_graph([node], "g", [inp], [out])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        self.assertEqual(forbidden_domain_violations(model), [])

    def test_forbidden_ops_gate_catches_fused_matmul(self):
        from onnx_runtime_contract import forbidden_domain_violations
        from onnx import helper, TensorProto

        a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 2])
        b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [2, 2])
        c = helper.make_tensor_value_info("c", TensorProto.FLOAT, [2, 2])
        node = helper.make_node("FusedMatMul", ["a", "b"], ["c"], domain="com.microsoft")
        graph = helper.make_graph([node], "g", [a, b], [c])
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid("com.microsoft", 1),
            ],
        )
        self.assertEqual(
            forbidden_domain_violations(model), [("com.microsoft", {"FusedMatMul"})]
        )

    def test_forbidden_ops_gate_allows_other_contrib_ops(self):
        from onnx_runtime_contract import forbidden_domain_violations
        from onnx import helper, TensorProto

        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])
        node = helper.make_node("Gelu", ["x"], ["y"], domain="com.microsoft")
        graph = helper.make_graph([node], "g", [x], [y])
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid("com.microsoft", 1),
            ],
        )
        self.assertEqual(forbidden_domain_violations(model), [])

    def test_offline_optimization_does_not_emit_fused_matmul(self):
        """Attention-style Transpose -> MatMul -> Mul(scale) must stay unfused.

        Without DISABLED_OFFLINE_OPTIMIZERS, ORT_ENABLE_EXTENDED on the CPU EP
        rewrites this into com.microsoft:FusedMatMul, which WebGPU cannot run.
        """
        import tempfile

        import numpy as np
        import onnx
        try:
            import onnxruntime  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("onnxruntime not installed")
        from onnx import TensorProto, helper, numpy_helper
        from onnx_runtime_contract import (
            forbidden_domain_violations,
            make_contract_compliant_session,
        )

        q = helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, 4, 8, 16])
        k = helper.make_tensor_value_info("k", TensorProto.FLOAT, [1, 4, 8, 16])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
        nodes = [
            helper.make_node("Transpose", ["k"], ["kt"], perm=[0, 1, 3, 2]),
            helper.make_node("MatMul", ["q", "kt"], ["s"]),
            helper.make_node("Mul", ["s", "scale"], ["y"]),
        ]
        scale = numpy_helper.from_array(np.array(0.25, np.float32), "scale")
        graph = helper.make_graph(nodes, "attention", [q, k], [y], initializer=[scale])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.onnx"
            optimized = Path(tmp) / "optimized.onnx"
            onnx.save(model, str(raw))
            make_contract_compliant_session(raw, optimized_model_filepath=optimized)
            result = onnx.load(str(optimized))

        self.assertEqual(forbidden_domain_violations(result), [])
        self.assertIn("MatMul", {n.op_type for n in result.graph.node})

    def test_assert_model_compatible_reports_source(self):
        from onnx_runtime_contract import assert_model_compatible_with_official_ort
        from onnx import helper, TensorProto

        inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
        out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
        node = helper.make_node("Identity", ["x"], ["y"], domain="com.microsoft.nchwc")
        graph = helper.make_graph([node], "g", [inp], [out])
        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid("com.microsoft.nchwc", 1),
            ],
        )
        with self.assertRaisesRegex(RuntimeError, "fixture.onnx"):
            assert_model_compatible_with_official_ort(model, source="fixture.onnx")

    def test_finalize_optimized_model_reuses_preloaded_model_and_saves_once(self):
        import hashlib
        import tempfile
        from unittest import mock

        import onnx
        from onnx import TensorProto, helper
        import onnx_runtime_contract as orc

        inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
        out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
        node = helper.make_node("Identity", ["x"], ["y"])
        graph = helper.make_graph([node], "g", [inp], [out])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.onnx"
            onnx.save(model, str(path))
            expected_key = hashlib.sha256(path.read_bytes()).hexdigest()
            preloaded = onnx.load(str(path))

            no_read_bytes = mock.patch.object(
                Path, "read_bytes", side_effect=AssertionError("read_bytes called")
            )
            with no_read_bytes:
                with mock.patch.object(orc.onnx, "load", wraps=orc.onnx.load) as load_mock, \
                     mock.patch.object(orc.onnx, "save", wraps=orc.onnx.save) as save_mock:
                    cache_key, returned = orc.finalize_optimized_model(
                        path,
                        model=preloaded,
                        extra_metadata={"test.extra": "yes"},
                    )

            self.assertEqual(cache_key, expected_key)
            self.assertIs(returned, preloaded)
            self.assertEqual(load_mock.call_count, 0)
            self.assertEqual(save_mock.call_count, 1)

            annotated = onnx.load(str(path))
            metadata = {p.key: p.value for p in annotated.metadata_props}
            self.assertEqual(metadata[orc.MODEL_CACHE_KEY_METADATA], expected_key)
            self.assertEqual(metadata[orc.MODEL_OPTIMIZED_BY_METADATA], "onnxruntime")
            self.assertEqual(metadata["test.extra"], "yes")

    def test_optimize_and_annotate_loads_and_saves_once_with_all_metadata(self):
        import contextlib
        import hashlib
        import io
        import sys
        import tempfile
        import types
        from unittest import mock

        import onnx
        from onnx import TensorProto, helper
        from spectral_core_graph import CONTRACT_INPUTS, CONTRACT_OUTPUTS

        torch = types.ModuleType("torch")
        torch_nn = types.ModuleType("torch.nn")

        class Module:
            pass

        torch_nn.Module = Module
        torch.nn = torch_nn
        torch.jit = types.SimpleNamespace(TracerWarning=Warning)

        module_names = ("export_spectral_core", "spectral_core_patch", "demucs_loader")
        previous = {name: sys.modules.get(name) for name in module_names}
        try:
            with mock.patch.dict(sys.modules, {"torch": torch, "torch.nn": torch_nn}):
                for name in module_names:
                    sys.modules.pop(name, None)
                import export_spectral_core as esc

            inputs = [
                helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))
                for name, shape in CONTRACT_INPUTS
            ]
            outputs = [
                helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))
                for name, shape in CONTRACT_OUTPUTS
            ]
            nodes = [
                helper.make_node("Identity", ["spectral"], ["spectral_out"]),
                helper.make_node("Identity", ["mix"], ["time_out"]),
            ]
            graph = helper.make_graph(nodes, "contract", inputs, outputs)
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
            model.ir_version = 8

            with tempfile.TemporaryDirectory() as tmp:
                raw = Path(tmp) / "raw.onnx"
                output = Path(tmp) / "optimized.onnx"
                onnx.save(model, str(raw))
                onnx.save(model, str(output))
                expected_key = hashlib.sha256(output.read_bytes()).hexdigest()

                no_read_bytes = mock.patch.object(
                    Path, "read_bytes", side_effect=AssertionError("read_bytes called")
                )
                with no_read_bytes:
                    with mock.patch.object(onnx, "load", wraps=onnx.load) as load_mock, \
                         mock.patch.object(onnx, "save", wraps=onnx.save) as save_mock, \
                         mock.patch.object(esc, "make_contract_compliant_session", return_value=None):
                        with contextlib.redirect_stdout(io.StringIO()):
                            cache_key = esc.optimize_and_annotate(raw, output)

                self.assertEqual(cache_key, expected_key)
                self.assertEqual(load_mock.call_count, 1)
                self.assertEqual(save_mock.call_count, 1)

                annotated = onnx.load(str(output))
                metadata = {p.key: p.value for p in annotated.metadata_props}
                self.assertEqual(
                    set(metadata),
                    {
                        "openkara.model_cache_key",
                        "openkara.optimized_by",
                        "openkara.spectral_contract",
                        "openkara.tensor_interface",
                        "openkara.stem_profile",
                        "openkara.input_semantics",
                        "openkara.output_semantics",
                    },
                )
                self.assertEqual(metadata["openkara.model_cache_key"], expected_key)
        finally:
            for name, previous_module in previous.items():
                if previous_module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous_module

    def test_validate_structure_loads_protobuf_once(self):
        import contextlib
        import io
        import tempfile
        from unittest import mock

        import numpy as np
        import onnx
        from onnx import TensorProto, helper
        import validate_spectral_contract as vsc
        from spectral_core_graph import CONTRACT_INPUTS, CONTRACT_OUTPUTS

        inputs = [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))
            for name, shape in CONTRACT_INPUTS
        ]
        outputs = [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))
            for name, shape in CONTRACT_OUTPUTS
        ]
        nodes = [
            helper.make_node("Identity", ["spectral"], ["spectral_out"]),
            helper.make_node("Identity", ["mix"], ["time_out"]),
        ]
        graph = helper.make_graph(nodes, "contract", inputs, outputs)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        for key, value in {
            "openkara.model_cache_key": "0" * 64,
            "openkara.optimized_by": "onnxruntime",
            "openkara.spectral_contract": "openkara.spectral-contract/v1",
        }.items():
            prop = model.metadata_props.add()
            prop.key = key
            prop.value = value

        class FakeSession:
            def run(self, outputs, inputs):
                return (
                    np.zeros((1, 4, 2, 2, 2048, 336), dtype=np.float32),
                    np.zeros((1, 4, 2, 343980), dtype=np.float32),
                )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "artifact.onnx"
            onnx.save(model, str(path))
            with mock.patch.object(vsc.onnx, "load", wraps=vsc.onnx.load) as load_mock, \
                 mock.patch.object(vsc, "make_contract_compliant_session", return_value=FakeSession()):
                with contextlib.redirect_stdout(io.StringIO()):
                    session, fixture = vsc.validate_structure(path)

        self.assertEqual(load_mock.call_count, 1)
        self.assertIsInstance(session, FakeSession)
        self.assertEqual(len(fixture), 4)

    def test_self_test_passes(self):
        from onnx_runtime_contract import run_self_test
        run_self_test()


class DemucsLoaderConstantsTests(unittest.TestCase):
    def test_supported_models_match_pipeline(self):
        from demucs_loader import SUPPORTED_MODELS
        self.assertEqual(SUPPORTED_MODELS, ("htdemucs", "htdemucs_ft"))


class MetadataConstantsTests(unittest.TestCase):
    def test_metadata_keys_are_stable(self):
        from onnx_runtime_contract import (
            MODEL_CACHE_KEY_METADATA,
            MODEL_OPTIMIZED_BY_METADATA,
        )
        self.assertEqual(MODEL_CACHE_KEY_METADATA, "openkara.model_cache_key")
        self.assertEqual(MODEL_OPTIMIZED_BY_METADATA, "openkara.optimized_by")


if __name__ == "__main__":
    unittest.main()
