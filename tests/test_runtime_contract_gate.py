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
