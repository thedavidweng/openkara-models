"""Multi-input/multi-output spectral-core ensemble merge (issue #23).

Extracted from scripts/spectral_core_graph.py: ISTFT is linear, so
averaging the pre-ISTFT and time-branch outputs is exactly equivalent to
averaging the sub-models' waveforms.
"""

from __future__ import annotations

import hashlib
from collections import Counter, deque

import numpy as np
from onnx import TensorProto, helper, numpy_helper, shape_inference


def _tensor_content_hash(init: TensorProto) -> str:
    """Stable hash of tensor data + shape + dtype, excluding the name field.

    Fast path: tensors carrying ``raw_data`` are hashed directly from the
    proto fields, skipping the numpy materialization. Both paths hash the
    same canonical triple (data_type, dims, contiguous bytes) so a tensor
    hashes identically whether stored raw or in typed fields.
    """
    h = hashlib.sha256()
    h.update(str(init.data_type).encode())
    h.update(np.array(tuple(init.dims), dtype=np.int64).tobytes())
    if init.HasField("raw_data") and init.raw_data:
        h.update(init.raw_data)
    else:
        arr = numpy_helper.to_array(init)
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _deduplicate_initializers(nodes, initializers):
    """Collapse identical initializers to a single shared copy.

    Returns (nodes_with_renamed_inputs, deduped_initializers).
    """
    canonical: dict[str, str] = {}   # content_hash -> canonical name
    rename: dict[str, str] = {}      # old name -> canonical name

    for init in initializers:
        ch = _tensor_content_hash(init)
        if ch in canonical:
            rename[init.name] = canonical[ch]
        else:
            canonical[ch] = init.name

    for node in nodes:
        for i, inp in enumerate(node.input):
            if inp in rename:
                node.input[i] = rename[inp]

    deduped = [init for init in initializers if init.name not in rename]
    return nodes, deduped


def build_spectral_core_ensemble(sub_models, n_models,
                                 graph_name="htdemucs_ft_spectral_core_ensemble"):
    """Merge spectral-core sub-models into one averaging ensemble graph.

    The contract inputs are fed to every sub-model unchanged, each contract
    output is averaged across sub-models via Sum + Mul (no stacked
    intermediate), all other tensors are namespaced per sub-model, and
    identical initializers are deduplicated before copying. Averaging the
    pre-ISTFT and time-branch tensors is exactly the waveform average by
    linearity of the ISTFT and the final crop.
    """
    # Imported here rather than at module top so the dependency direction
    # stays one-way: spectral_core_graph never depends on this module's
    # internals, it only re-exports the public entry points.
    from spectral_core_graph import (
        CONTRACT_INPUTS,
        CONTRACT_OUTPUTS,
        SpectralCoreContractError,
    )

    if len(sub_models) != n_models:
        raise ValueError(f"expected {n_models} sub-models, got {len(sub_models)}")

    input_names = {name for name, _ in CONTRACT_INPUTS}
    output_names = [name for name, _ in CONTRACT_OUTPUTS]

    ref = sub_models[0]
    for i, m in enumerate(sub_models):
        actual_in = [vi.name for vi in m.graph.input]
        actual_out = [vi.name for vi in m.graph.output]
        if actual_in != [n for n, _ in CONTRACT_INPUTS] or \
                actual_out != output_names:
            raise SpectralCoreContractError(
                f"sub-model {i} interface ({actual_in} -> {actual_out}) does "
                "not match the spectral-core contract"
            )

    all_initializers = []
    all_nodes = []
    # output name -> list of per-sub prefixed tensor names
    sub_outputs = {name: [] for name in output_names}
    # content hash -> canonical (already-prefixed) initializer name, so
    # identical tensors are deduplicated BEFORE TensorProto.CopyFrom.
    canonical: dict[str, str] = {}

    for i, m in enumerate(sub_models):
        prefix = f"sub{i}_"

        def rename(name):
            if not name:
                return ""
            if name in input_names:
                return name
            return prefix + name

        init_rename: dict[str, str] = {}
        for init in m.graph.initializer:
            ch = _tensor_content_hash(init)
            if ch in canonical:
                init_rename[init.name] = canonical[ch]
                continue
            new_init = TensorProto()
            new_init.CopyFrom(init)
            new_init.name = rename(init.name)
            canonical[ch] = new_init.name
            all_initializers.append(new_init)

        def rename_input(name):
            if name in init_rename:
                return init_rename[name]
            return rename(name)

        for node in m.graph.node:
            new_node = helper.make_node(
                node.op_type,
                inputs=[rename_input(n) for n in node.input],
                outputs=[rename(n) for n in node.output],
                name=prefix + node.name if node.name else "",
                domain=node.domain,
            )
            for attr in node.attribute:
                new_node.attribute.append(attr)
            all_nodes.append(new_node)

        for name in output_names:
            sub_outputs[name].append(prefix + name)

    scale = numpy_helper.from_array(
        np.array([1.0 / n_models], dtype=np.float32), name="ensemble_scale"
    )
    all_initializers.append(scale)

    for name in output_names:
        all_nodes.append(helper.make_node(
            "Sum",
            inputs=sub_outputs[name],
            outputs=[f"ensemble_sum_{name}"],
        ))
        all_nodes.append(helper.make_node(
            "Mul",
            inputs=[f"ensemble_sum_{name}", "ensemble_scale"],
            outputs=[name],
        ))

    def value_info(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))

    graph = helper.make_graph(
        all_nodes,
        graph_name,
        [value_info(n, s) for n, s in CONTRACT_INPUTS],
        [value_info(n, s) for n, s in CONTRACT_OUTPUTS],
        initializer=all_initializers,
    )

    opset_imports = [
        helper.make_opsetid(op.domain, op.version) for op in ref.opset_import
    ]
    ensemble_model = helper.make_model(graph, opset_imports=opset_imports)
    ensemble_model.ir_version = ref.ir_version

    ensemble_model = shape_inference.infer_shapes(ensemble_model)
    return ensemble_model
