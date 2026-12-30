"""Convert the two word timing models of OpenKara from their upstream files.

See docs/word-timing-models.md for the sources, the environment and the steps.
"""

import argparse
import copy
import hashlib
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SOURCES = {
    "tifa": "36595b2746f0d1183346fd448c7b99df9d7c51fd403bc45025438c3ebf439396",
    "ultrastar": "f826070a56bb81e9cf8e056ad12ac9f0ad3d378aac460b6d905bac25a6df51de",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store_as_half(graph: onnx.GraphProto) -> None:
    """Store large weights as float16 and compute with them as float32."""
    weights, casts = [], []
    for weight in graph.initializer:
        values = numpy_helper.to_array(weight)
        if weight.data_type == TensorProto.FLOAT and values.size >= 1024:
            half = weight.name + "_f16"
            weights.append(numpy_helper.from_array(values.astype(np.float16), half))
            casts.append(helper.make_node("Cast", [half], [weight.name], to=TensorProto.FLOAT))
        else:
            weights.append(weight)
    nodes = casts + list(graph.node)
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(weights)
    graph.node.extend(nodes)


def store_as_full(graph: onnx.GraphProto) -> None:
    """Turn weights stored as float16 into float32, which the quantizer needs."""
    half = {weight.name for weight in graph.initializer if weight.data_type == TensorProto.FLOAT16}
    renamed, nodes = {}, []
    for node in graph.node:
        if node.op_type == "Cast" and node.input[0] in half and node.attribute[0].i == TensorProto.FLOAT:
            renamed[node.output[0]] = node.input[0]
        else:
            nodes.append(node)
    for weight in graph.initializer:
        if weight.data_type == TensorProto.FLOAT16:
            weight.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(weight).astype(np.float32), weight.name))
    for node in nodes:
        node.input[:] = [renamed.get(name, name) for name in node.input]
    del graph.node[:]
    graph.node.extend(nodes)


def convert_tifa(archive: Path, repo: Path, output: Path) -> None:
    """Export the audio encoder, the phone encoder and their similarity as one graph.

    The phone numbers are float32, because OpenKara only passes float32 tensors.
    """
    import onnxslim
    import torch

    sys.path.insert(0, str(repo))
    from deployment.context import export_mode
    from inference.api import load_inference_model
    from lib.config.schema import ConfigurationScope
    from modules.backbones.rope import SingleRoPosEmb
    from modules.functional import cross_cosine_similarity

    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(archive) as files:
            files.extractall(folder)
        loaded = load_inference_model(str(Path(folder) / "TIFA-1.0" / "model.pt"), scope=ConfigurationScope.FA)
    model = copy.deepcopy(loaded[0] if isinstance(loaded, tuple) else loaded).cpu().float().eval()
    for module in model.modules():
        if isinstance(module, SingleRoPosEmb):
            module.use_cache = False

    class Aligner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, waveform, tokens):
            frames = self.model.spec_fn(waveform).transpose(1, 2)
            tokens = tokens.long()
            audio, _, phones, _ = self.model.model(
                frames, tokens, torch.ones_like(frames[:, :, 0], dtype=torch.bool), torch.ones_like(tokens, dtype=torch.bool)
            )
            return cross_cosine_similarity(audio, phones)

    torch.manual_seed(0)
    example = (torch.randn(1, 48000) * 0.01, torch.tensor([[3.0, 4, 5, 6, 7]]))
    with torch.no_grad(), export_mode():
        torch.onnx.export(
            Aligner().eval(), example, str(output), opset_version=17,
            input_names=["waveform", "tokens"], output_names=["similarities"],
            dynamic_axes={"waveform": {1: "L"}, "tokens": {1: "N"}, "similarities": {1: "T", 2: "N"}},
        )
    graph = onnxslim.slim(onnx.load(output))
    store_as_half(graph.graph)
    onnx.checker.check_model(graph)
    onnx.save(graph, output)


def convert_ultrastar(source: Path, output: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(source)
    store_as_full(model.graph)
    with tempfile.TemporaryDirectory() as folder:
        full = Path(folder) / "full.onnx"
        onnx.save(model, full)
        # Full 8-bit weights overflow on x86 CPUs without VNNI, so use 7 bits.
        quantize_dynamic(full, output, op_types_to_quantize=["MatMul"], per_channel=True, reduce_range=True, weight_type=QuantType.QInt8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_subparsers(dest="model", required=True)
    tifa = models.add_parser("tifa")
    tifa.add_argument("archive", type=Path, help="TIFA-1.0.zip")
    tifa.add_argument("repo", type=Path, help="a checkout of openvpi/TIFA")
    ultrastar = models.add_parser("ultrastar")
    ultrastar.add_argument("archive", type=Path, help="ctc_lyrics_2026_12_14.onnx")
    for command in (tifa, ultrastar):
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    if sha256(args.archive) != SOURCES[args.model]:
        raise SystemExit(f"{args.archive} is not the pinned upstream file")
    if args.model == "tifa":
        convert_tifa(args.archive, args.repo, args.output)
    else:
        convert_ultrastar(args.archive, args.output)
    print(f"{args.output.name}  {args.output.stat().st_size} bytes  sha256 {sha256(args.output)}")


if __name__ == "__main__":
    main()
