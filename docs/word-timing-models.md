# Word timing models

OpenKara times the words of line-timed lyrics on the user's computer. It downloads one of these models when a song needs it. They are not part of the app and not part of the artifact catalog: the app pins the URL, the size and the SHA-256.

Release: `word-timing-v1`

| File | Languages | Upstream | License | Size |
| --- | --- | --- | --- | --- |
| `tifa-1.0.onnx` | Mandarin, Cantonese | [TIFA 1.0](https://github.com/openvpi/TIFA/releases/tag/v1.0.0) | CC BY-NC-SA 4.0 | 80.8 MB |
| `ultrastar-ctc-3.onnx` | Languages in Latin script | [ultrastar_pitch `models-v3`](https://github.com/paradigmn/ultrastar_pitch/releases/tag/models-v3) | MIT | 122.4 MB |

The TIFA weights are for non-commercial use only. The converted file keeps that license.

## Interfaces

All inputs and outputs are float32.

| Model | Inputs | Output |
| --- | --- | --- |
| `tifa-1.0.onnx` | `waveform [1, L]` (48 kHz mono), `tokens [1, N]` (phone numbers of the TIFA vocabulary) | `similarities [1, T, N]`, 10 ms for each frame |
| `ultrastar-ctc-3.onnx` | `audio [1, L]` (16 kHz mono, zero mean and unit variance) | `logits [1, T, 34]`, 20 ms for each frame |

## Rebuild

`scripts/convert_word_timing.py` gives the same bytes on each run in this environment: Python 3.12, `torch` 2.2.2, `onnx` 1.24.0, `onnxruntime` 1.23.2, `onnxslim` 0.1.101, and TIFA at commit `61e1318566eec85551821fbc3176c2b3a54520c9` with its `requirements.txt`. Other versions can give a different file. Then use a new release tag, because the app accepts only the pinned hash.

```bash
python scripts/convert_word_timing.py tifa TIFA-1.0.zip path/to/TIFA tifa-1.0.onnx
python scripts/convert_word_timing.py ultrastar ctc_lyrics_2026_12_14.onnx ultrastar-ctc-3.onnx
```

| Output | SHA-256 |
| --- | --- |
| `tifa-1.0.onnx` | `c157dee0bf02e273115dcfee4f4246247b3c0f3958f23aee5d8fba68a37bb9a1` |
| `ultrastar-ctc-3.onnx` | `813c51606e74cc922b6ffc3e79437bbf057cbc53126f7b353b7cebb2372e97d3` |

Quantize the ultrastar model with `reduce_range`. Full 8-bit weights overflow on x86 CPUs without VNNI, and the model then finds almost no word.
