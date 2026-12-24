import importlib.util
from pathlib import Path

import numpy as np

from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, dequantize, quantize


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "muse-glimmer" / "repack_tq1_0.py"


def load_repacker():
    spec = importlib.util.spec_from_file_location("repack_tq1_0", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tq1_58_tq1_0_lossless_gguf_roundtrip(tmp_path):
    repack = load_repacker()
    rng = np.random.default_rng(1234)
    data = rng.standard_normal((2, 512)).astype(np.float32)
    source_payload = quantize(data, GGMLQuantizationType.TQ1_58)

    source = tmp_path / "source.gguf"
    writer = GGUFWriter(source, "llama")
    writer.add_file_type(144)
    writer.add_tensor("blk.0.ffn_gate.weight", source_payload, raw_dtype=GGMLQuantizationType.TQ1_58)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    converted = tmp_path / "converted.gguf"
    repack.convert(str(source), str(converted), "tq1_0", verify=True)
    reader = GGUFReader(converted)
    assert reader.fields["general.file_type"].contents() == 36
    assert reader.tensors[0].tensor_type == GGMLQuantizationType.TQ1_0
    np.testing.assert_array_equal(dequantize(reader.tensors[0].data, GGMLQuantizationType.TQ1_0),
                                  dequantize(source_payload, GGMLQuantizationType.TQ1_58))

    restored = tmp_path / "restored.gguf"
    repack.convert(str(converted), str(restored), "tq1_58", verify=True)
    reader2 = GGUFReader(restored)
    assert reader2.fields["general.file_type"].contents() == 144
    assert reader2.tensors[0].tensor_type == GGMLQuantizationType.TQ1_58
    np.testing.assert_array_equal(np.asarray(reader2.tensors[0].data).reshape(source_payload.shape), source_payload)


def test_repacker_uses_gguf_quant_sizes():
    repack = load_repacker()
    assert repack.nbytes_for([256], 12) == 144  # Q4_K
    assert repack.nbytes_for([256], 14) == 210  # Q6_K
    assert repack.nbytes_for([32], 8) == 34  # Q8_0


def test_convert_ffn_down_parse_layers():
    conv_path = ROOT / "scripts" / "muse-glimmer" / "convert_ffn_down_q4_1.py"
    spec = importlib.util.spec_from_file_location("convert_ffn_down_q4_1", conv_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_layers("0-3,10,50-51") == {0, 1, 2, 3, 10, 50, 51}
    assert mod.parse_layers("5") == {5}


def test_sync_vl_ffn_copies_ffn_and_norms_without_touching_vision(tmp_path):
    sync_path = ROOT / "scripts" / "muse-glimmer" / "sync_vl_ffn.py"
    spec = importlib.util.spec_from_file_location("sync_vl_ffn", sync_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(7)
    w_new = quantize(rng.standard_normal((2, 256)).astype(np.float32), GGMLQuantizationType.TQ1_58)
    w_old = quantize(rng.standard_normal((2, 256)).astype(np.float32), GGMLQuantizationType.TQ1_58)
    n_new = rng.standard_normal((256,)).astype(np.float32)
    n_old = np.ones((256,), dtype=np.float32)
    p_new = rng.standard_normal((256,)).astype(np.float32)
    p_old = np.ones((256,), dtype=np.float32)
    v_keep = rng.standard_normal((16,)).astype(np.float32)

    src_text = tmp_path / "text.gguf"
    wt = GGUFWriter(src_text, "llama")
    wt.add_tensor("blk.0.ffn_gate.weight", w_new, raw_dtype=GGMLQuantizationType.TQ1_58)
    wt.add_tensor("blk.0.ffn_norm.weight", n_new)
    wt.add_tensor("blk.0.post_ffw_norm.weight", p_new)
    wt.write_header_to_file()
    wt.write_kv_data_to_file()
    wt.write_tensors_to_file()
    wt.close()

    src_vl = tmp_path / "vl.gguf"
    wv = GGUFWriter(src_vl, "llama")
    wv.add_tensor("blk.0.ffn_gate.weight", w_old, raw_dtype=GGMLQuantizationType.TQ1_58)
    wv.add_tensor("blk.0.ffn_norm.weight", n_old)
    wv.add_tensor("blk.0.post_ffw_norm.weight", p_old)
    wv.add_tensor("v.patch_embd.weight", v_keep)
    wv.write_header_to_file()
    wv.write_kv_data_to_file()
    wv.write_tensors_to_file()
    wv.close()

    out_vl = tmp_path / "vl_out.gguf"
    count, _ = mod.sync_vl_ffn(str(src_text), str(src_vl), str(out_vl))
    assert count == 3

    reader = GGUFReader(out_vl)
    by_name = {t.name: np.asarray(t.data) for t in reader.tensors}
    np.testing.assert_array_equal(by_name["blk.0.ffn_gate.weight"].reshape(w_new.shape), w_new)
    np.testing.assert_array_equal(by_name["blk.0.ffn_norm.weight"], n_new)
    np.testing.assert_array_equal(by_name["blk.0.post_ffw_norm.weight"], p_new)
    np.testing.assert_array_equal(by_name["v.patch_embd.weight"], v_keep)


def test_qat_sequential_stage_ranges():
    seq_path = ROOT / "scripts" / "muse-glimmer" / "qat_sequential.py"
    spec = importlib.util.spec_from_file_location("qat_sequential", seq_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.build_stage_ranges(52, 4) == [(0, 12), (13, 25), (26, 38), (39, 51)]
    assert mod.build_stage_ranges(52, 1) == [(0, 51)]
