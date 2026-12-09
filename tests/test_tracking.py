import hashlib

from mlproject.tracking import data_hash, flatten


def test_flatten_nested_dict():
    assert flatten({"model": {"max_depth": 6}}) == {"model.max_depth": 6}


def test_flatten_keeps_top_level_and_deep_keys():
    cfg = {"seed": 42, "data": {"split": {"test_size": 0.2}}}
    assert flatten(cfg) == {"seed": 42, "data.split.test_size": 0.2}


def test_data_hash_reads_dvc_pointer(tmp_path):
    data = tmp_path / "data.csv"
    data.write_text("a,b\n1,2\n")
    md5 = "0123456789abcdef0123456789abcdef"
    (tmp_path / "data.csv.dvc").write_text(f"outs:\n- md5: {md5}\n  path: data.csv\n")
    assert data_hash(str(data)) == md5


def test_data_hash_falls_back_to_file_md5(tmp_path):
    data = tmp_path / "data.csv"
    data.write_text("a,b\n1,2\n")
    assert data_hash(str(data)) == hashlib.md5(data.read_bytes()).hexdigest()
