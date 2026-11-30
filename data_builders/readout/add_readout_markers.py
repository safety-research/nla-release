# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

import argparse, os, sys
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from transformers import AutoTokenizer

NLA_REPO = os.environ.get("NLA_REPO", os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "nla")))
sys.path.insert(0, NLA_REPO)
from nla.datagen.injection_tokens import compute_critic_suffix_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--base-sidecar", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--markers", required=True, help="one character per extra readout token ('' for none)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    meta = yaml.safe_load(open(a.base_sidecar))
    template = meta["prompt_templates"]["critic"]
    assert template.endswith("<summary>"), template
    for ch in a.markers:
        assert len(tok.encode(ch, add_special_tokens=False)) == 1, f"{ch!r} is not a single token"
    # the markers must tokenize as themselves after the template, without merging
    probe = template.format(explanation="probe.")
    base_ids = tok.encode(probe, add_special_tokens=True)
    full_ids = tok.encode(probe + a.markers, add_special_tokens=True)
    marker_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in a.markers]
    assert full_ids == base_ids + marker_ids, (base_ids[-4:], full_ids[-6:], marker_ids)

    pf = pq.ParquetFile(a.input)
    schema = pf.schema_arrow
    pi = schema.get_field_index("prompt")
    tmp = a.output + ".tmp"
    w = pq.ParquetWriter(tmp, schema)
    n = 0
    for batch in pf.iter_batches(batch_size=2048):
        t = pa.Table.from_batches([batch])
        prompts = t.column("prompt").to_pylist()
        assert all(p.endswith("<summary>") for p in prompts), "AR prompt without the <summary> suffix"
        t = t.set_column(pi, "prompt", pa.array([p + a.markers for p in prompts], pa.string()))
        w.write_table(t)
        n += t.num_rows
    w.close()
    os.replace(tmp, a.output)

    new_template = template + a.markers
    meta["prompt_templates"]["critic"] = new_template
    meta["tokens"]["critic_suffix_ids"] = compute_critic_suffix_ids(tok, new_template)
    meta["row_count"] = n
    with open(a.output + ".nla_meta.yaml", "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False, allow_unicode=True)
    print(f"[readout] {n} rows -> {a.output}; AR template ends {new_template[-12:]!r}; "
          f"suffix ids {meta['tokens']['critic_suffix_ids']}")


if __name__ == "__main__":
    main()
