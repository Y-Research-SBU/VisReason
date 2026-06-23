import os, json

inp = "/path/to/visreason/Exp/dataset-refine/merged_selected_all.json"
out_dir = "/path/to/visreason/Exp/dataset-refine/shards_all"
os.makedirs(out_dir, exist_ok=True)

max_lines = 20000  # Number of lines per shard; increase/decrease as needed
def dump(part, buf):
    if not buf: return
    out = os.path.join(out_dir, f"part-{part:05d}.jsonl")
    with open(out, "w", encoding="utf-8") as w:
        w.write("\n".join(buf))
    print("Wrote:", out, len(buf))

with open(inp, "r", encoding="utf-8") as f:
    first = f.read(1); f.seek(0)
    part, buf = 0, []
    if first == "[":  # JSON array
        data = json.load(f)
        for ex in data:
            buf.append(json.dumps(ex, ensure_ascii=False))
            if len(buf) >= max_lines:
                dump(part, buf); part += 1; buf = []
        dump(part, buf)
    else:  # Already JSONL
        for line in f:
            line = line.rstrip("\n")
            if not line: continue
            buf.append(line)
            if len(buf) >= max_lines:
                dump(part, buf); part += 1; buf = []
        dump(part, buf)
print("Done.")