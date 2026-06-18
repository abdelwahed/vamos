import glob, re, json, collections
import pyarrow.parquet as pq

files = sorted(glob.glob("/scratch3/kha053/vamos/vamos_dataset/data/*.parquet"))
COLS = ["text", "lang_goal", "label"]

# regex: a "navigate goal-only" text is exactly the goal command
nav_goal_re = re.compile(r'^\s*Navigate to x=<loc\d{4}>,\s*y=<loc\d{4}>\.?\s*$')
loc_re = re.compile(r'<loc\d{4}>')

cat = collections.Counter()
split_cat = collections.defaultdict(collections.Counter)
examples = collections.defaultdict(list)
total = 0

for fi, f in enumerate(files):
    split = "train" if "/train-" in f else "validation"
    pf = pq.ParquetFile(f)
    # only read text columns
    for batch in pf.iter_batches(columns=COLS, batch_size=4096):
        d = batch.to_pydict()
        for text, lg, label in zip(d["text"], d["lang_goal"], d["label"]):
            total += 1
            t = (text or "").strip()
            has_label_loc = bool(label and loc_re.search(label))
            if nav_goal_re.match(t):
                c = "nav_goal_only"
            elif t.startswith("Navigate to") and has_label_loc:
                c = "nav_with_preference"   # goal + extra natural-language steering
            elif has_label_loc and "<loc" in t:
                c = "other_loc_grounding"
            elif "?" in t:
                c = "vqa_question"
            else:
                c = "narrative_or_other"
            cat[c]+=1
            split_cat[split][c]+=1
            if len(examples[c]) < 4 and len(t) > 0:
                examples[c].append(t[:240])
    if (fi+1) % 50 == 0:
        print(f"...{fi+1}/{len(files)} files, {total:,} rows so far", flush=True)

print("\n==== TOTAL ROWS:", f"{total:,}", "====")
print("\n-- by category --")
for c,n in cat.most_common():
    print(f"  {c:24s} {n:>9,}  ({100*n/total:5.1f}%)")
print("\n-- by split --")
for s in split_cat:
    print(f"  [{s}] {sum(split_cat[s].values()):,}")
    for c,n in split_cat[s].most_common():
        print(f"      {c:24s} {n:>9,}")
print("\n-- examples per category --")
for c, exs in examples.items():
    print(f"\n### {c}")
    for e in exs:
        print("   •", e)
