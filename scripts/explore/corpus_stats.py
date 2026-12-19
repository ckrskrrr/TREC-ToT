"""One streaming pass over corpus.jsonl to check feasibility numbers."""
import json, re, sys, time, collections, random, tracemalloc

ROOT = sys.argv[1]
PLOT_KEYS = {"plot", "synopsis", "premise", "plot summary", "summary", "story", "storyline"}
YEAR_RE = re.compile(r"\b(18[89]\d|19\d\d|20[0-2]\d)\b")
TOK_RE = re.compile(r"[a-z0-9]+")
SENT_RE = re.compile(r"(?<=[.!?])\s+")

def load_qrels(split):
    out = {}
    for line in open(f"{ROOT}/{split}/qrel.txt", encoding="utf-8"):
        q, _, d, r = line.split()
        out[q] = d
    return out

def load_queries(split):
    return [json.loads(l) for l in open(f"{ROOT}/{split}/queries.jsonl", encoding="utf-8")]

qrels = {s: load_qrels(s) for s in ("train", "dev")}
queries = {s: load_queries(s) for s in ("train", "dev")}
gold = {s: set(qrels[s].values()) for s in qrels}
all_gold = gold["train"] | gold["dev"]

# query-side checks
qstats = {}
for s in ("train", "dev"):
    qs = queries[s]
    ids = {q["id"] for q in qs}
    words = sorted(len(q["text"].split()) for q in qs)
    qstats[s] = dict(
        n=len(qs),
        ids_match_qrels=ids == set(qrels[s]),
        wikipedia_id_matches_qrel=sum(q["wikipedia_id"] == qrels[s].get(q["id"]) for q in qs),
        has_imdb=sum(bool(q.get("imdb_url")) for q in qs),
        has_wikidata=sum(bool(q.get("wikidata_id")) for q in qs),
        words_median=words[len(words) // 2], words_max=words[-1],
    )

random.seed(0)
t0 = time.time()
tracemalloc.start()
n = 0
seen = collections.Counter()
cls = collections.Counter()
plot_key_counter = collections.Counter()
has_plot = 0
has_year = 0
has_country = 0
lead_words = plot_words = indexed_words = text_words = 0
passages_est = 0
sample_postings = sample_passages = 0
gold_found = {}
bad_lines = 0

def classes(d):
    names = {c[1] for c in d.get("wikidata_classes") or []}
    if "film" in names: return "film"
    if "television program" in names or "television series" in names: return "tv"
    return "other:" + (sorted(names)[0] if names else "none")

with open(f"{ROOT}/corpus.jsonl", encoding="utf-8") as f:
    for line in f:
        try:
            d = json.loads(line)
        except Exception:
            bad_lines += 1
            continue
        n += 1
        did = d["doc_id"]
        seen[did] += 1
        c = classes(d)
        cls[c if not c.startswith("other") else "other"] += 1
        secs = d.get("sections") or {}
        lead = secs.get("abstract", "")
        pk = [k for k in secs if k.strip().lower() in PLOT_KEYS]
        for k in pk: plot_key_counter[k] += 1
        plot = "\n".join(secs[k] for k in pk)
        hp = bool(pk)
        has_plot += hp
        body = (lead + "\n" + plot) if hp else d.get("text", "")
        lw, pw, bw = len(lead.split()), len(plot.split()), len(body.split())
        lead_words += lw; plot_words += pw; indexed_words += bw
        text_words += len(d.get("text", "").split())
        # ~5-sentence windows, stride 3 -> approx passages
        nsent = max(1, len(SENT_RE.split(body)))
        passages_est += max(1, -(-max(0, nsent - 5) // 3) + 1)
        # year / country from infobox, else year in lead
        params = {}
        for ib in d.get("infoboxes") or []:
            for k, v in (ib.get("params") or {}).items():
                params.setdefault(k, v)
        yr_src = " ".join(str(params.get(k, "")) for k in ("released", "release_date", "first_aired", "released_date", "year", "airdate"))
        if YEAR_RE.search(yr_src) or YEAR_RE.search(lead[:300]): has_year += 1
        if params.get("country"): has_country += 1
        if random.random() < 0.05:  # postings estimate on 5% sample
            words = body.split()
            for i in range(0, max(1, len(words)), 80):
                sample_postings += len(set(TOK_RE.findall(" ".join(words[i:i + 120]).lower())))
                sample_passages += 1
        if did in all_gold:
            gold_found[did] = dict(title=d["page_title"], cls=c, has_plot=hp, words=bw)
        if n % 50000 == 0:
            print(f"..{n} docs {time.time()-t0:.0f}s", flush=True)

cur, peak = tracemalloc.get_traced_memory()
dups = {k: v for k, v in seen.items() if v > 1}
res = dict(
    seconds=round(time.time() - t0), peak_mem_mb=round(peak / 1e6), docs=n, bad_lines=bad_lines,
    unique_ids=len(seen), duplicate_ids=dups, classes=dict(cls),
    has_plot=has_plot, plot_keys=dict(plot_key_counter.most_common()),
    has_year=has_year, has_country=has_country,
    lead_words=lead_words, plot_words=plot_words, indexed_words=indexed_words, full_text_words=text_words,
    passages_est=passages_est,
    avg_unique_terms_per_passage=round(sample_postings / max(1, sample_passages), 1),
    queries=qstats,
)
for s in ("train", "dev"):
    g = gold[s]
    found = [gold_found[x] for x in g if x in gold_found]
    res[f"gold_{s}"] = dict(n=len(g), in_corpus=len(found),
                            no_plot=sum(not x["has_plot"] for x in found),
                            tv=sum(x["cls"] == "tv" for x in found),
                            other_class=sum(x["cls"].startswith("other") for x in found))
res["gold_both_splits"] = len(gold["train"] & gold["dev"])
print(json.dumps(res, indent=1))
