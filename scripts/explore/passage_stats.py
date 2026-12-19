"""Sample the corpus and compare passage windowing schemes."""
import json, re, sys, statistics as st, itertools

ROOT, N = sys.argv[1], int(sys.argv[2])
PLOT_KEYS = {"plot", "synopsis", "premise", "plot summary", "summary", "story", "storyline"}
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")

def pct(xs, ps=(10, 25, 50, 75, 90, 99)):
    xs = sorted(xs)
    return {p: xs[min(len(xs) - 1, int(len(xs) * p / 100))] for p in ps}

def windows(sents, target, stride_frac):
    """Sentence-aware windows: add sentences until ~target words; next window starts ~stride later."""
    lens = [len(s.split()) for s in sents]
    out, i = [], 0
    while i < len(sents):
        j, w = i, 0
        while j < len(sents) and (w == 0 or w + lens[j] <= target * 1.25):
            w += lens[j]; j += 1
            if w >= target: break
        out.append(w)
        if j >= len(sents): break
        # advance start by ~stride words, at least one sentence
        adv, k = 0, i
        while k < j and adv < target * stride_frac:
            adv += lens[k]; k += 1
        i = max(k, i + 1)
    return out

plot_w, lead_w, fb_w, sent_w = [], [], [], []
schemes = {"5sent/3": None, "100w/50%": (100, .5), "150w/50%": (150, .5), "200w/50%": (200, .5),
           "250w/60%": (250, .6), "300w/50%": (300, .5)}
counts = {k: 0 for k in schemes}
plens = {k: [] for k in schemes}
n = 0
with open(f"{ROOT}/corpus.jsonl", encoding="utf-8") as f:
    for line in itertools.islice(f, N):
        d = json.loads(line); n += 1
        secs = d.get("sections") or {}
        lead = secs.get("abstract", "")
        pk = [k for k in secs if k.strip().lower() in PLOT_KEYS]
        plot = "\n".join(secs[k] for k in pk)
        lead_w.append(len(lead.split()))
        if pk:
            plot_w.append(len(plot.split()))
            units = [lead, plot]  # lead and plot chunked separately
        else:
            fb_w.append(len(d.get("text", "").split()))
            units = [d.get("text", "")]
        for u in units:
            sents = [s for s in SENT_RE.split(u.replace("\n", " ")) if s.strip()]
            if not sents: continue
            if n % 7 == 0: sent_w.extend(len(s.split()) for s in sents)
            for k, cfg in schemes.items():
                if cfg is None:
                    ws = [sum(len(s.split()) for s in sents[i:i + 5]) for i in range(0, max(1, len(sents) - 2), 3)]
                else:
                    ws = windows(sents, *cfg)
                counts[k] += len(ws); plens[k].extend(ws)

scale = 231852 / n
print(f"sampled {n} docs; with plot section: {len(plot_w)}")
print("plot words pct:", pct(plot_w))
print("lead words pct:", pct(lead_w))
print("fallback full-text words pct:", pct(fb_w), "share of fallback words in corpus:",
      round(sum(fb_w) / (sum(fb_w) + sum(plot_w) + sum(lead_w)), 2))
print("sentence words pct:", pct(sent_w))
print(f"{'scheme':10} {'passages(full corpus est)':>26} {'median words':>13} {'p90 words':>10} {'~tokens p90':>12}")
for k in schemes:
    ps = pct(plens[k])
    print(f"{k:10} {int(counts[k] * scale):>26,} {ps[50]:>13} {ps[90]:>10} {int(ps[90] * 1.35):>12}")
