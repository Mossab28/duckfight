"""Summarize `duckfight evaluate` reports in a folder: python tools/summarize.py runs/confirm"""
import collections, glob, json, sys
tot = collections.defaultdict(lambda: [0, 0, 0, 0])
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    d = json.load(open(f)); a, o = f.split("/")[-1][:-5].split("--")
    w, l = d["wins"]; print(f"{a:16} vs {o:24} W{w} L{l} D{d['draws']} V{d['voids']}")
    t = tot[a]; t[0] += w; t[1] += l; t[2] += d["draws"]; t[3] += d["voids"]
print("---")
for a, t in tot.items(): print(f"{a:16} W{t[0]} L{t[1]} D{t[2]} V{t[3]}  net {t[0]-t[1]:+d}")
