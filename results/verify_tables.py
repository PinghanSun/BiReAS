"""Run with Python 3.11 from any directory. No model or network access."""
from pathlib import Path
import csv, json, math, hashlib
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent
def require(ok, key):
    if not ok:
        raise ValueError(str(key))

def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def close(a, b):
    require(math.isclose(float(a), float(b), abs_tol=1e-7), (a, b))

def index(path, keys):
    data = rows(path)
    result = {tuple(r[k] for k in keys.split()): r for r in data}
    require(len(data) == len(result), path)
    return result

def five(row):
    return [float(row[str(x)]) for x in range(1001,1006)]

def diff(v):
    m = mean(v)
    h = 2.3646242515927844 * stdev(v) / math.sqrt(8)
    return m, m-h, m+h

for f, h in json.loads((ROOT/"sha256.json").read_text(encoding="utf8")).items():
    require(hashlib.sha256((ROOT/f).read_bytes()).hexdigest() == h, f)

sens = index("Sensitivity.csv", "Dataset Detector Method Partition")
require(len(sens)==180, "sensitivity")
for k, r in sens.items():
    x = five(r)
    close(mean(x), r["Mean mAP50-95 (%)"])
    close(stdev(x), r["Sample SD"])
    close(mean(x)-mean(five(sens[k[:3]+("α 1.0",)])), r["Mean change vs default (pp)"])

main = rows("main_map.csv")
require(len(main)==30 and main==[r for r in sens.values() if r["Partition"]=="α 1.0"], "main results")

caps = index("PlotCaps/Caps.csv", "Dataset Cap Stage")
require(len(caps)==32, "caps")
for (d,c,t),r in caps.items():
    x = five(r)
    close(mean(x), r["Mean"])
    close(stdev(x), r["SD"])
    close(mean(x)-mean(five(caps[d,"16",t])), r["Difference_vs_16_pp"])

transfer = index("PlotS3/transfer.csv", "source method stage")
summary = index("PlotS3/BDD100K_stage_summary.csv", "Source Method Stage")
require(transfer.keys()==summary.keys() and len(transfer)==40, "transfer")
for k,r in transfer.items():
    x = five(r)
    close(mean(x), summary[k]["Mean mAP (%)"])
    close(stdev(x), summary[k]["Sample SD (pp)"])
    close(mean(five(transfer[k[:2]+("1",)]))-mean(x),summary[k]["Drop from Stage 1 (pp)"])

revisit = index("PlotS3/revisits.csv", "method seed stage")
require(len(revisit)==128, "revisit")
seeds = [str(i) for i in range(1001,1009)]
for metric, stages in [("current", range(5,9)), ("seen",[8]), ("AF",[8])]:
    delta = [mean(float(revisit["BiReAS",s,str(t)][metric])-float(revisit["Strict No-cross",s,str(t)][metric])
                  for t in stages) for s in seeds]
    print("Revisits",metric,"mean and 95% CI:",*[round(z,4) for z in diff(delta)])

jet = index("PlotJetson/Jetson_seeds.csv","Dataset Limit Seconds Seed Method")
rss = index("PlotJetson/Jetson_RSS.csv","Dataset Limit Seconds Seed Method Client")
totals = index("PlotJetson/Jetson_summary.csv","Dataset Limit Seconds")
require((len(jet),len(rss),len(totals))==(64,256,4),"Jetson")
for k in jet:
    for c in "1234":
        r = rss[k+(c,)]
        close(int(float(r["RSS_MiB"])>2048),r["Above_2GiB"])
for k,r in totals.items():
    for metric in ("mAP","P95"):
        a,b = [[float(jet[k+(s,m)][metric]) for s in seeds] for m in ("BiReAS","Serial")]
        for field,val in zip(("BiReAS","Serial","Diff","Low95","High95"),
                             [mean(a),mean(b),*diff([x-y for x,y in zip(a,b)])],strict=True):
            close(val,r[metric+"_"+field])
mae = rows("PlotMAE/MAE.csv")
for r in mae:
    close(float(r["Zero"])-float(r["Predictor"]),r["Reduction"])
    if r["Seed"]=="Pooled":
        sub = [x for x in mae if x["Seed"] in seeds and r["Dataset"] in ("all",x["Dataset"])]
        close(sum(int(x["Actions"]) for x in sub),r["Actions"])
        for k in ("Predictor","Zero"):
            close(sum(int(x["Actions"])*float(x[k]) for x in sub)/int(r["Actions"]),r[k])
print("Checks passed. Control contrasts are figure inputs only.")
