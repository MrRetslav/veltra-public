import json, statistics as s, math
from collections import defaultdict
N=["llama_top8","veltra_top8","veltra_top5"]
res={n:{x["id"]:x for x in map(json.loads,open(f"results_{n}.jsonl"))} for n in N}
ids=list(res[N[0]])
cats=list(dict.fromkeys(res[N[0]][i]["cat"] for i in ids))
for n in N:
    d=res[n]; v=[x for x in d.values() if not x.get("error")]
    r=[x["ct"]/x["wall"] for x in v]
    print(f"{n}: n={len(d)} pass={sum(x['ok'] for x in d.values())} err={len(d)-len(v)} trunc={sum(x.get('finish')=='length' for x in v)} noANSWER={sum(x['why']=='no ANSWER line' for x in v)} "
          f"outtok={sum(x['ct'] for x in v)} wall={sum(x['wall'] for x in v):.0f}s  tok/s total={sum(x['ct'] for x in v)/sum(x['wall'] for x in v):.2f} median/task={s.median(r):.2f}")
for c in cats:
    I=[i for i in ids if res[N[0]][i]["cat"]==c]
    print(f"{c:9s} n={len(I):3d} "+"  ".join(f"{sum(res[n][i]['ok'] for i in I):3d} ({sum(res[n][i]['ct'] for i in I)/sum(res[n][i]['wall'] for i in I):5.1f} t/s)" for n in N))
def mc(a,b):
    x=sum(res[a][i]["ok"] and not res[b][i]["ok"] for i in ids); y=sum(res[b][i]["ok"] and not res[a][i]["ok"] for i in ids)
    n=x+y; p=min(1,2*sum(math.comb(n,k) for k in range(min(x,y)+1))/2**n) if n else 1
    print(f"{a} only={x}  {b} only={y}  p={p:.3f}")
mc("llama_top8","veltra_top8"); mc("llama_top8","veltra_top5"); mc("veltra_top8","veltra_top5")
print("same prompt tokens:", sum(len({res[n][i].get("pt") for n in N})==1 for i in ids), "/", len(ids))
print("identical text llama vs v8:", sum(res["llama_top8"][i].get("text")==res["veltra_top8"][i].get("text") for i in ids))
sp=[res["veltra_top5"][i]["ct"]/res["veltra_top5"][i]["wall"] for i in ids]
print("prefill-heavy longctx wall s:", {n: round(s.mean(res[n][i]["wall"] for i in ids if i.startswith("longctx")),1) for n in N}, "pt", res[N[0]]["longctx-0"]["pt"])
print()
for i in ids:
    o=[res[n][i]["ok"] for n in N]
    if not all(o): print(i, " ".join("." if k else "X" for k in o), "|", " || ".join(f"{res[n][i].get('finish')}:{res[n][i]['why'][:45]}" for n in N if not res[n][i]["ok"])[:170])
