import glob, re, os
print(f"{'run':22s} {'epochs':>10} | {'float(pre-QAT)best':>18} | {'QAT(post-210)last':>18} {'best':>6} | drop@210")
for d in sorted(glob.glob('logs/*/'), key=os.path.getmtime):
    lg = glob.glob(d + '*.log')
    if not lg:
        continue
    t = open(lg[0]).read()
    nm = re.search(r'--name (\S+)', t)
    name = nm.group(1) if nm else os.path.basename(d.rstrip('/'))
    ev = {}
    for m in re.finditer(r'Epoch:\s*\[(\d+)\]\[\s*100/\s*100\][^\n]*Top1\s+([\d.]+)', t):
        ev[int(m.group(1))] = float(m.group(2))
    if not ev:
        continue
    eps = sorted(ev)
    pre = [ev[e] for e in eps if e < 210]
    post = [ev[e] for e in eps if e >= 210]
    bestpre = max(pre) if pre else None
    bestpost = max(post) if post else None
    last = ev[eps[-1]]
    e209, e210 = ev.get(209), ev.get(210)
    drop = f"{e209}->{e210}" if (e209 and e210) else "n/a"
    print(f"{name:22s} {eps[0]:>4}..{eps[-1]:<4} | {str(bestpre):>18} | {str(last):>18} {str(bestpost):>6} | {drop}")
