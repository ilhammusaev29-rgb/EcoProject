import sys, re, os, urllib.request, urllib.parse, concurrent.futures as cf
BASE="https://openaq-data-archive.s3.amazonaws.com"
out=sys.argv[1]
def lst(prefix):
    keys=[];tok=None
    while True:
        u=f"{BASE}/?list-type=2&prefix={prefix}"+(f"&continuation-token={urllib.parse.quote(tok)}" if tok else "")
        x=urllib.request.urlopen(u,timeout=60).read().decode()
        keys+=re.findall(r"<Key>([^<]+)</Key>",x)
        m=re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>",x)
        if not m: break
        tok=m.group(1)
    return keys
keys=lst("records/csv.gz/locationid=8876/")
print("files",len(keys))
def get(k):
    p=os.path.join(out,k.split("/")[-1])
    if os.path.exists(p): return
    for i in range(4):
        try:
            d=urllib.request.urlopen(f"{BASE}/{k}",timeout=60).read(); open(p,"wb").write(d); return
        except Exception as e: err=e
    print("FAIL",k,err)
with cf.ThreadPoolExecutor(6) as ex: list(ex.map(get,keys))
print("done",len(os.listdir(out)))
