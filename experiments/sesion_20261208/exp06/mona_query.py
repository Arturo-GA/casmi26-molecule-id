"""Read the public MoNA search API and retain enough metadata to evaluate feasibility."""
import argparse
import json
from pathlib import Path
import requests

URL="https://mona.fiehnlab.ucdavis.edu/rest/spectra/search"


def fetch(query,size,page=0):
    resp=requests.get(URL,params={"query":query,"size":size,"page":page},timeout=35)
    resp.raise_for_status()
    result=resp.json()
    if not isinstance(result,list):
        raise ValueError("Unexpected public spectral search schema")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--query",default="exists(metaData.name:'ionization mode' and metaData.value:'positive')")
    p.add_argument("--size",type=int,default=1)
    args=p.parse_args()
    records=fetch(args.query,args.size)
    print("returned",len(records))
    if records:
        r=records[0]
        print("spectrum",r["id"],list(r))
        c=r["compound"][0]
        print("compound",list(c))
        for obj in (r,c):
            print([(m["name"],str(m["value"])[:60]) for m in obj.get("metaData",[])
                if any(n in m["name"].lower() for n in ("mass","key","precursor","license","library"))][:16])


if __name__=="__main__":
    main()
