"""Persist explicitly authored individual decisions. Never chooses candidates."""
from harness import *
def main():
    path=Path(sys.argv[1]);decisions=read(path);assert isinstance(decisions,list)
    manifest=read(HERE/'packet_manifest.json');verify_files(HERE,manifest['hashes'])
    for decision in decisions:
        mid=decision['case_id'];packet=read(HERE/'teacher/dossiers'/f'{mid}.json')
        validate_decision(decision,packet);assert not (HERE/'teacher/decisions'/f'{mid}.json').exists()
    for decision in decisions:
        decision=dict(decision,recorded_utc=utc(),authored_batch_sha256=sha(path))
        save(HERE/'teacher/decisions'/f"{decision['case_id']}.json",decision,True)
    count=len(list((HERE/'teacher/decisions').glob('Z*.json')))
    print('Individually authored decisions recorded:',len(decisions),'total',count,'/100; no answers accessed')
if __name__=='__main__':main()
