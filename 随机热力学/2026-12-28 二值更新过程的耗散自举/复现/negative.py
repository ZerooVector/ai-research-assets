"""Regression test. Six early endpoint candidates must fail the corrected test."""
from verify import ROOT, F, verify, json

bad={}
for f in sorted(ROOT.glob("spectral_160_[0-9]*.json")):
    try:
        verify(f.name,F(1,10**6))
    except ValueError as e:
        assert e.args[0][0]=="index" and e.args[0][-1][0][0]=="cone failure"
        bad[f.name]=dict(first_failed_node=e.args[0][1],reason="cone failure with quadratic correction")
    else:
        raise AssertionError(f.name)
assert len(bad)==6
(ROOT/"rejected.json").write_text(json.dumps(bad,indent=2)+"\n",encoding="utf8",newline="\n")
print("rejected",len(bad))
