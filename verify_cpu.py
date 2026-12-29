"""Run only on the receiving Linux host."""
import json,tempfile
from pathlib import Path
import numpy as np
from simulation import ROOT,verify,invoke
from design import design,seed

def main():
    print(verify())
    c=json.loads((ROOT/'configs/study.json').read_text())
    c['grid']=[10.,12.,5]
    p=design(c)[0]
    p['theta']=[2.,1.,1.5,5.,15.]
    with tempfile.TemporaryDirectory() as tmp:
        for pol in (1,-1):
            def req(i,n):return (i,n,seed(255,pol,0,'pilot',i))
            first=invoke(Path(tmp),c,p,pol,[req(0,8),req(2,0),req(4,12)],1)
            other=invoke(Path(tmp),c,p,pol,[req(0,8),req(4,12)],2)
            for (x,b,_),(y,d,_) in zip(first,other):
                np.testing.assert_array_equal(x,y)
                np.testing.assert_array_equal(b,d)
                assert np.any(b & 1)
            single=invoke(Path(tmp),c,p,pol,[req(4,12)],1)
            np.testing.assert_array_equal(first[1][0],single[0][0])
    print('Passed mixed counts, skipped rows, both polarities and deterministic replay')

if __name__=='__main__':main()
