import pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
L = pickle.load(open('s4_lists.pkl', 'rb'))
SN = ['before_mass_lead','pre_n1c','pre_n1c_dl1','pre_dualsync','pre_apex_extlib','pre_p5tail','pre_fr325','pre_aprior','pre_npx','pre_e180x','before_vt','before_agree','pre_overlay','final','misma_formula']
rr = lambda K, t: 1 / (K.index(t) + 1) if t in K else 0.0
def run(cols, C, keep1, lbl):
    rng = np.random.default_rng(9001); d=[]; g=l_=0; per={}
    for p in ('rypar','ciead','myco'):
        tr=[l for l in L if l['panel']!=p]; te=[l for l in L if l['panel']==p]
        X=np.vstack([l['X'][:,cols] for l in tr]); y=np.concatenate([[float(k==l['t']) for k in l['K']] for l in tr])
        m=LogisticRegression(C=C,max_iter=3000).fit(X,y); dp=[]
        for l in te:
            s=m.decision_function(l['X'][:,cols]); idx=range(1,len(s)) if keep1 else range(len(s))
            o=([0] if keep1 else [])+sorted(idx,key=lambda i:(-s[i],i)); N=[l['K'][i] for i in o]
            a,b=rr(l['K'],l['t']),rr(N,l['t']); dp.append(b-a); g+=b==1 and a!=1; l_+=a==1 and b!=1
        per[p]=round(np.mean(dp),4); d+=dp
    d=np.array(d); bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
    print(f'{lbl:34s} d={d.mean():+.4f} IC[{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}] top1 +{g}/-{l_} {per}')
allc=list(range(15)); few=[0,6,7,10,13,14]
for C in (1.0,0.1,0.01):
    run(allc,C,False,f'todos C={C} libre'); run(few,C,False,f'6 rasgos C={C} libre'); run(few,C,True,f'6 rasgos C={C} KEEP1')
run([13,14],1.0,False,'solo final+misma_formula')
run([7,13,14],1.0,False,'pre_aprior+final+formula')
