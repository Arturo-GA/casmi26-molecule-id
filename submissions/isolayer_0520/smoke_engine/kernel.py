#!/usr/bin/env python
"""casmi26-isolayer-engine-smoke (private, CPU): smoke test of submissions/isolayer_0520/engine_features.py on Kaggle.

Runs the Engine 1 feature script (inlined below, sha256 0c044bae378062866ac161a8ad0723715b5109cba027ccb2137755390373b5b2) on the first 40 molecules of the visible competition
test.parquet with the same dataset layout as the 0.520 notebook (casmi26-attributed-v4g-reproduction-assets holds
casmi26-v3-models and casmi26-v2-pool; dmitriigluzdov/casmi26-fold-safe-fpnet). No submission, no GPU.
Outputs: /kaggle/working/feats.parquet (+ .json receipt), smoke_summary.json.
"""
import base64, glob, hashlib, json, lzma, os, subprocess, sys, time
from pathlib import Path

T0 = time.time()
SRC = lzma.decompress(base64.b85decode('{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;4Nejy<GqiXbnxqb6lZtX{1ux(~eYVhX{34^qV?%#l<969&dqQ5fUg#ZL&+Q8pU;Py(n!mJBMG6GrzIjTNY-J0>hNU6CB6VGLd!#B@uSZK?yolHh=)jzzfz#^!MvCg{iK^d%SUpa{g&6J^+e0x4OyD7;P|Sev%wuzl+)Q`HkYe6Fw3(v${35CkdEJ+iNsw&&WoJYH=qnkLe6{>gCu$dwBc;Z(WVj5x_+i!R2PqeCRIxewB@Le#=5*OBK0HgYL0iMwY~3{~g-I61#e-*EWAA>ENbf&yT_8wH3NWp~|u==pc5J!EfEsBEOY2_<f<nXU6#jCc=2=Z8RF9&Xf|JDvsRp@hA}|k`R>K!+8}_bd(Yd4TQ4kYDLFCL}0s+!5}zUHLp2Jat*xVr`;T#p6fXR;DJ3z-hD&10v6nB>_~hX`R6)VWW=K%q7Jiwm9OLMpnpPU-(37ZLaBzB(fB9|DLC|>0$FC+@O^@rzi~T=1+BF=iB+9uBp>I3uy!40;0Bw`*^+JYmVctu1QI?ra&@#2h10S6GiVPke<IYERmFU8LI@OuQT9QF(Ep|8z7uFqzK(r6$qcc3PKM+lFuI_tVx-)>A8lvnv<el2fLo^5W)ODh8<SGd<68k{6kdZ|Cq#V`V7VJ`>L7%wH1P0a^@4A%kHi09=uwP~Rv@3yp;QQ0xn^zU=3CKl6v*LQ+3@U}do_9ODP4M_iV#WC$<t+zSUs8z{3DP!B%Uvh1Q!21(;4pjCU3cR-a{|K@kj5RlHM2R<s~A`W}G<8KvfyDn#cwMe#7JM497y&^S#CzIj(nk#W@D1`ESUOKFfE!5TOAIvl3BhIXx+1xSDTaGnXg$C5qR2VG!*iG^6C|Xb-uxhP?UOKNS|>>Wje}&S23JFIW7+gy!zp|4z)7aF9bTdSIq7tJn?R1bT7_7NNLPkyI%ANk1Qmn|8S`i=Ohpk>l~ND6Ge9t#%-#Ei|n5Hs28C0IPmdD<{W@Vli<V2O%@aSW|Al@OWbo3Nrc^%0@<M`f0`DFq<>y<|AMrf5Jx<%M~-$?aMFPr-jp}`TG@UJHwvps0|aes#9Y|crLeK&`9(T|7QV@OA*IU2L{?QzAegc_jPAqg{`BxaZv5*3)3zUgVl9g#{ng1WepJK;^hFZK^=mNgBazvkz&u3x9y<PY!QHq_^MZQ!dD9N5`eh_l@`U`EI&l;zMDIZR3)-rWGGX7W1((&1!a)#+eD;y133c6F~H@z0@mhMW#vR_ZEAuY!npFH5x(KT$SVVj_BwTtp3D)LH1nv<K4q^#heE8sCrx9*mgV}})q7D~{%}CsMVlHOT;3tvhZz)zinu8P={7-LqvXEQ98`S;?D+@PUU?NdLJ=;J!Op*{GE<R>3aw2Gb*ewH0~<2@Dyp*jF07_5h?AUDb>#PGGua0S?&X&=nmp24oPv=g?MW5N__I-zh<d^L=Ip@6SacDJhhf_w6e5R2aiPeu-pywi`H=j~--&#9H=If+vyw{9FRO$2z&Mr6kqmFaA%a~cd6UgYOGyc+<QIRisZYxK<SYILQIPwPr!wkl9IkU6H$#0w5?dP>f52EO`t7Pl&0R`oDSUY90;6BLBouUqq7RY1LMP6_cYJ2|{QnZEaMFl%g`^DS*cReW5j0T!HEOfk);MDU-05&t#}p~Oj0?>VS$bh_3Rq7(xOgsTqh_Vq`2+++|H^vIjl(XZV;%0!8%@QTsDPw!;lb-+5gVDz3^SEY3e|hWZqhqBJ6nn68QYKv%@rJJ_YMMM?y+!g91iqMxdFD)E7=tEsRMH;Uqk`WHz#KY+hu0~NBL6}fQbe17r~~`nPbwV1h*oYJanuWbZm%Ks6Eu=JVX>hKl}PNX*Yx~x=|&eR6xim&nBAe$B8TJ!%?{)T+}#z{LDeLeky;#yuj|%Ox6RBzozK&4bnG@R7v5qD@-!IQbDtwJ`ZH+gcILcz6hbV=^>2vfkTRfnZHsQebXn&HN35I_AytNchQKTBG)N7)Qm*Go8#t#K8B*jtgfdSu;<k6*-{+gE~|;Be%b?6Ea~zGStfd3Y0+p=X)>IhVsy@%B1W%~K|2>l9cD-%d%v^jkhbaJ5|WNnSxY}#$~_<01X44tIIP`ui^^9$wRrsBgm{rs!z%>OaT&}U&dOYt_(1b_>#eJF@S8Q12zgykacUWSrUBEV9;i1ARCWp;Zj~i|--mimgaQCYxZ)>Lj)S<jR>4GpX3ib_QQ}@df5x0Aoi$QlR;MFJH9?Q1o&W71zEhj3utofR4*1OJelQ7l(FY+S8cm+?p?l%hc+>Q4M)3SaJ7TZ!DxO5u14R4+=l=ZmS!zEvmJW>S$KpyYvI+V!WE7#+)}2IwZ^W7&hu<S^p2I_~ow_(zZcX9(N3lkXD>8N)@r^l&Qi5HqxthOqO5V7oTd)WO=xWv4Y~d)Gb$$-J!IGH;X*d-)-gtbVGAwC8j{?(IP+5*(s<%AWvGY@BS0dA8p3P-t9w7wn>}}MI&@8#EP@r248x$USZcxTyOeL_N<j1?tiG*ro{P{GX<5f2!ul+ZP-Es5ES{^xDf|5&bV1T80_?v)wZa%0<C)-cWf39vW!sHCit^5E~;$hf54G0dcH-Nx#m)OC>PD%Xz?z1tHWLpR*XS1huyK?a^(fXuWN}9{MCd9~7J|&%1^<tOa&Y@y7uu4$tYy1hkeWb40Z4v@|qK`3_y5N*!<Pxcb>d0b%%=G1=m6}~zWhuvI&q(cdTsm2UR!xb$YNc2gC*1-T->ME=Ba3`yX^{Bm-`}OZd5~~s8bglEb1`+Kj<PaX?nL3;7zwjP(H1=y27%C|f{-{vz874VsRMUx-vb9a01)N%C(u}`5!Jcc=oqrSji1rx!IuaKV6vD`pMHI<x%%ZWwKpBOq&SHtIl-9H@8wBpGxz<NqR&DZNu^<@W@172=s-+<zXwV$+fgfaA*#G7XX*C#>i-`*7B^f#=SPC&s`OMI`F^!hDG=@61BL%KT2+7$>f>ST(mk|HharL3EL3UpMjAi@?S>9CRXzk3a~J1{t&1WzPt!TXY5axZ98vdRuQ2~H>%|&mAQ{65g8N;igB~ziNZfWJwDPP`jxy;w<$xa~pCkNXLF_|<MK1ysL&47D%U!86Dj(Z?2tOV5v`6|=E4i;!(dbPUAC`OTjQUjh5oUQ93NL%x)pCQl{50Z?qHjN1Qt*+Zd^OH%DjUo)(R%cQcXymSFFv+znAimsfhK}(s{)sf)cs3b@oYLba_DSyv&t~ZSn)(i1r>-N7ODlMS;+nklas-*H=u&xK3zs9o7gZ-0~csLxv4uWE+m)>A>AqeRq{1P+wybDy{lS`er-cQcgOBUF0{1sBXd;e8XXAmY+;PKdej(wWMc5U`}B5{yk#N@&XE#ApYY(VSSD>rR;U#H+gCX2gAZCURVPf#vS-5hBSIC~G;cUreB#x|C04JqXj)~a#=@ftVDiqT;e4l|Oct(s)D|}f%6)CMDF~g30DXer?71QQn<#ar^HRp-G4b^MYBJ~y?-b3Hz0Or`)n7G==Q<th$XRcPe<w11j3><>R_4(Xa#ks}AV>lyWWZAX_dFsL`otfXehAG%Wo78K#APiSt&R<NSHYGB&(`lVS;xjYEH6L4ae(X7qfBrY!(CHx`&iTfm;rA{85ZO?+l|m)rdV^%qyx(-wRjW8t~;b<691Tvc_6Rph{y%4HFS$7`IM`z=0QUDh-zFvR1*<@CG&U1pPia4%eDmT(PD~|3`Yq}z3O>k*V)44iy8MHcS)4nDtc}ON%I!OYAJ$0S9=!ya5tD~0}CH|KtI%3$_}q$cvd5V3bI#y2G2jqSsCq0aV9(3MuK7iqj8shPO1D3ggxFi<$q1wrh&1h%plB3y1=^9$tnQJbC}OU?inq^`8K^MY5xpnoFB?H6G-=Jh@HWcS{VKZw6ff*P%&aHEIxSi^Pl$AnGy4Lpr7#&Rv--Iwkr?jSDkhe3Y@!7*uda~#qk6GZBof~Cv&<JhB^fhe@fw3^38m1134Z(Q>fsKC=wiiFwpULbh=yNy|E_-eyHYRRxpKko<kTUmf2&mX(P>!)7Hz@yrl0TAF(itCBYEF5AR7YjUH{D!V~kj-^1NxVoJ9~r<<&jf;O9OB62sCsiq>d^<+cJq1Sc!Ycb?q)p3w5(@CRXipKzejf2y7KhgzRn8<|~WIh~vr2}ndy${6r!r^JTUp3rH$LxGiXUko<^Vd?!BHjtSi$GQdeK+9!dS1x=avvFGOo^aZ{67t%3@AG*68p>1uBt(o%y-nYfKKGghwt%Zej-tzbJ*m52;d54TF6k+KD2sP&1L3W;BpbbtG=HzDb<~-RZxt$n9msN2c=A*qcM0yu0xe;fM5FeJ8YSzoF(11kHYfd`TzzCaE6_${hEFa2sgel<SO}?d5pJvxY{P_Yk!ByW|G2XyrWFjOM21{wU!qbM2cKDFyFO452c2|<=3|%nEU3J>UG7l=I%^jW8Hj{<AiAH@;5%Pbg{^u1;NewdFTgjZFVwyOxRxM<gL4|lY3C0%YfCLpy1{GeJ?q}-9if=6cuT`Pao9y!)Is-z~DuJ)QyTDdheMi;PmJjx|IB1SbAi!U=Q24!)tCfuR57yRj*N0eN(H~&90}ZoTP*;tSiP%a%h9Q2_S3XW|qR{f(~Go?K6XOd;OgZMly<h&}&iOW;RJ=Kv7L|n{H);zWii@U{{D}_ZJJQv;BG)A1dlwF+k|*gLxD>*6m1vk`tQgKHD9`(>Ihwi)u4}|F*g90-)<f5Wh3C_jO(5b$NDz6tKk1HoCaJCATXIVVEck$n|zG$dOhBlLRt{ix5aVL8+OFt!!TYN}E6T+tiPikY9e_Dx}gbg$6{$5dMkv=dxP7;f)xJx@6+1oGee^qvEHsK6^bUJC3>C0biKNS)4I8>Tv)Kau!L+m{L+!1kaC%)Q}0vCj8zJbyj-BVjOlwJ(_tilX7dKu5P{7DiUcx8N=<e74UxkghBAnWG+`|vp}R^6I}JoLxDpGUO?V)3{4&9O1mY=&TzV=%1N@K;I!TJ*tbiB`~kJ`3EWoWZW8n_O;%HziVumCs|j0PnBl$4S>o)0#qrTn?&9X?_(mL9D9OqbxV88y7wAh6tM=P5vMf{*mqy#cbMq5L<ZPY`lma5bE=ikehc%PXK7hF;A#GLkY2Amr<QTE@Qx}J+RhH%ZTVP;HXAhqgr~4{gQwbon`e90pUX%Me{sQa&=O0cnwY*TFlsm~zM-6XL77T25mG`&k#k2Mj%iH?`r2!H8zHc^wCH;&<1@CjH(k}RBE44EV{Ar!u(k#gUK5As;96TO0Z2uA(QHb|Ne2}O~v%AJ>{<RaBwL4*D6>}n-?Z;7Z{~s(?lxY(dwY|5>FU@cA+jqbUscLMWdymg$z_$XbF!WA>4tl?$x%^%!rlZqoMPe6}qdEFw$aGPf)|l<)E!;^vgSW=JVH>Dmqr}_6%)=*#>{;=K>X`4*N7~6EY7_|tVlX@B{z)~FckctOzJRT-00000p=hluHJ2+p00G${<yrs$;)PF&vBYQl0ssI200dcD'))
assert hashlib.sha256(SRC).hexdigest() == '0c044bae378062866ac161a8ad0723715b5109cba027ccb2137755390373b5b2'
W = Path('/kaggle/working')
(W / 'engine_features.py').write_bytes(SRC)
try:
    import rdkit  # noqa: F401
    print('rdkit present', rdkit.__version__, flush=True)
except Exception:
    whl = sorted(glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True))
    print('rdkit missing; wheels:', whl[:3], flush=True)
    if whl:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', whl[0]], check=False)
INPUT = Path('/kaggle/input')
COMP = next(p for p in (INPUT / 'competitions/enveda-CASMI26-molecule-id-mass-spectra',
                        INPUT / 'enveda-CASMI26-molecule-id-mass-spectra',
                        INPUT / 'enveda-casmi26-molecule-id-mass-spectra') if (p / 'sample_submission.csv').is_file())
import pandas as pd
te = pd.read_parquet(COMP / 'test.parquet')
mids = list(dict.fromkeys(te.molecule_id.astype(str)))[:40]
(W / 'mids.txt').write_text(chr(10).join(mids))
r = subprocess.run([sys.executable, '-B', str(W / 'engine_features.py'), '--test', str(COMP / 'test.parquet'),
                    '--train', str(COMP / 'train.parquet'), '--out', str(W / 'feats.parquet'), '--mids', str(W / 'mids.txt'),
                    '--work', str(W / 'isolayer_work'), '--reuse-work', '', '--device', 'cpu'])
summary = dict(returncode=r.returncode, wall_s=round(time.time() - T0, 1))
if (W / 'feats.parquet').is_file():
    F = pd.read_parquet(W / 'feats.parquet')
    rec = json.loads((W / 'feats.parquet.json').read_text())
    summary.update(molecules=int(F.mid.nunique()), rows=int(len(F)),
                   cands_per_mol=F.groupby('mid').size().describe().round(1).to_dict(),
                   lib_max_pos_share=float((F.lib_max.fillna(0) > 0).mean()) if 'lib_max' in F else None,
                   receipt={k: rec.get(k) for k in ('molecules_done', 'molecules_failed', 'seconds',
                                                    'mean_s_per_molecule', 'device', 'work', 'errors')})
(W / 'smoke_summary.json').write_text(json.dumps(summary, indent=1, default=str))
print('SMOKE SUMMARY', json.dumps(summary, default=str), flush=True)
