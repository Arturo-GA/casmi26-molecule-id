#!/usr/bin/env python
"""sigbench_20261202: ICE+GL scores for bench candidates (shard f2b, CPU).

Scores ISO-view candidates (S2, truth-formula isomers, top-20 of the ISO+ base) with the exact forward-model
packages of the public 0.520 notebook (casmi26-iceberg: ICEBERG msg_all; casmi26-glacier: GLACIER MassSpecGym),
same input construction as its cell 36 (ICE: covered spectra; GLACIER: policy H1N1). No submission, no labels used:
the embedded rows are (qid, pid, crc32(smiles)) of the bench candidate table produced by jarturo/casmi26-sigbench-build.
Output: /kaggle/working/icegl_scores.parquet (qid, pid, smiles, ice, gl) + runner meta + summary.json.
"""
import base64, glob, json, lzma, math, os, shutil, subprocess, sys, threading, time, zlib

import numpy as np
import pandas as pd

T0 = time.time()
SHARD = 'f2b'
BUDGET_S = float(36000)
THREADS = int(2)
N_ROWS = int(5607)
INSTR = ['timsTOF', 'Orbitrap', 'QTOF', 'IT', 'QQQ', 'other']
WORK = '/kaggle/working'
SUMMARY = dict(shard=SHARD, budget_s=BUDGET_S, threads=THREADS, n_rows=N_ROWS)


def log(*a):
    print(f'[{time.time() - T0:8.1f}s]', *a, flush=True)


def save_summary():
    SUMMARY['seconds'] = round(time.time() - T0, 1)
    json.dump(SUMMARY, open(f'{WORK}/summary.json', 'w'), indent=1, default=str)


ROWS_B85 = '''
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;ti*Qaa{mufqWU0?9do)HG{^rjRWh~o)Mj^;sb{llVbNRze7%H;Ws881m<?-)k_3<;a$rdm3u1EUf%+8-6#<LEjY~u
$ibc220h1Ii*^Xy$yB-uThM+rf}U<yT>v-Lt~U9Dcq_qe2O;l7wzNshc>0`rBj7Jr=mTGS+oJG}=M*80GR|lB_t05l?NckKQ1ZH#K3&H;B1^GppKB>{4wBU4
RNa)YS4jO%%|`@~J?6?e^^j;`r%LuH0Z^%(<j`J9DL%<Z7)(}(b-K7Ew#@ztXI!%|7Fo?SX=BPdBnTgp=Ot;9gvEEK^dKYjV|72HZ`Y%qPo}jrT93fE(<Vdm
Hv%k@ZCZ%Vne9+lfnyMF)Zy5TgX%+E#rGf-NwIHON+JbkjW1RZEMNgdv+Tv0lXhh44u+)G4b8||YHq_@xIVUEb9Qg=jBR$C@<3DJZC^nc{$zr6W%@V`5h+3H
YWH-)Aydwz`w*m8nh3ZxAjKFvH~{2_tYcxKk``9i(dtWF*D)TI0KK<_UJjpW`*iOUxa!Cb{d-t0=6j=DcR9T$jed-+bV-vl%vf<*dREh+?2}z80e_ahfBbD*
oxu4xWDe+{&p8Y}9{rUJ1QGA|XbZzz1La4KxxK}X`Nu>siCnDp3;_wC%$v($@xGn<7M9E;7WF%NTlL$G2?};=`G-L1S+eEq%fP<V5s@DSQ(e|+)8~bvXeHNR
z$)-(E!>@8Mgb4d`;;oFX?tDm=+7ok^k_L%Rq4<Nb-^|AEBRTG2^6+7-s93OwXxo7X1NRnW!>>Y68}L2=`HIbt9>Q}j07)t@Q&kpIWn}Zn%%TIEllFqMiW`y
;=i?OW+y1juskqPG(=FoZ-fwhCm#~^hGuNmWBTv6h}}qzg~HB6`<->e-ht2}IsNAT-d`5Ai0bA#0YI+~lbaS+UA<@1kT|A9O={Y%)O{T-CElpqtkc+P5kAC#
7!tYz+_X@Accrb#q97s_ka^~iBrm;*+m_ww<|sn@^xe=moJR>>NPZx=YxI#<?yin{57sXJC!25sB!A#27?c4PO~siFbRCvKI_jXDz8SFQ{lhmHIsSNWJ=dfu
I_tyj&-(VVDHLo+*8{082JxPvCYg%1deKMo*e3oT@Xxe70TcC@!mMQ`<H4xqtY=E+-hoWgVieS3aStEW4(R~0uYN>9@K?d0kFC2&2((N2EpL@X+qbvT)?om(
147O@7`A8je7ZwcK{kZcYzvka?(>ggUe)JoM)EEBt$%ko!sSyDcN~p}@_Qf@4N{>zzzoZu<PNPjr@geI;Fx5W!vA9qZwt$7J4*@Z+3=m@MHD!w>Y#QkC!s`s
#2v}zyx<EQ6oIE5==8d>sy(+Ncx(Hj!+{z2_w^2VDr*@h^kgKJi9Vpe1~4xiYw%$|LGduac4=7VAJ)JSoiod#I>P_k9(Gf0{?WA~=dGrk{m6b&)7@VQI^QW;
pgCUle+fpk6JZ2}(1C+1l*(+kz)wvt5BTk=aYpgjokBH9Om$)LP>5Z+sP3z8SUitZJ~9iIZUiuxG1{gVD6Xv+*#P0-;4|lX|I|2^AQu=}a8+tFk+(YCPxLli
jm)UZ7HR*i20ht9xwaPh53bcmMK`!aBh5%+`lXZVYBNLC64J9aDl~c2pfuYV)aKaok^bV}H8&-R=d8Wo6(ppYGXf*6b-AI%L*G#1QoKh4Yq}QC#ENX2Dr-q@
0@8TFxvIh<R)Y@1%A#sp`dQ+*O`b=t$dCq;4}@dp@^$t0VL#ak^f7K*qofdfCB^&7u6zc~KYPi1T06Oow38+;-3K6)|BUI4AX-!j;(U>rWzp95W5E7(AB|bG
Y^rXgTHB3SKE`nY`@zs6ZUtX(V1OTO(rQ3D82zO70w_ZQ0r1>|C5|50p?7nlH*Aw?b?&E|3$i1!;Y<@2aFlf#7ctvbI=hKZqXBbZ0ez(v-S_Eti%S}fg`H{l
qkE?5@LLSe{;0<~W$@jbH00A)(oa*o>q#xtCc3a_*?0gdsmmTel60@#_D%Nam)Z=f?@$`VCA3|qfYKVjYJ7C5$Mz+rvP63>&~(<PZ7{Fy$-C+&xLjsHfJ2GU
@~yK7Jz}XKkd<6qqdiggZz>r8=_55=3=4<ODW@V*n}%giM2V4;8h;_Zy38<%4mJF-qsfk<n9frz@HU|Zu2rJv+E_Y09H*e}E_qJG1M80%FxC=eN|=yRn5%NB
-8_Sb4w5QH&BrL%l(Clqgfa({h`SORDp$R3zLaKKPzH;-<*KvYy6gGg<9F>+!5hw<5H7+wXo1hcof~H29E=G;1#|l9u&IsX1U|f*ma<s(1+3N+LQ#?o77bGO
$cTZpasJLQvBzZpR5P_6k36Y3MJ^jzPL_{J50}%z_o&94xPL<wKhRV)^Z%$xsX&tHg&rMG9`{B^(5$=p*p4~(@t2fdGgN(*YG&wS*nf~hymiw8<Q2FJ9m1br
l`H^%u{;iwbQW$$#@X<m-n5hNtlghxc@k@qVZ5Q4LRvaIhpVxFpCcn(!>Q}%ulJ{!lI?q}q%troI9$0r|B*&WNpDY_XcdkXYxZ!)cx{)*u<@#?eWRDGR?aB#
1LOpi#InBk^nOSK{DkJLq*aXEnpWa0?&xGxXqW<aPn(n}(=gSaiVoTUd#+&DA+e6tD_%r4lRxe9$USF(4_v2rpVXX9N&p>RMeVAQy$~Iin)6I+`)pQ8^+Zsm
>M$cP96j_DAk=0oNE13J`aH0UjTEC4oTP?sN^mWknU{vFraLJA#kPn9FoMGuNdiRz;MNX=zAnHv2Hr4WQkHzlwJU}w2OPWYFYTQwK_05N4}yNI=Oy{eytwvx
km}f}ioFx0zA8pdDm_Ld7|PU3C*IO-z4tFnnca6{;)(Wq!K8-fD92Oqk=I=DKfX;krv;<(6IBEofU)Pj16(@@ki6$@5nGRP6Lo(+kSB!p=*eU-LiDt~6Kw@y
>a$a;IlwFpoVBS;!l^E19~3@|j>JTc(`%5X?nlxJPb`>!RbY7~hjW7>`f46FDn-f0QP0s)jR2`s9=Xk#yKwIA_1gqU%`G0W?g4Xf4`yUvZrk0hKK(-C$e-|*
y}Y*_@i>f{9Nv0i!pRXG1)KpUh87X2RhID<JMNGp$S(tFR`2uSe&8FsMc4(bTWF-(Ul!!DF%4ZrC`=o)a8w;A09Q<ZK!78(<ze!X%(-!V=FucJssY-!gXevV
Ega#rNz7McbcOTZF_g&K2t3R2u{0*&nfFMo8NPp1J+Hv6&to3DGMnh&YLo4ljb!<U52C6|htG~FPv8DqyJ=KhdgFF`SXL<mptn#KBB4JOY=QzAGlW?CWVwa5
bdE<v-aMPhe$d3O&VHVm@}#i4n%o6d(-zeb)RwB=S?yXx_eQ2L>(-Bu4-~K@Ol>lB0@@v!pF81B+R_#Vz^0;>cx(NYi9ECb5i?tfU5cjwx_VBUzmmEQg1QE(
_k)yKLr8onBy~O$myYe(WOd-MCd6Tb{u*lf{?Kf}9EvAHRq$4TkdHTPb=NSOj-NJs->O!Cv6WR37^8mmT|qR78u_tkMrj@H@SaX}WLVE6=-DZ18SZnk3^b0;
22@alx9fz2H1NKonWDZOn9Vf3`ZjjL%w^cVg97aC@RoC_rfKx;q!`gO8rkX`kmS!=qkCcga6Uweq`1Cq%O%D+a(lzh===R~;D$)fgm;cetZJo5fybtcY6cq&
4EE4R5by<9@EW%HXivy!DAaAhQ<wR5CD$aHCBSI@Zcsl`T<2$=>BeIs<n5JxOo`$)V1arV9V{J6t2&!+^6sV1R=_gA5Kq&OZS7{y^)LnmB(1mOu%l*diXkIq
KSu8jtrk$cRni<i;<Y8_6p){|I;W)tCTD(?p-j(OVxrb1UzGw27^uRTBc%&kn-@C0Q}(LlrRxCbvSnTDu5qO-e|@OLP>3zGY1(QFjbVG1k1%2>=BI5lA**YX
I9y^V3wRpYZRY<yyNCqXWwB~GsUp%4!CySqyG&~cLBRi%#I99Y`q@7ZHY-9w$={dg@q;?iaN@AFf-l+G<ONUQV*4P43@2d&<at{fLl|U%S!_P~o@J>{|0pRd
GpV}mo?3;T({1X1Qs%;so8-(4PK0U*FbMN+`DBZ6pm2~%2V28&&kbh6q3|Igsl+90qK#8$gQ>8^d#Q_yy*;^1R;_uD!*2W7JlXi0j9gNm-va(0%MB}Yf`tF+
Usc|C5Id!JxXD-vsF#e6Sbs)uccKo{Oh+DW2;5h#KES=7p-W5Jx9ZTgSXOUlhFwe!uW_)y!AMb_Rf$zM%i(Tv6z|2JxeBFBgq`{Jzweq4@4X8_imDm~N}j9)
DkV=Ix;WY+UTbPlu$K;*6lo5e0>G&V0O8Iw1Pr_fX^=-~X$`|Gf&aLri^fPDV*ZH1@W><W`N$}jp_H;*Q5SbsrNjqt)#F5cDu~IQWM+eA%2t0%w5J=)mR1&9
4V);2tAdq=WE#}9guNY=drV)vyk1PC^;nftCl+Le{bYWqt8wxR<xF=T>-5GJ0i*MZwNnAX_KuKKH5a}d0K*-q<|uc3h6bA$5>z;VRlAhw=G!@ZUk)b9%@I5X
|0kAh&7ybS7f{)?jf#YdQ$y=lKVBI#y`-k1GwGwODl7XfYPM;#SZWA3p4P&kh;<*GRUfTdQsK2r+hc{`Ch_c<L7hFVXTT;QJDKx%z2;gi<>z#hZ;$*-CIlcG
vl3o$klR>2?w5b}437{zw)fcK%R>PORKg2KSq6!rE0micl`7>9o#d;cfGJVnLEcT<?ahj;x=~&`^YcMav*S*)l`;JMIZmLxN!lM;bi}vCB&n&@*nYJPCZNJl
N5b_v_mdW?Cj#aFty3djK!Qrk$mM3f5!7t-3&wy<q#b}x6_J6(LpK$OlOa2z=&ES}0!<MKP=`&p>ivLvt6ejJ<a@S)l%<a?_axsBgN+QPsVazL#$)woM(4iP
ggFlAZ3qYP#N41608dw#!fS#Zt3Z4{Q2?{a+}J*&U8VwV;yT}{W+#Sbe52DUu!O5G#r|A=l*#}{c966c{)(VMtS_SesFyYAT7O<X_(4Qpd|geh3ke@bbOjcO
yU@u5l2{g~pXp*3YlaRakUzXGEIxiX1X=;N6c^Z#mmH;AR59DLg8@FcJk;kRw*H4!000!6seKPwU(?HY&1bkaV-NVmSlVO!tc)MAqE8O_&}oHosz(~YU(OLW
%FJ%Bd}OpaAZDI%c+qQcckjX5j<)uxpd4zPNQ^i>karRdursT)7vGE*D(?j9xdkH*-*X}@qsLE>T*Iwa1_*5dyo)l9dskgKgZYA?%;5h+g@aX$iskwL<oglb
#xZ!GiHH7Lqrog#g*CHzrH0+fCW3zWJ^}X(=swnr)>N>ueeL~=3P$-`4Y3j5?{l#3OZgMoi*e9IQ%t-r^GfFv&lZ5gNzB>_fiys2)ZZsL7ot#AM`X$)62$=5
#d#sh+X`|Ao(N1;!v<(*du6mG9;-0?{WoaBetLnu$)-7CoUX<&L&N?^^;mG*d0}ghJclF+Ig2gk|B441<<u8+hGePY5O6;x+wgx?d%&tEHR_XLnU=_0yqU-&
PPD|hwV<H!u~SGu+uv)Sm6_%Qa{C^}BNCY*6H=M`s5cf=?aYsUg<Z01TQR+2Hvi+cBX$3g&IIEXfXLb!R8<jz9qvX>3tqO?xxeCR{iV)$$>H(HrBwA8cFWEK
p>aEtg<1x#X<|kVKpz#nMMPR3zO2~?j_uz-Qn&_#^A}>orCtW_bP9xi1YxXnKC!mzKUmgY)#8Dg`p+(A!NNTiSfCJ)FG#?$9I;Ualsosq_mtHrDV0&P04py7
HBmZhm^@R}IEiSoF>YzOMYLCRzUBwkxpW=F6=yUaQFElb^T`6Xp)iQ81->>&`&2b+vtPDEbcYlZwR^S*45X#G!>ExrFiV#cB|+_?zEG?Bz^+5@*0fzJQ5`}(
6ya|($)zBDWc8Z{A65vud(1zq=j{?_YCKr=uq7clhRRw$o$tpMM#1e3{r%`Q#mRyO?nV(TFN@9W-VWOw7og=S-&vei^|&13>RKp}kJ5G4qA<-M>9&jVB+LvR
w!Iri+Nbdr^b<|4#x#C?4n=H8c~;$=R$kz1Uy-tn0!pNEHp9HwJ{-oMd4oKi(deTOOH7Ol{#D?aiuFWR#HSrK{jerii(`CRSP+v-(Wn$;aa6xYB#5#gN1T?v
eYpsX(jS)d1?_g_CO6W3v>Rl@Qv)hPJg05>oO@`F88(pG4u@CTc=fvQb%6W&g575W$Pl3trPR|nxbaJXL5soHKNxIO_^`$Z3TaA2_#Ns`%dkJQo+-Y++$(5M
e=2Oz@Ij2qfX|7&!A{C7+W@Y?ueq46HEejg4TP?JT?_{gMFVisu!6;4`*@J$)~#=Npp}XNQr8z;7CA7kNbf+)El1ZL&d;e5KPyP3`{_D&DDSM^&z33>e*lbC
?v5N?)Q4EMh((zw&Djf3Qk%fYU(8%pm_yn+i~g{?*BowzvMcnoFMY_$(SB@;w#&U%(dHsKYahWiHs5`E<m!S%AWo=t1{T7ti8dOT1L|Z44TvZZorVu@>%@q@
TuS!3$O!QubJ+mCezcyy!)W-G{?JZjWPQQpe8YzgjDG?+*N$Pp+XrJ4AG@BC=^#Y(TUo~&AoR_vBwv;=py}*dBj06ex^w_`$T-hRmP-{(k?kWhO0sMv!jscp
hv4_qyN=#o+XgKh<X(S1Cb^{^^w`;$W+?lZn5>wZY(Pvo)$0khQmvOby#h>V#h}ve+PzrEeyT}DAlQjhG15}};|RuY?pDD|R9@~JESOI?DN|y$rLDCR{Z!cm
w!;$iK?q!drqB~*{+$ClsV8HY&`@cHK7Q+YF*4_R*4N&nn8mA#O~43)K5GL(Dm!a@!>;3hen-?kRgITX<Ip<-4qK2yZ**|}yW?##PK-F_ZzllkkT5+O_Vb(F
8Ydu$@BLk_f;tS!@2eTB17FgH@2I*;{T4{i9waM1AnWl8Q7EXxlnd^yaaA6snWg!hy?0<d+UXH-Z;q#PvAJR+3qoKSiaxDp+Bz>;gy&EiS}@+kA5;yC^w>vr
w;~Bf5rvTln0m8P*~mwr;eXO9pNX$sNESiLHCP?76|Hn1@#vzd-8^~AywCo<k+TGuc`~>3bxwy>7_pPU#-B@pkBkv)zTiZmom-^LQ=b?Aa^nRVMea3Na^ePO
ar{*UMVel)2U{EhYSCuJ^zuEQ$||IS$`#BDf)eYEn5Mfvfe#hM2v#lQbY~BX9`z7kVJS$8qjZZc1^UL)!~3W+<%v|<?movgc=CwCw!&A*eMTElr7kW(7UG?M
?``YiC0We3mUpPRUKP*#?%T@6zGpN$(8F>3GJ}q>VUWPdz|eqjCdS)+(7v;ej~4p6$;DASMv`RQD8}*&^ol7oz|v9rVUAr`9ldNZMa@SBX07GMTXRiF<zf{s
b>J(Vr3MrUn)C%Jhz?@1*k=iGr?4D*lYKGp6X<9sI5!Scec4i9hIIV}BdF%B_|5+AoTqhmB`$hpbWnWX7Vmd2QwZ?4wI)>>+Qe~AD^;a8Iy)3vhlFZknXHaK
YZ}&!7xFqK>@0!sdt+XW>eJg8BcqD|)nG?mCT8e*if(OSKyq^L%&D@v09`QMYU?zZG(Ix2!pha+=ytsSpiTv0{AU6tCY8+dt2ig@f!&4>mXjB>-^`XjdUPzm
to2W7kz>Kj`d_*ZnPw->*laPCXf!dGsHf&bO6c)SX!aErutg7$+A4!P9AWVc5f$i$z;zu7I-ewl77ZuPf`c|B73KTdN8@<#w#r7$eP{4e?}Ww8<40_l9N6I+
R}92^2PO=g#r}W`6P*0=T9+x(Br?FG%OhH)3t*}ffg&-c%%|hB0jnDhT?Ev*NhiG{;kA2IB3L8U7mf)x2GDUd0;O9;^56-mUfA!Qij91CoGxs$_`|m)2wV2u
<08qwd@Mg^!m|&RA|j!;6%amN>4Ub)Wsh&MHoCFwOg+>fz7#CI(<OQY(@zcL1Bf2lJPa9r?ej&%;tQGUuPR5wq})x95^Bd%T2C!QSW*}Edz&l%3tcq8m3HwG
N)Q8HsXtYpgm?PkIsNTYA@$dkS<tezp&&5tN6_7oyEC1UX)vMo6;Nj@T6!FS8yZ}S6l}(jesK`4G=;BjSK$g5u;BBc#Fpk}xF6u9Wsba`C`&t0X{V5UFhcTI
BqF%yYe_p2^hnbHB4=E0h+bqOjY*6x_f$gGB{y1VRK;fbV}`KO^mmKL;&9Om&S9%nVeDh=-wP9Yy{0^GLty9@!7kcC%O^7n(o4$KZ>tYF+UnFC-`!oDeV#Dh
A=n{Hmf<{S)stG98Y*IP5Gq8%6DL*ygLt_!qB;$OvXbSJ<T^n06mXa7yIe-{pYy<Y*R}JJ5D?&jpo^kk23S5`lW^tX%N2;F_yfDI!P+LyZi-_0dZVlvR0Q}4
g^B64KI9AcQVy8x29|wS2TRqXY}>DY6X5HI=4mt*aYC_CKQOw`K(-;|&&|u@>N4x&lI#j-{a0JRk(^-Q)Pz)fylZit@uSypL8zhpDJPS^HdK>~HEy@P;)qEE
P0J{c2-zPtv9yW1$S2nuL{Tn#dMBJvzssl@Fb!?lw-Et4vAH*2hB)8_SDVBz-1ptJaU87Fh{!Z@3&s0}vB03gaG(L3njO{Q1XnhIafb@?I$rejOf(PVhf0rU
6QmJzPVn}T$rW8a^2>NF;ZztRw0>WjBh;v#G0FnZes>CKev7ld{-kIL7Y5~|kz@`E+BxzgmvJJ~E-AF`RN`Wo8>L<-V#B)Qt397Fjb>k8wDg%peE#^2{76Tg
_h|wVNCk!WP79{3!ZSS_>$(q}|1dzPpKfTUYHDxMdL+l0-BhnGG*Nh6_a&v!g2)sSNb(^Yg7kjsQ9_LqHQyvd)6u!u2E<7R%-j8?RQE5o;*+pf!flC(y5snD
`5&5!*u9#SAzvXHAVsK^=}w}`$N>oYI@o_>@z9lu#5;ReJ(Eo9&ZijpQb3hOLz&}bA5hW&{L(+FPFZ0TO%x~y+lgV#YnriSllf`wZ^bU;KN1nUA_`=~S!?^)
aPIUI*gSkUIY6uKUOvg?&tEH!ti8w1ZO=t2o`0{^zdTY5BbE}ACqqap5&I>W4IUHxEJ2r^4nJlVp}!WE!|2aa-Sp^gp3Csca+fHw(?;7ISviB{mV<dIA+>4`
r@E!3X_u1$T@@v61!(~Uf5vyhElpWxrNRdw9w@Swlea<ue@}CzBq_$4q7IUo$<>k&&kU*Q#zw_tBuKOT-k{fE?r0fdTe4~tJI6(Ycb70E)()BR7}CV6)BQLY
`sNd^`_o3^cNFGaot8IZy-GJ5!t<P-k2K9cGeP@e?uRcRlbWg(>oC@@9X4}VK|vo)C6yZ#8cXG@9tzT4v-_F9g}m;&Eip-ZV2mK>lc*sUl~6~xCcDaM=FEM6
V??Z(7~8EOk_F~|liT1@qwfm3I|SUoVX_hQZXi!Q81kC{0mU>}vb|xsp;gYTlPr8ij^?~D83f#>G3mkF?{NsN#ZL%trY?oh2M(eW`LDqC4vm{3jM-?{r7moL
-p?VG1@EC#-jp*)KTQdR-@HLUlf5YqW1h>ZpfhZ39u@e>Od<)~2g7{;j9&YSqzIehfES1!b2UtRQvINf^m_-S^8LE$yxtb+GI^rd&j3Inz9bu}J+kUsq3!H@
MAm=Y9?ubVbeQ<f*cB^hAwAX=m&ZudB=TBBwqEx`t%;GkA*Y&bV{hy(6r>~4Vx)FoyDuhHSVM?a9x;zlqNdw#-ry!&XWQ#EsUv|znbp$vnyMs0?2qY|U4-=?
4uI2M(|Xbu)CzKb_M1LIy4%~o(ecLIoT!`5xiZh39*$3bpeCVAWfC-C)FW7%EaW-45n3`lb3Ibp#xYN&e7q|5w`fm<yypPM=*^6m70i1AHfjLWNm4S<FN%sz
wD*zb(JZv1UAtPU%I$TC*XXrMJ-w^8)YwNA?59+XWH2-<W7xxd@*7uah;~B@0Th@)@kgygbKe*y^4%$|;Q0vLl^Tm54u^x9w!h)$Admw|jH>ewOfpp|tz}{~
l{<Ua$T!%MHdxrK`jp5hf&X}69;j(eevE{O{{V`P9R0TiPC~=qu5q01X7{%y_3CGRg+gqERuPT|;!^%IYL5X5u)?xQbd3wpu8Jyrh;cf3ED?{X>2sJ62=d;C
fr|Tu_^eGj_za!sJ~`G{4zDEvl3ki;woynQJ3vfQAzW+|O>|{Y6lQEoU}Q9OKXka{9&;SLL!9O)onxS3m={0qvjL=17L28$u16CzPuNeLF)~=e`c8zr^g722
4#@*CX~IwndIyW}2c<vHY0#75xQTf8Hc4P~0+~|NrwqhgcU~YDG$WhzS3J{BnH~e~lbDK<?7i&sK7@&1Jr4`qH%ikXpKDSL?JW7EhpDqE9V-2xo8m}n+w0Mq
&E*kkA%Y#JxROd&+<AM^h{8V_$?&`RWKbv%Fsvj<%}JS38e3(w;~RvJ>wt6*qMT8-x8Kxzc^CmUq?r;<Nbp=@KI%J@TJ^IZ!F&6xDcs(|8JzOHzF`(vq?4V0
s@WU?pym?tSbWPv{J4Zdh-`8vno4W@nO>!a#J!&v?9Ah5M`_C%rgB&Z$0D|xkmR;|?ukpsj%Rr^^O5U-Scq7;P<7LF{y3&dAmFm?X&h-y(}0&aP+ilyt>QRi
&+QLpx2Xcj#$%ULIR9zDMw=**3wOe)MLL!}Z2S2t4b;O&vTxTxf~HP4sWBqAf*7V+y-_L!fD}?6JBqwL1p|w5dQ%;GJhMJ~S%ty4o^mO5*jr4Z?uS;J8I~mi
u2XT@a^fYApA=u0P~X8)`BnBp1`fhbmKva8x36)sTKbY*w+HVgL#Hl%-QaL(dG5_(u#9B{XfC|JcA>)#u-1no+=7IgKsN@MrwNE9tV~)xHqO_d7^lkdHYz1J
hH0~@_9m>S)Lc<tg_Q1rf|b|lez?94Y(&@AoD-eVi^s7$fNz>;4P0Yap4=RhRu|2Q8LAwas;#^UiToholSCsT5F&mmwDwW86f2Q31JR;vosXhX<`V{NrVSYV
(i-^0>A1uOpD>;;|7Zftt36iJCL=Zqox&ZRB2@pKI#+yhjgO)TF1X%guR$&LBwEYYF3U*g)2*-@AB2s*35F1c5mJX%FbO}owruIt3F%rVAg$ZJ535Uiw+xTX
y6|V5#yn6*O$Q?htOnqvt9$JEO8XTy=`Y%zRH-)4e$Y9LYZYB*9fgug@MR7lVD~S1AtFWj#D`!-)4tbk>OGT1^v)|3c#2P8V^;<BiC);-k!6Og)jUUIRm`75
mGD8IQfN#OzRAY-xqyQOsoJ!MaYc@zeo=4Yh^PiCw5CmTQGMfz+aNR39qwJdoh(Cv?|6YqIUU^PGTr)Y9G(R7*#V?+Bt;EI1`jt-XsMZq3K!FI3G`os%<H26
=pR*D_?k-8B_UQ%@J;h0dBC3mX(`=!bc%z52;I#j>hxMv`|2A9g!1*@fj0ezGai9@gXX1p1*~XIJ>bAH40rnLRKJaF$vk7jGdZzTuX|pOzy!l;hQ-uG3j)|e
apMa>n30K=tI6{+HL*|GXhyV^{_G5$z~gt9iY1v4&Loc^uf?ew+`Walve$|b))U<JPJ-g5s}KAR{2pjeGf+U4KPp#%3*<+c;A;tiR?ND|D`Qx~0~8w^%(8V&
O2-6=whJ$6!FaaXH)IVRzk@ibokS+>56N01@hM%7>fun6I@WgXuymZSWKau5)fYI>9Lw)RuNvwD)}(_B76<h2hY~yVN8IU={?)TqMc{l2)wa6i>_d|W8QEmv
kfn{8A=1r{+Vv-vsbv7<(9}Xg`Up(uTe{rL*qTm!qPsiEoJG$-S`Hp^e*X@UXbZ&9g4l8^c0VGjWE>acX;;Z75imgHOBZTj(v;YgpZZQ-dXdpS`fUW1cOW<7
{5^!=YdP_G87Z*KXu}4!9S~rgBc9n}%ez+;&obLIJgHzs=OZwiVp{{6X*JYnVq{9GZpVc;jni60d--MmEW{8r!k)2H2#!uLV>r+X)eK}ZJ_I>M=d7%ic|?q_
L~a$pMp=)VNqk7vYS-C6MYDi!g-Ld{b$va-j1v|VX9nCD3s*q=AoKE$6}m{vBY3Bt`@A@y%4aS8Q!sTYsebj!g_zV!*qoX7GIx5u!kSHJ*(E1=UI(#SG)TC+
8CjDWS2y*8jUq?lo|k6~@*%?$u`W%*MVvL$u?g|uO<`gY%5A*vLsy*-I+qCiYt<5HbwKK!j}$gCVxeuew?t^yX<@6Ino!9zG(iJCl~v3%d{#}uj`hbrD#22F
p!OuQ)NOfZV&?f5CtW$KEwXv*!u{y)_z0^To_(-->qzkVZ6ldu`}Dx?UGCtLsF>^SAoUHzd#Bjn+p-seu7`P3lrG*LNtGJN33;YQSph78`n6Ab<3J2_<}Cwx
ik8Z@bo)o%^5i)vNUKAM#MGrI{izt$?rBrD$dK{Zryl|BRm`GZI)8CQ+=qil^OJSSV{r;I_E#xp2&vJAdfhQrqO77hNZ@^A$WBs?SM~8a-=-Yq(+B{k$Fg8`
T0zp63Zi$TDu%(-X+JLRQ1PKeV2z>c(|?Lj2^^iXI1$VI(X!PseYgeWrdU|xUH9zKNe<PBNwUHf#rRh#8VFOiTwriud1jCRE)qo1V_r(ugTcjP<?M!6b+r%I
fxg3CO;?W6%|=G-M;rt6l&*euS9%063;g*iXhhWvGsl4Ca^guO0*49PtGB?U){&sbi@J#ZgkxW<!kPo0*|^hTc2cxKs+2c9d8TL_;Amu@omDwS(e_@@a{c_S
PBDsROkcF3Rb|ud-5<;bkV9_@{OrINDuE~osf7kdqG3sfdWu6*o>-Rf1q#V0oI5DuTkeakFEx>r`Zr_&@2g6^H+jN{F>W+7Z@-$-s5bHJz6tX5d#r-<;z40T
xHn6}wy#hl3JC`~3F<q!@_C>`TD(Gsk$2_zAJK?+#nbWe$EilXN~K@!s}9l_?3gb(s15u|SM4Rdg-Nlt5^N=SR4I25Y(FvjuI}*$m9@evV}U3(I)akLLf}E4
I#NhvZq44Y<<%0c5))4xl#I1ZPT5?*n=(kojc*l&(+Iy@Rb?TPP8lu=EwL*NL{DBmIu{n?r=uomACh$>E*YW!`WE*=8ng4UA3I&!gam2J^Kk-lzO@)ckJ$E+
84^sX2)M^|3e?2+Gz!sEUs(zLS}G2St*@GKhSemzI2}18<>_F`*}OhJahl30LWO{iQTvu8+s*3Ok0SomAr*_AI|NNGF-97sD1I~*l(}h{1kG3RmlDTgo+cw^
`pjrC7?1oUf@?b#q;BklZ0Lf}*I{ZfffW5u(oQOJeZe*$FX46O1~WT|DrwuOzqsfd{pZtc!U>+atp&-K>ziP5od;KIXd3<O=4UT#J?CB(TrRCRy1us^uBbiN
WC)Xq2UeCsL3+qaUb9{U2q&b~-U_u^FF+dS$W<yJFy7EaaKw)nO^TE_M2gyGUR_)sEk9>LU-+XF@v~DJ^>$(gjlJl4&rl}YQ_>aqtSMFDtM-=-FfN{ge`(_g
Z{FBiuEpF!!wq9xJEn7|WS9-W7ooMrq%b%422)_3&PDhX_Q$0}n&&=OO%&1HeaAwCVl8+oN4_<0)8Cy=I95$w13IiO8#;Lo9t)w|rd@PyeXj)1*8Ue2i9|~G
Jt$7wdYuQfFj5^R8hw|lV~vheB?SI_X~N2U?Yafc5X?4vs_=`KAl{FJ_28|v>3iB3PQT5ai;94g=ve!w=G?~89$s9qR}*uf%{6UD*v9`ZX=@ug(-}xB3Dy1C
Xlz4ERQptM6P1n5J^7qV{%!l*`xAI2!7XKb*`PC=+qvWX4hGOS5uB}^f0#2g3{#Gg=*e3T##g=}2m0~R?G<e=!=hDz*7}aJ$dY1I4p*!Wee6l6s}mji0asK@
s7_JMG2j#jdd8mw+T)R_K6y0JT4`n6?&?5{r9FAugQSUG#O6(`n*OyC;<n-PPqxu03T8ZSw2n1V8?oGG7;2J_2=L>n{i;NK9F6Yv3j>PVcp`<%A(V^><l>Jk
A2a4xIFfQPsa{^P<^MMX&x+s4AJ<G`v=9M3|9D`V5Z43ox_zu;cbodiumV-f4*0SkqFg+i%=?bJ&pQ9}Xkt6o#$hd0vP;I=Gc;~U9M5Gaq2xlOa$WZ$RF?27
#TB#^_RqCc?Ok(RA9IJepoJ7K_6eLFu+n2GwY_CQ(TYAhH>!2*{I87x__)}hC$7pFT)k&7jLtZs2*)ssq$slsdzfbL0JkGAhliDaJhCcJb!40@tfaK0*ZL9`
Y@$E{fdSGi?MMTuH?OjnvABWQiClK`Zv8H51KfIdwYx3JlG{YxzQVKD4t=vaZK}Wxxem>Ed^Bb-kJ3mjoUDXu<g?sBr}z-m>KjKDLDKT%i&h1rZM)(peNTly
qV@Kgc8IR@xxe=ojo^0?g}{^4cp-gN@D*TYjZB%g%~g~6DqcA6SEm>>tNKLbnNJzXWUxj*mK(9{odyWf_Q9u=oTzf*z(f7rGlcJCMbgG#7{OEsjY7anmV|8I
%=T}R`A%x^&0Q0}<p|(;D+~O>O0GaQU?f4`y%i(JpA&ybkN2Z?qfuo4Gzj2WtFm1i3KEc4O8a4ELR$#&cNs8#mH(}J5D5&c+FEOe=+M1gC(qbaCh$x-+~iw!
3Gg%HS$}IRq>*P@TKR+ng}3T(?3=|ddL%h+=)jabQp*@piWFKMEPY0Q1~LisP&K#f<}pxueW=qGV$hu}!X%xx<<_zSL*C`i<VE~#c~3-sb-uB%*DK*`oBVvn
+URH!LRymq<Qq}Q5_Y3B0<wMKlx94VYQ*zZF)+~1K8Xr)C}j`JP-S(R@WV4&3ji>Xw(C`S@k`>u{(1UrkVl!H;y;bwc!7GR%bTO6Y6fD(Nl5v4oXg1wMXf@z
r@fN?Co`F$NegHxCcBsZSdC&`fTIEyittA^f-?~3SPe}Jjg3i}I*C0x^KlI2>nx>C!`#V(#pQaAWR1uufC7=GZO5;FPpLm%U2Iu{q<^L3!_n&M>SqVKG@Iye
EvH7P%Df1O#3Q=sli<q%KkX{<p6rbPYe*!W#v4WrA-|;!5i4WE4=r?F=NHwL-%>xduvQbXRl}xmx5SV7O>ek>0g<5khi0JV+>RYB@8h6b2kq{Kw9&H4ex~DH
*F=_-vo53AXok|or@Cj=+BL#VmfyWEDYi`Tb>5T7rS6D-k8cEdFempCG!zdiyAm*8<t~V?r6BUP_-uUYIffoq0O{2LT>x_lb0*^|-TzQjol+-;mSvI$04@R#
Gq7tb7dfKe5|8d(a3lgi`0|*n3Z9%OzOm`Ff)VJgw(Zp~dt`ew!c$cE@gQ2jJEi6GMzqW=nVgH(13^c{512>sTx+&ZPZYOaTT*W}<_OI(u)u+oVsD%0J5;H!
L%&=IAMAk>BNcCA4l|jV&(QyewO)sUbmyDIcciNGALW?dzuYT%5?&-G#K3H5NZIHfp)n)G2aphd-h;2euao|EKocgx^D`ha+K=gf#!*HK6FuP<9)gX$;QUh*
Z9{X93woc}YxDHNcQLr0srX~}c9Jl~!ul0=8D(t>-cV1}Dv$WyePwUab|exR3H=OozjW%0CLfoSBk|WTmy9BAli4s_%TNfR6uwnWc-WH0&Z_lj8q_C;MvRa<
^?y6dbv<%w7<I5;*%IIG?n_V`53^s4++)tns~*L___|d&KH|4iv{BQ_NE%3k+}G_gO(yC!nq5;Fcyb7XUgiNZb^}NCQBa5%N^f;gs|O;fe==PCmPA9Ft8pl=
V}58Y(Ffh~xK6_R2R<8jx$&{k4Qc%y0<Cv_iu7oF#mxzQs#=sm_!~k6x6eU|uc}_cT3!OOlrVE$xy%@c>D1Z3MUn1mQJuxm2s3Pb3j~W2+H;ETux{IK+wl8<
5mt4pzvoRktgO>AG12SV6PY`P7v$L=z@_7DlF13!jWX;G9Ml#Q?}7G>%Ac*HlA9}#D;C0Ri$#C<B#b^h@~W0I*4Bo{e_=V18<UQm_lNjvLw^bnJPJ3Mz3p?a
w`&JGdqZL)(w?(nK-z}1<n}Zu@Lxp(Xc!q2fdO}go&`vG*Ok!_by4!B59=$;<#s2EnP^^QI*M*oEZlRmAiA*!fR#Nyjn!=%r#t|sPim(jC~efQxm5Ry@whrj
3RR@(AfBNTd=N;-r+C80Q{e=Qt7ECN1jeH?0Qt*8KxDowf!|g34e_$U36G-~&5fk-DdL+@)m%Oj1D|!J3u|a3bi!>;0;m$_DmN<Ji;OmJ%UD~*$)oIfZC6#K
uEOmv%^ce-R}@<V&&725%ay$LBC<nrF9I*k2ryReczc*pKK@_+nDSv+A>&|41;L3^+su=ukr0+ZA*C~16?0jI-*S~I^gEJo>^;U@B|ot$Hnj%}|5sQ+l$j&R
tP1S9<czWV4U5C&5h!WF*<UjAKHpUBq60v^ip)lJ_7Xt|UA?)&d6M0@+?zVq>GSCCxo*3J43?J8nRmS}kUAOAW1>D~GXfrqgkVEG2WupRGfqP;;CfxAr4-M4
ObvK5O{mD)W#|3zLH^(#O6a(28K<xk8VP*!rHT=B=rrw>i*alrz&Z_M1;2apMsR0pnL}|N)a6xxf9E9K-V}!ili~P?E(V$;Do|QK^>f~ovv8**s`zI`pM9v1
C!4TLoKs$+6^X1ryP<bZug$u*Y}B;buzXI9bRkAT5gnRIAP(;!IvB`$F4BMZbp`Pk5ULR!d^SY1YsyH5bz)ojE<e^`VaY`&E?Lx~4u!g|n$jF&5&faljnM=Y
+SS2c?o%tV@}OFlBG!`bJ3eM=NmhSbz~QSjEiWT1YX-u=m|)0$Q0=@fUQICjdRqWlMZ7uz-C2AaW<GFr9bgobFWGb>6b9IO)rsIPF-icVUEdM#@!*9Qq-c*a
?K(4^KZ-<!vi(cpPFA>C<Yn5!YAz)*LYII#5KzLTaY(g_fC0E8g9p^V>TF2p$_98vz^q4;T&#K_Z@+OgLM+0_yW=?NQf#A4CJS#d(Rx}v9|WI+B(iTOHfatu
Ie>n57t~iBk6!!mg7z<Z63F|<toDhhNxDNK>mAft0;6<WY34+w71FV=(Pt=Mhx(REgO<E?hxlsXjW<);3$`rZ9Kp64AhBzjU&D8{B&wChpZj?j3E{h^9>JDR
iu~&Q9${@uPHeikYnEq`c~xbaXmC;a27<~aE1S^&%_5xsE9BC$l6SX4BewnrY^LU2BZ3vNpElwuS@+lO?Aa)$f~B{U%ikj=Aa}#z87xUnj90d?Fi{Q?P*zL6
nld&D<hp5m+qX#qa?YWnmGPYczW9>EB+NjzBsI1_w|l^q8p3W$F5n)gbHn&xop99`L8~7jDE&+MkVH|A6#~{9y||CY*uiQxHqj(wWS`{Y!^=|Ec1k+15S2*n
K4*kRF+TMZ(YGQ_3n6N26kbdT<Xry$f#E`jsob!?2S@TZ{U+{1QTYX|*2E6|Yj`_^aTk=inlYT8tE|`wn}(#G%3_=(Pi}m0&UYJl!@c(WIXHXv<8c2;C;xHo
`ZaAzBUmK>F7Kw4_RKGml8OquF3eP-${j$-4xoAWOx;vaUiEf!`<ApM*FLulQhX>s4CdPenl)L_R8{$&B@_#<rQI>~a>Zy3PEF>yC@k59c!z9y^gqF^w?nik
KxC;g1&FBk#&#<>(UuOx!2MNTud$L^(fSC~8m7KvYU1A&kFPS?z-Y(?H!(mQND18Hm!&|RA*|}DQe2^I7PV0N+MNJTPO+&$3`xXy8Iqcccj(RCXNl4Yw{xi?
ervq<d;Wv+O7i`O#q^QbV4V~PS2klDw_w_eajMv<a{>ghEm+n~AS?nD|HGf2>p&0^D{(i%<9Jq@0PU`ITAuu{K<BlH6h?L~XRj_e+Gj`3UEZMN#&Vpv(%IDd
460)$hv!G7N6(SYR%$If!qv(*yISBXB#>rak;Fk~rdok-+QnWz%rUB`pIf)2=i>ulwr_z(Vbfj4iTrlXS~3ca91eeTN<P0@&qpR|SoP>6MDu5IPq3F3i$WXc
+)CXTMqYSfPjHLp_V~;(aU5W^2Rc3L=?UwY^FtL~j==yA`~?bTPcy$s!WFSS?F4D;oV39FT<6M|xB<u0jtd`q2I9WrmjWkwuX?wh0}RwY<mybDb`H{Qlo@3A
EzekKqk`7mG;jTrG3OZQQ*_VRxu`9*hwK36%wd7Y1TB^FD>{RU(4U1+m+-Dd-l_dVdH>mQQEuZ+>Gw=)Q{BxJj+Lv-^vyD6KC+x^aI(Xx7IM3e19Fw>>0=Lf
EwU=+gis%+an;WBPNQJ7m8$anVj(lAhR#cuRcJjkr~047rX0n<@zkdE7t3jzRE$uZWDU;B43$MriOO6*B1l50CS@@>Aw`c7t(Igkg2q;nJOn*Lg!%wst}3$a
bmz=W5Nz%jD>VHotM$3E`k(DHN|1TOH24zNaz$IT+?}Z!yZ5D7a^U|0!)LqJ3UP6E_vv3gJxnXsD^G>@#irKP=_?<k@^(qdjT-VVy^Li~oZ~MB@`;EJ%Jz{r
Z>5=S;E~7$C9$V2flQ+6F)GoW=4CTGqg+NYbiu68%VeCpKI)OpHGX1sq4$)dX8E_)mVJDN2Y;a;vh8^05Nx9=4?fw%au75pkEKU8=O+MKl|YhZOsaX&zX`UG
Z7Ai<P0<Y~HjKd9ikfH`cB1(?x_doE{U&H$pda4i(nG81yfJ@e4{DmFNBrnvrfR0s&)MU#AqRLn;u>C;gcgdAN6S7Fuw|sOJ~H-uY*1|c<eGiSuOuokvUSOJ
MP|`HJ7G@wi8Q(EK{qo6hXB;e7gRH{_?n>boX*4STVy7Szcw;)F9BRC<Evpw`!D@OUJ~&5k|r5I{VaICwe4n$hE8q$BR(Wf-7}nBKj`-5j!{&cWd()wtVQ@s
mH&BoHwak;N_9ZBne#^!k0`5pYV67t+6Z!ED2$QV`CC?cYR|t1HBuT{Q$S8N2(I7v%UU$=Cty>Rq{pJr5zy*fdXINp*B<R-q^PAjs-=^5^r*$!z~zCrVZ%|e
K#+2qWv*bz;?q%u;hxXhLN)!zutyZ|K18fkXm$Ns(aR@u8=#htX}t8hWjf!bvB<6u_)f5H(=^U3i^hlh6RMZPnvCq4#5`hd$!wf;x?A{t3?hIXXCUw4{7uXt
t5%)S0vayUfKqbKptgL?z{%Z8KP#k*4N(TvM<klkfH<i5G>jTp)iXV359r{>@v?;RK9vNhJZhcjU~Sj~&bED3O5cPv=HI5f?~wQP2mlQsD582$uyJY~-8(F6
z&Uk0S6r9q0C80DhY_)B8zG))yGKJ+eMQv$%1ntUO=R4)VDX$)rS^X*b^=ljr+j+&#3vp<e{;pRYz~)6EHeAT?CgN2{e$ld^R9Ks@%J=vMPXjA@b;;+DL9no
cwnzPOcc3G@n``hUrCs@M6iNsEtLtXiOsy!mZl2S)r{3WT#uV}Ylz@(YbX^yxBaJIEsb3ZSR3R{uceA>4ZsiOuCexVKa#m`p9Wh2j|f7U!S5DT1})o3V9v*r
|2s<B>L|T&!(9Fys!1xPw>2sF%pQTyAN(+ayG;}og2=gJzENjo8*W3;kD>|oFNkJRb&-1NF#IZyVqDp7)4+_nT~@(LhIZ0JdM>2tCxBOtsMMz!9HZ?-BY6&E
#Tvi<ZA$GNYX1vRFE57k#6}H4Xea-jxY7r;_9lRNy90=jq=N)8k|T{MJZ&<UHtF1Uk%`rU*2CiTYV$b&b0g7Og>{=!cj#v}O$9G{1?P;zDOY9&`BN(wdh8X7
Y<@56Xvj$vEHM#cojJpqipA&#kJ|ap`qgE3?z5#tR_F>Ynr>dQvlYh4QLfXj90S9$!ZFJ+9Ail@t|AGu$yxxhIBOJm{*}!H0QeP;@v<2~q}r-C$g&`*<o*=i
lBd9T4R~;R?Q8b$9jdUlK5DIGaZ~)7a-I>3_MOS3udHOH)<e#ZeXbaFMCei#OzzYrTopE>t!1B!zbPyEu}N+mWr-*388c~g3)QYG&72<5?~Y3@3b5aSL9poP
<UY}G0K!hkDFl`^%`^ZMlG}V_7;J=WhbeZnrFN;9Kton4s6`{5A?dIV-=#X)fT5z;bzMSj0-y;af!sPnEN+GoOZkS>p+;+xTqQrEvm+==F8sj_YX|jvoK|-D
c>I%*ZqIUvz65+=UDnR@oT){=*K#;-Ry_cjs4r7WV%t&iU$<*$oyT9fHnJ+G-`kX|`dz=awv|D{JQ2nTzST2`QSv?bVfq@Ml-b1cE;FDQ)47T}L>EO;>pdN!
C9|SO_ecor{nOxaTTN%i+^6}#a@9+?D9z~+_xWfIz0dTTi=d80g0lg^Sj$#GGLJvox!^!U?J~}%0s=qm-mKVr^sYv7(TJBJCivV0Bi^2OWIRV*=PmNKcGYU}
gQ^2yhV}1b-v6>mh1O_d>Xz&<gRoG(P+c0ONeJe#x1-7!e*1|XVD^v|P&Z^%MenbG1<W+*#$W~UK~sE6xuCvW1E8u-O<T@|<mK4K9i^y-QaA1O-*eQMr5T0Z
A)a(T5|K|Q4dTjaXR1nb1(y$c@Y14NElw^)r8oV+X_<ZSMFz7*VtdQE7~Q0v?X?L!uNXOrNh_RBTeCQ<1cE;kk_1<Vvk7Ru6^bz1A8PF%8x0%@3C?<-;B3_W
N=%386^?hiiw&LuwMPEj+|Kuu)IFe6z_7s(rrPGO+PlC!mgsM5wDoOqqGfk6vbV^#LT{-CZ&JY|E){Vlh(l(50a{!mc<$3n74+LFK^AdmExJZh^GV!TT^v1C
h#EH<xqgMk$Ek9}9M?l3Z8C1P9qe#IHdq47WvkA5jCAiywh5=iGm{|^uhK^R5CviD6MUaVmpE_?Tk;{n!{9L5;r&V?FJlLeBr9{jt(=b|%}I*U<5A@z;?rPZ
^Z~(<Y85O?rPm<HCRq}mg`47UB|g{7rro9W_8^n19dY|0(lfJ8_o4HM{L_zX0B!_x)S`Vrj0Sh(y_UO?S%{hu(o)z9i>7#C;vFP2NjkhIi}s1+z?m(@zw}=b
9fo9zA5=U5pSQ3kUk%>4m{mV4O*{1)824IA*{mw-{ow)kDTjodTa)QjhI<2E_S}0R9Z0JLV0OGL9g{6_S^tYng`E^=?z&PQYX$xk=_~qU&sr)dDJbe73Z+oC
A^=0Qp%3<+bhtb6#&WNlk0>d9R$Q$R_9BWq*{_LDZi*XBBajPW2@!!LVXJ}{-UpUf1|w-#-5#6NiTetC^l^Q%@3Q}OBr{mYJZ7?o(~DBM$I(qV6>2hu<jg5)
c>C4nLoxt*m6ylpvIx;1FiDD_iASGvC~Y>qphwZqtOOp?1{z?5<CnPW7Ex^pYRX(JDJ`T5F}bd4_>q0o655MGl!sr@DG#?_cvTuJYN;bbvK|0I@!1LUiph}e
xd&b>#-+0gF?;*;|5=y>et1tw)2S|2sV6%!f`qc)_I-C)g{|&YRqu(0^}=$c)_555C)uAZJ>jjq=Kbl$m7-6(2ddL#Rkw>W^k-XRv*dghKt|L}aq7~NFp9(=
2Pwepu|xsf5v)VDA8z@eXfu49yC@yr%=uPmG60ge&$xTG=<0r~im!2piEk(V!BrDB?y?O75o)<1P(K%AW~dKG@9SP!M*C_H6JBJy%DTPP_{39o<){^2^4C)P
D3q}OdrFK&S<2%K?CN__fP*08!dsS?x;bnb%S<>qAf{npRE*WTI$@9IEgLQdGZ`dsGLjVm9IT#3g+Dc`cDgztO;ngCcR=p1$ijFxd`^2b{e|)#<fry(3n>WN
`Pm0s=2k>!u+6fZ6=};O@!^TInqX)0ho2QLEG?h8ZRV-3E8a8ZcBtlOP9_L4nix{nPKj_A-9h5XU}qpcdy*hlha-MB(Vlr3Af&8x`m>*&K8(8}i9egQ@2bA{
E0<F-u>H2~Lj<ugwQS*a`Wv%JitCMF>%Ha|WQQNGBy26W2oauQC<&TQAbHyc6mXIlyhzW4i%qx9(t1d|3%3$c!hM-3jyeBGL`DI05st}kg^gPhe+Ox7A!IY3
wJIRdzo<904IifYcN#Q8Yr1KzJ@9r-a|U<0`|X$#&_zeD(E*9<Za)5W%>Mg+nXMPg#%R9V&ycT};+QRk@y5_^dBRUGWyb-=%O6tW?Kh5CyQ5e*P}nWX<2XsV
95Ck}66wS?xRk3p6`x{J<47RjLft-pUo*(VRAm6--9BNFX`srmq=}~KHco8Hu@L$0oke)CMt{CK%_ykPQ*v__ZCReYhiD4HL3{!V=Ltl2g$yu9bpu}WKDdP*
Ld0GzeFqSM^|=4Fs6)wr^IekM90^chxqKZm=7m**3gDprQ~*n9t1zC?Hp9z>fj7@CRO;wY6*}7<htwJWFU)Wy*8CMeB6J--Ety%4lELoSc02zZO~qL_4A2O5
>2#y9k@XOtAd!7b9&k^;wOM+~<_4!AK0-SJny`xb&G~A#QU?TM$u&=})2y0n+}||f+hFB*FWH$_A^P~6GotRX)470X-*SAz%fCY@o*A(I-zRCw17zws$qnTi
4_z>yV~sErIK-({C+HFIB3ljbt%=T|Kc!V@&=!UJbZuYde_*j#I#%4`i!%@bNB7##;hY7~zqV%DpR1IywAyeP{L1g@P{(KqEoTckpT%pk=wkwE6o`ZRa{aPg
<}-nd9hPD%os|zvlgA3hOox?UEgF3$UowW2!DNAnoBw>v8+1Pjf(mB-wv#)f)|D2rgliQ#*En%?1W>EOOd}YCiGuPf5t6l6ieOYMKHe}GHe$oSgdL|7l`4Y{
Q5PjjjVNh-628)=FQqQvEi^LG4&OQbrVv5AB}kDpqQg^z_?zI^Ox53k*%BI)0hV(DC+!CTUP68$A}p6uPBDiq$lxR0?%x|!86YMfgp+ur_hJLINQ9nX%Niyq
r4hxo?L7;TvOwajP6m!Us~aP~f#B^AydCjlKA-9n!U+Fs*(A_+^z!HeuQ#hpQF<C3X?o7kH*`x!m{5@~hAfTB;9|LyH~iuWf#`U`In7}8E&G(9#jEkEEOtf?
Q6sW}PaMQMK1AkTLV$*jTV|_M`x9Lmh<V9TckJwHY?^Ao5g<UsQ$M58K4=1dI5eyb+KWpB*0%mFYu+uoTTJ6x#ztJT)kNva%`kP2E`edZ-)5C^X@_-U_6z|s
**7$m99eLVkU+#oFa(M7@U8>4gTOi2D2Zx~LR{F)(^k)7Y_gf0w=Q*6-3^gO>^6JD#OOz;XlZ{JQo|<TgyGd!tDZ3FcAAyG83Q!<VcNAKC&>c4rr&GmaLs@T
!@}B+&Ss^o3hD?AGpS9HG?yZnOD}{{edF!_c(R;NJvftKL4yiB#n^N652T<ggj1?pr1t?}$fF_E68$x?ehLw+&lM9er>Uga3FO9axB#OxA8ChKttJ<VtnN5~
g<lQq`;}<^8bhQIkqLq(t?@VF=stz7g>#tF-y)5H<!~NY)RAFVILf7q_+3p5vcr-_iXsUwWybJ)Yv_ULsQq6z0Xm8wV;(uxKd8$7W@XA#WF^58Ciq4d!>)BU
kcTvTCO8DHPi3p{n03+PMR~kiETHOB?xka?3d8H>P7_4~<o8<xS2KebF7zLPdl!`2bPPjpTB@ha?&O@u2(&ZGs?&m&JnD@Gj{Cm5c^?feCWjb9nbgDAS2YG;
#9PL3o}6{p?}Jq6&dA+pfv(YNJ<7}9n6R3@DTCARuknKFag3M>f<zibLNLIY;3Jz6*%-I1lQvH@`$)0>sU=lczM{LOqwv0FgHw=9!KrHNcxM{iNCxrk>a;3N
rE6NxOhkdZ$Xqg~p7Rd9{#rsswRXaAF{y&$+v81`+bIU9@rV=+iC-wOg5W~8IdfV_D!bJafwm!ZfRJz2Dkn1g+S$u}BDf8CuBbFXV(A$N0kzLvX&?afqE+To
6V;pAR>X__S<s679W`xWr22VG^}!4K*4Qla?Z7%Qc~4}<le?#+R7dLRJ?{d`wdBN|)h+pc339>(I|)52Ur(Lp0THj%c+80tU@?ytMXcBSM>iFdo%{#5Y2mOF
01H+zNM8c|(+aMH1;0>znsU{;gfkg4#g8h#`(e)5bR^AGEKllvDLY1KL_YZqS4delhMU?$IyBfdrP0!cNh2AVIpXU#FTDe1x4*Ig4s0OYl}iQq1#cNb6u3x!
RrBN^%L<?epbP!jOdSAB5+*<aDB<p^{%n%A0j7apqg5!)`<S^pY46O2OC-{ULOUgN;4J>p+$C0II%V*IKO1q~5>>gF=*i%}2QVf**1Px;mG67WESTOd1U~~4
VL}w!&0+*p#0d<{*A6Tdqh70x(H7)(u_0lybO(lLpLQS&$Nw8pDq95puqCfDf7LURB%^?%9wZX3!0j+%ciiPPx*Z*z(^h<9*u`6_MO3)DV1}z?b(V=5;7RNC
TT8qv?_nCQZ*1?<+~Ycd<Tt}~$_Tp{B0+0yBrG@I<dfsz$+mG#^rt=)s6d2lw5{fZ|M`&Kc5aiR!<qAm$<jdsuA5kU_D%5c2mFm4ownn!H{bCcY^lLND!!ly
7#k$A1>?pggQQ?qu|6I+v@@`<1xc3#17Z}Ygo_%=#s$~$+bGZ-f)vU$U#`uw?LJgFDr`%l@lh-=^u2H7k?T-QYp91N@JQ&j6p>Q0*v76`fG#x^&U;0^od~VH
LtXwyht&T1YzNcdM%ymMr$6zVd*bK@EEV5Z_DmcKI!^_Tg#0*li-prZTr$Qfld{ZmiaqF0BG)2}xuhtw{2lTCbApryNCWI&xYmI~FP);zS82BY^*WR{1E|(K
jSq<&>w~NZbs%&$`vT>8yVw$Q+Hg+{nq_oTf4l#=k%nEFL`O*dQ^`7@s`-Z)-=yd$_{0LyE+q`~uAR0-j2*#+)ZhLi2QERXlD6lE&kE=Yb>b}rc-TxWlbQf>
=Rw{m4&_z1saX-=vP6-B79<fp^Z3=Oc4b1HYYznJTv1<1);exM{lJq=5;dRpp<*{(tySTS!S3rlO7K_wcw_bdaBqX$Ngk~mnHO-1-H9^P*D%q$?_Z1Lo?NLX
IYHU2qw%AaATx9n7j0oaDPZ{}`Z5P8Ii-h_iE;TIzkbCW@j5gT@T&Fu1~S-i6<-yCVFTmw<tHaV`Lm4|bXKa9E`sU|$d*gNXDuXgn|Y0J(pzwVLy&tg1q`#V
P@0G$nk#pyJ^R8?`Sd+-<!x5^(v6>B1*^$+CWDu$7`Z+s3d`!c-s3FhG9LXgk&siuHpdO;lH7DRXlz^8mWzSnG=2~nYPgCI(Sx%RQR-=CrA2^kNM-oGB2LX`
Lvjs}Y&+K2?!La;@>V);kC##kxg|ON+p-|rd_!8ZwaS4}{jV;ZjExT1?MC5b)$;T8OyX*Q(@QRmR<~icoKESUS^+KanI^}ZB>|ixn}nvW>2LKjC|*UbY0%qP
Plc|;VJ9hTLA1yj$M2SyHd~mT`5Y7r8#*9Fple#gqXl#$FTzq*#k)x}vq10^MeADo36tU_068=P+;-CBK`-uk8X-HyB&rHyg}U`b>;dmit%^NIJYkYk(wzzI
^We3xGvR2pscMt;B2ffCo?9s1W_XbKfHUu<vM+F>j@i<wBxFQmkL%+NFN^0bvH$x(qgUACls<u<%YO<F@NxI0w~O6%bhZ$_Wjad`%;D90O9lK%KW&aJvJ=<w
yhWv9C>7nXotmRCvkmG~Y%q69qb_?ZHoW|uN3G+)0e^*{s3}tMs9vy{HijBpPyjO4_62pAI?v)BIN!U?ttX&~VjqzD(5*m|C#xU#`V%8AFuOWU!1@Y@uhcdl
DEm-%qF<C{yf;&y*l<_}5R`@6AAkJnL%}m=ytp8GUBxIyJ%93O$)V0*7x5CV{+WH+#a#%`I(NA$IaNngAHx+}RoN^A$QV#z>`9ILZg)ACszP^HE~4id?*G+-
p6$ZgHrC{|Fwj*oY|ufD#Ckq58m0q_yFtL;O2v}|!DQZJVi@$V(vwNDpz}OL#>|AQGL4L(vx-`$CvJH_K<wx5bb#ui5piPDf#==!6^j8#c9&fcQjEigAR!Qw
+^VADY<rm0JqNY0m(e7XZdY7^6waOBXaSiHFh|&j+*0#aqfTM21x{YTV{Nn>Enq9$f2R!ycZO*(W(sLz3FwOA%i>PsOq+}{;OlA5V+>*MwJWL@<CbKYFrQH5
TXP8Zdr-vQAnHj+$7oq$x@7*!je@DOiiw2_Y>xNbTN3jqcU~{!Ia83kN7X<W_d3AX@%sK{T$VI<AD`-Z^eQU4nTcjIL(^*R*c{!HbLeS$xu>z1Np{wT&ZRX;
8fF)zfFkx=e#06-m0K{&8D(tNiw~Sy<FhT>T9K>78a;2fC6jq{sT*Az^tD?gP2v`9U{g5129Ejf&OH%BI31o6koM|5Pwb>EHQp-1*V`*?vHvVsFQ=6MLkd*b
rm)6ApjIItDE_$iwP}l;%n#qVOH51*b3Y=E_~lNDCv8S;?oJC^2_lCl*rPP_Gnzewf%BXhSKmHA=l0=U)JVklD0}ALoOeO%Ai-qW!V>FQ|1X;C$vs+T$Gb57
+kn!J6g<jwsVkp_e_TZg_*bSMxLk8l#9-n$%qKgDgH)m@8v#kr#JiFq&zrK;*s#bKdr7<2$kuv68BDB1Fhp3GZKw;_qD@3wJ$}yZe5Izsd(kF8K02o$W3uo@
d=cn|c3hb5hAPuT8^Pm>>qJr#gfr>e!3*+fOJgUHlKoi2e36#N#QRGIwgWTYA|JwX9T5=V*7`wqV{OhFn6ksF#!e1e<(t??ZXijhh`)nG3J`s-f?*X|Nd|fa
->n2ACDn35*BKd|$(KTz2A_l{7S6IPv7j*qf=s;pEAm)-n!Wx93All`mwuQ2{+-D)WQl#lQ#^aezKkMCW?#KD;mwJ*f9S>%;Qn%P?lx5(!dk+r#^M}wvIZX#
eEy)(&yoB)6{z(F3o6O$igtaJaO;$ka_-;zi&C>Clu2ORA?noDB=fwY1X|<yIH-~rw=<~MWm)p36su{7!J3g9eX<51B^AH>g%kej5*8t^76?KpAlUid)wK}n
4^yj#PpvC5fs_HpHujnY^G6^%F<Ak=DkIb*9iZRt^YPY6sqsK#4Jz=QOCZM#OJ_0*!=RKy@*{4eD?&DzX%FwNo5c<Nf(z^xrnNXguj!CU4uWI+ke_OEH9`aK
lIXk#SvwnrHmKVhwZ8487f;s71;6u5u)okwBdy=?47JVKk=FX6c?hAMaeTfuE6Hp&j(;ZYa!Qk8aTr;_sLoCVBF(MG0$}mm8tgwpEDW<LPs1#1d&vx?tV-D}
2yW5hX2R`x`=WSoX=vZwn}Fn8_$OVr>y^@%*%-z^#AIY<w&TC}(C6%?sm~-<h*Q{Q8<1hO@p}-krUeIC+sX?K%z?!J`F%YBArcG;ds1k0M%ICEZZpVwgfH{?
g`JMu=Kr-2xIaG@L|fK#foJ>XM4!zd<;7&Z=#&9gL)74>lf4Ut^6Z<N=W19yS-piKgC;^?lG%Ei9HE_D)|xl86#O7tUf2D!Q&kN$*qE?bMTierf58-jh=Ykp
c_?x;;cdJW!bA>q@K^-kR9dK47$o+ea$9A@MNAA9@$X<^jWo@=|EJslz){FjyE5jcR~M!zB@Wx-ELH)MZD$Ck?E&O)J?H%cONB#e0nt1t>rTmPYd<7x#|&AO
gHrq&s!zuXqSUsaLLec5vd9`T1U~7H;BN|#Au5#~y(rxXtq@lQIUr8m51-)<zJ!e4i~HbgM74a9z}Qmh3`6^qx$!eMTBh-WvZBdzJHut*zp4f3_@)op`aN`v
Ar41+qVQYz&HGd5PHTUvyLa=?=MU&2W%#nKlNf45`Q>oP*3?CNn^UlI-3a|Nz~tFB+a|eX;Q3~3kRcS}-}$}YZcB;)Ep=w2Vc_=!!@#^4ai9l6kX+h>vj*`{
>Bk|>vR^Cxy<(aHELe)-Xb1(o>cGVibS}v<!=*`hrOr=;|BD^xUtpy>ne(Iqcd%0`fe^rI$tUPFn=1h3cpuA%yNZxJz-w5&_}GH(x4djTH`!BAjL8}+6H*cm
4cY-m8_?;JnH1r$HJ9b(Cqo45{W~$k_kMw2I{#UFcd+0RUk7Izf#IYCg{GB3!V+#YfdM^wy!Bn>t-<;7Blo<<8yxg7TM#qujNDJzjuZBCHN!r%d_xQOEhXz<
-8QiXdOC3c*-*wAs5~U4_lRJBP3OAWB5ce+<XUPH7PDH3V@6-Id1I+ngc?=rHAu!1H|DQ<>4peO=A8hEZj!pnQWoxOiiv3Q=?0%7R+(_H7qL$&9%#;S%I!=h
$Bp>=n^J4DWP0RNFNo-JeC>V!kzHClNKnjUgjUNC<ePDH{2i1`%RwUOAE#Spkzc6_TylPRhvwd)J&ply!dF9WQ)N=<3@_5XQ&JJy|GSg|LjLy`XnN%q?RYQ-
QIVioqwT_jmwA=uz2~sJA8gjq0zL+(5+hioHatnVsOxDc@HJmizM4!2Uj^=a@(6bFxlhVnzlX|zT6Tj{WpfhC4fsGKKCVI*k&2zZ;gra3mPMC@XI$`;p@6LY
Er%z-(N=s6h|)`VutjQ3k&53U9p|}X@}vH!_p(DwGJ4_dUJ)v1!sAY=vND8E1aKzZQzyk6T(&2liEGn*MY+%8O+pr-*{@k)h+yb71-f>uFK_eiasWC$Xp5O!
gFmm4?FMac^de8uyxF0TPj^;%1Wzvw<iFXs;v>8sN--RT36syDLY=mG7RC+hl$vF@;ih}r-RX`U56t9kZXS!WSXK_9hTrq*gSOJ7S2~Jp-yRw-6rm~YZ-*4}
xQU25twHnR#R7f>0zDmddKrKAub%^>yAV)xlngL0a2OKYW7)K%HwsuSpVGGi&P>T~C*4eT^s}PocO|Nuo3XTzpJjl}`EHhO96b8wlr;34-geEWAwXKMobcMw
Metx-e`te-Y2qsK==sKh2-_qalUs9lRsF3MkE4uI{!5@QXFDAH`_F>CbiB*n3N5#>ih1SYmOTKIv`sj`h)_UBiB;JwndU;oMAZna{o4WITm{S3jq0TNz-{sj
0@#!YH#}wk4~TiQs#*&EB8#LA@7vb65ie^8>(2hN0YpnU5<Jt13dot_h(aYhx6g2WRyWQZ>HWVQmge31E1~P_Gkj~rF?0AHTZ|2mM&duHz%xTLo)_P^dPH4z
FqbIy-q@yDf}(rZsCNA|-c|E;fZ>(OZwh>)A5IbOfa8-m`8J<IT0gD4?=JSaclyNWFCRfMMa!IkWX5FolvbLk-K{hAW>2B&8K7KH5<K~I%&7x9%$n9c(^zR2
s{d|l4+AheW$37*LJ{fGz#59VGozXfs3cO&DUX!dqfaQiizdQ^g%yx^zRd9MThbAS?NQCN^4@&dwxfdl9w^4Vc)-gz5yY4*scCu770MuiO?%>zsAdw$pr2S+
@T9O*zvsOdLjgOo7fOGz|0TW6msbjEb1dE+E!%h(b4FRV<H0{<-muNiSaBgd_=f|b?gfk{zlv?^uBL?G()`ZC*l%nOP^Bzw@~lOOhh#uX-?OlH!cCJP527;H
97^Ofc^#kxsH6}b!Rh4am`_*|>%#O3BZWY<SjChyC46m=Vt_o%D*wExg5bVsddf)7z&Xs^<bw%b`i+S2D7EC2f8Z<#5kJ+Emw5x*wL~mKnQCl$u1NK-A>!Re
2pkJ1WyM8|A)80g;g$p@P)s1HbKr40=`Q-qb@~!EGLLW>gP4!}9BU78$mqope+naHk7^Q5RB60EX|BWb4qVh`PrI1fx<-jo-;;cgx${1Oaz@i`O1bR?O3NK}
i{>WOGG!?;`q=(>F;aD6yI?gw76vIsg)<#{{hR)@0#kD8uwAf`h<b+b;{fpFR&j^`{+O|X+fmxImye*xhV8JP`O<Vkn8@d8QFL`V)ym{OU4fg2ADbM<p?1VG
ehrnuLBGeLAe*|*T$aP|;!jh9Pa<jt5fXNIkbs!2+6D26G8PjT85a>Zgn~J0QmPhpAAU2U?y@27KADf6R+jHC&;O!|hHu0-#&)nJzox(_b?KmOQi;50s`nhl
L+ctVj@DR4f+GG}3g!C&Uk!J~AI^YTVOL7XoIg`k(+%T=RwZojelg%wz}A2^pt+PzwpZCy@MozN%h^7Q^Q$05FrDsgV=M?B9ydz~#+llUavL!QY%Z2X!#&f&
n5OeawK8tzad_YAGnDRW*Mg58rI#F|LQb&})Kz@F>vPQfzqXMCr~So}f+noCrlEMP%(aB4IN-}511_5*d(ep*cPFW0uQ|`*9e!8ZcNJT<P!mfv6<bnHX)HE$
h%`z7=<fG05Y=?Dp|<%k1Gf*&_x&CQFk_m%o3z&sVKYhLAsH^91BQ9imgsAGRVU!OW*kO>aVslAYEO_-TRK-6!-c4wiaF7A6uw7OfU?K4EKMakV6=L$I-<k~
BfXuT3X<Z3;1U_s*IC5*^*K(ut{pzY-?z_^0$VIVH=Hb$**>hLI@w$|UQp)rHQP&=ZJ24J*&{0XWM7_iEYB78<j=OU!BC!`3kBf`oC-G@S~6gWt1)C_`lW6?
jU*6i_l4T?u$ngC^Thl<!ujT5LAwmik^k~ejLxB<_Rn_YfUlNI-qUrOt_e=;1sF;1U@z=j<{?8T(L-vKxI2}?OlcUe%84_KB^vk9>-siy?WSkSgWzJCAh@cV
YT7L-C8!U{WZH8On`}!ea0Z!Y@~LFE(`B_Xwezdfh)F7}#T?_u;Tiw1&W{JXQFWA>>t>`IsUh`7_mJGGGWwQAT15fMdc^TBB!!CMWki81+tLr4{>VULvw}?r
6KnrO-C%^Sa_jgrC9_=Y>iGyYdg7=c@g3GCR<SNd!4k`3VwX6$CD-|dqyudR`Ytdfk9_Cy2;tJQB(U@RpeNdTy2eaF=o`9T#tbILWL=t+NRjSm)ojvxcatQ1
IY_L<N8A-FG&U#0#-V$EUHjr4B~ipO%4&U#pC4n`zTuJE{{yObl5(B@0Y=8symHikmZ`MQ;5!$4uHX1y$A3JR$EF4_>%B9))!yp2_~RP}7*-4^p#Q54P@GAo
+@xQ-Pl{VPB4f#mrd_<fjX{^3OU)6m;a2T+S&75!z8rge#28WFBJI1Br&=RBd<GyMS`wyL#9tU~(@i01344BQ?P>>6yqKm{za-^eq4@f$QdDA`46LwQXDG|S
_sqzE@1Es?&$<|+HwKRNSO>wTlNXZXJc~TM`;~`+uxwhv0>S>~s~9k}Uj4jY*I81gm)1SDECwJ3$ZVPG+|H+xpa6$=p7Ats@Ew>mDk-!guf-D!%uLJr;8r1D
I4X}KJN~Pnn$hDBy50e`L+ta}<EXvMRLV8ZN?J95R$2@Qkuw|o#Qlmlorb~aDp9-<IP=mICef;uzoat0p>EYm9gtU~<1g1F@|lR+2wN|~&^cZTXSaz8Elpku
rxP^uzN{)UAy<;0!@|eydH_B8JY9sfD+BN$UXf5T&U{)F{L>En_PTUt8>+?k9k6s*7&qVA#Whw&shGz#0C`(O>@8ie=6He~L-)OhrPVYA#Mt1=Wrad4Q8ImT
!nKelqYa^w|Dt60Tzr{+mppgfV+JD3S?n7);oZ6-wS|}0CdbfSHp{7xNqgOI8pOb_9GA(#Ks+Wf%QaLEbSr7`&8~b4BS<a&YH3CyFhFi7)+gWV{EN%vAxuC&
`wT`{9MLJ(IS^Vay)`|<s~?|Eg1Uu2V1wNQiB>ivWjUY(ZR)rfv2Loq=cliv#;QE|Rl{YzgpT*Tek7=ii0L0sCEA6ixN-0jTLtN<5mn=3IW-dC7cWMg!}c^k
a_PoPn`aQV+f{$eu#BW*6g+l<(HxwO^AAkr{GI0~OWt8NT|Rx8J^{c<;H@OwKkyTt;F(n7{?S}!0=ednvLo5biHJ3=21j4&fp-N#5mAa}jcSh!1oBjZ5jZV$
!HwjmvB4Mmll3*)t?bL*BX8Hq&I0#BlMB70!pHWxYXpIonfu-nD{Kjb;mwl4z1gG(!_C`&*@r|$ols81zPMgv<bG}W|3ub9&2EfBip&+uAQea)6hM?sL+qDD
5(G2)D8tgS?^}}pjWwZ>28nX;%R3ZzGN)y96Klo>f_DiD`tL#SCk|^>Ipc#%F*;^?(huE@q&u;Mxl~Cj=)nu7_`DirSg%h22Kp}PU2g-Pc~kTH6>&G99ud}b
;aMJ>A#Hz4F9vXCbp+}R6tny37$K`<lkLPYcH;HH6>DR%zZy+MOXWL@knQOIgeW&|En19~$JaswI^Mp&h@H`v<1V%TZ<?Kyb?auGzV1N~^-jd@L()-#9g+38
v@tH#YBPR&*WBBo%wqZ~=+FM}3w@>OllHL`x~+4EJV>CEhNw^EuNE_F!4{2sDD$sqV7XMO9iKtfZ1s#3tsDdLUcOeiLDy4XYcLyh(jmu<RgiB(#yfFabM5XL
+oIh^o=YnPy%Ixw(Y{ge&FDPxK^ym#^otwa1xMXynQ`7<T_KJzie8ZhTaV-X+AQDM&Q3kQ+%Z)ryf0XeYO72NjhX4)E9^+VU}mhx7Ov{xxI{wWY`{zTQMt2F
VxTa_SDJoOu-yK)nfNfinyTXygfQJ-P29t76t3DHOwVbVO(^-^66$%sBef~ucoxx>da*+av2<zP)gAy0xR?z#Fi8%$jE4MA!RkH{Ga;-EHP(=iK!E=X9whF?
s{PE+1CgzFwUm#-ZzBRL%Hr{RThtG1_33BSbjDwJMs(b!md;yq^X6pi?8xd*wJT`gfbYh4NZaXOXaX;LYslN(EzNGK_)J~t(!JqX<nK`K!i<iBnI@o*8va?;
{k-<AgY62!_<U!s1s8dOkfTm)k*(mWDNsxcFvBy|c(pP$dh3`R?FT58RbZ=@gjge+3TNKTf$VD=UK|16YkwvU)CrqvX}I{V62g!*d-nu&8q;d6vXIv%$a6;U
tn(6J_Ld{E$u-HHJl<tdh1JB#UUr}38lZ<O-OAwEOMcNZT1y7%yT_&?Tr3zD;}+HXqe$!dVk4;jOy^t77s49soM4+mHq4zMnyM^d%Qt~~P?7iu;#-kCFi`*G
&@=sG@%IqVC{9uG|7tKwCF>G6Jx|GDAvJUw#q1|FE--^C<ACVk99BKrG*o~t=NwgE%LkPHft{8O6Dx75k%*5eXMnEkidno!>tUgvFJ2L}JOh{m_gH?VAbgM*
BWA0%ofx&iYD;a-0a8I1NZO$9ga+Y`waPL>a3&DUuBiowePOqIM3I}L;eM>`>4VIg_>SFemkEx3i#@|jbDjUbC2iV}Uw{G1aj6d`T!KLqoKNV3=`kBHx2`Vy
y&mlkA)rEZuYBYg(N(5O63Gv(4u)wE*<=y}*yG8l0HbIt&v(VKhtxKh<wCLZcdlT-ciN*>^&$iU|Fy#bd?%5VvZr5e0VBQb_xc1nI(CFrN!ka;(&kHses@&U
!v6&MDU#28C<KVLbH>_7?l*J^F&L79U7j}pr2r&=(Hyq`o0)vWm1$*g1K)ZoNybaCUK(P*bs>IEw|))uDeuv6cU?=)asz*DCDkYS-M@&6IezRTBX<$GpU?o?
3hL92Lmh<czkR90(lbHr@LY<@=J2n$8BOTiDTJzR+LJd2^?f+a2Nl9fSdL$^Q|K_@B8YVOP=bDzja;e;lAMXFKLXMMzBTj0!1s><1hPO>xqh*#X2cZE_n1hO
tQn^~2AhHKP8aBp@l|niy8*TPgdK>-G!S}#xeh08u;6--1_Dx|-xA9+93!_$I=nSPod-#q9?>(p@*M;M`Kt$<n40MO!vI*zGqLzalvs7_{@;Yq+s_Hjd#@}8
%If16-fWC+U>V+KF(|uH6W)-9o0ZY3+7S^(4uQAB)y=zL4Uq!-?V7P+{=KEOa7Rumlt&p+0UEYna;{{gujd0neoP{b{Qwi+tD)~&y*Nj+#H{$Me2BGJ;kI54
Y8LUXBcYwlS`tQq-~p-6J===R?|+;UZWh>jpI>VU2n6t4uCL;q-I-HX{BqEDCT_>8u_a7mE=y&mZUg(zd9k?22JpV^iNkc~D9;nx%@J03?%Sbeiy-({)&fL@
9nFcTbo6|vAFv>lE36$FmpxC5xnMgUCo7A0MM9#V0bh76!0Tm^6~b*7r+YG#Ob2h!tFH0$2WS=Qy7FG{4~xVzXMTqTw@y5th<)iD&<O{;S6&-qk>@esd?6$#
EadxM<ToK75&s=XPk-^Jmx%|!@O>X4{gp`!6b~MOx8yMN+m-#Cpr~*Ot69q$_ATC+YzgDIK93<&m1gs<vIMli3Jr&3PhLs}{FxLavbUHc!?G3ccUs83Qxfje
yGzs-wO`>@jgY*1^Sj-l2~;{_@4<u@qp1m&bMF@>5#6A1TTzT1ToQpFUn;kZyt1isgvqItQ4&+|y=lu=_OlFr8Pof~m3S$SRX5nxMemrwX`+R+fI_Ocg9Uyl
MAF2T`%xNRwT=NF?hhUJI@C3_LHR#0+MvUYQj9iFr&2EozcMH$LX&6ZBPtJlvy_A|;?!R>KWD6v;6rhb{dd>0Ia>b$$x}FW9`WWl5TY0O3h;mlh<EHzQ^wpe
tX)>O$q=~5-61tD@@wEBnB3_<Sbn$B$)#ZSG_7xjaD`*)jI6l2pMf`ZoIK}XupdwN>2^5j$k&dAYAl26%wLG2^%Ifz2yP6efnM0;-i7QuT1#ZcHltGN3vt)&
Z#6>eK;a&;V+d&jAFQbH!k8p1IGOUk-=X>3CZyT3nKCy3dchjeB~!hWMli39(5@A1)sZ%o5C!SHxjju6;7>Atkb(qj@qaJe7aGYqWMDgJ5LvI!UdU_jq?|C^
ELV?b*bVgf^r)g013eEgFH}-E85(}o729z4fkW*jimvRvqwz{FbL5TVb(D=xsqr$yyj^Iyi4qSZHdy}=bSk<tDy5%nhf`|W%P}=1T8H`Y>xu`+J0QDF*@f_Q
C#Go;K`KS_J9pkD{(j`20x;F@6~_@}pgM3ho4eS-v}G@~1y%NCJx{?_#hItTs`>sS?yK$VY4c);Z?#RH=tOG!o;Z%P5X#=UT+Ax6D6o?Y`bz+^tg*;IGN8bZ
>zlUBHf*1^nF2v$0BQN|-qGvtzcEJVHuVwiuFIE<7RqiR7=_dJeNQ!Q+NW(&>WdCOn)(X+@Hgei84Y-qPRgJ)HSB64kgt?tGz0=<DhmKc@q0j*SC)TgO13m}
3Cd$-s1&i~eYg+`DI=C}8D@TjMW=qarY3PwK~Z;D&gW*DJ%^2nEYojPyykLZ-Nv;!4y#YexpFA&^2c^m&hK`#e_pH{F-YxNc>w7cs~Mh|K2GTuVpq6U41q=h
<{12j!(LrADmKjV*4`6PAZK*;l*1B#aWx;!p^)#9S`9HbW2NM6T4m+jB6-u9v*P*yAE+4&WIx{b4uy$@HEoxmMl$D4*J>~s&u|%S2c;sz(^{>HK`m@<5L;hZ
6QeV%q7iEYAV!H&a{|$;dd8-f<_4kvb4)>=W&QXwQxS7iH_XkMV)nN^`x*p;gauql@{A_G4g|m$ERkyFi#j_u21S8ik#haEfEz&I`piIRP-HCdVCI$MXY{oG
bp+7)`-AB69j{VWyz;PmER4*jGrx710M*~MX$dT$W1Qo_Ic|Vh2+B;>RAr<AiVr0}i_+qW5cwc`EaIo(DG=R5g}E$=on9M~sJ^4dW%Dyi<P<f%#~3Q@N_OA;
`bu7o3x6Rbs+AnD+vUB~YhAf(QU-ZSX3CBaGm&d6`0D>o&nWEYo%utqEmm9Maq)`Ed3aLb;e-}sBblEQyhf{hCQ;*P#ssi^o2KW2@y7-oBun~_uEzsv{nFZ;
e9yO;@v!eIg$XlKJ?Tw*s7rkG7#9_pA6jF3Dam4=b6g01u{~%0C7mtfUeEFl`nhS&D5TdnDYZ8*^5=Z<;gAqm%%91LDY_YVC_;XK4Rk{#d36fij=~Vf<uswp
6qtFQp<0w7*{x<oEJQlGhX|_E%tg=@`%{&QttS17hHIbx(e(Y$XEq?j#h)fXld=Kj{L3Wrf4ONK2yNx+bYGiC*r=j1kcfcP^<mj99!O4d3Drn}>irIA>K89i
jPQ#jMR=z886l-%I6_@omlh%YMx@DzCz0`Hz=83X30ETnbb}U7&tT1wq)G(I;;on!AHLKZ-irC*8cw<JN+_>V8Adt`TkI|uEB8$uw=QrAiix~!w@pI|>-eo}
;-f0ZOzN2*%l7kazP}?NA-0%{;}qWlD=bWQqnY_E{<glzR{HKpL=AM{V4MM(jS2q}&MxEGXzk}%NgelxCU(4~xc27pp$fQs05A-?saFFEgeL}Ky1uqSpV4&<
Cv<r~ZvAUVF#hW7x|oohCBw-^quad&C^NgXcuEzbD?fOh{9R|8qot3Gr?J&rtGDEnCL6){hVcnafb<(MC70Vsj&FRvgPt8eOaL4OTu_xJgqCQUP~R5Mn{IjT
W7xk^ad&(As>O#)d^=QN=2AkvMM{QV^`;YMd~kJQWCyjdSFNrnqVWSaq6`oTD8Zeai~Q8BUjlgn^Q>wOPf;;rxOnzgvv8IRdFnc>Tu`W50e61070Phlo^0vL
rQYS<uQ-Bm2iNr2E9|-L4TPFWs-gq~-RaKz9`N^TH4Zs=a-zfW%L;G*I`Q#Ay&z1|Wzl4(lhf+bYbN4dA+Qc)e4>Jt!Lc1QG?Xo2@fX|@8!rNIqeqa9#(0!J
tpv`<8D}O~Pdiy8|6Kw;WohOQ<);OZU#{c?1Zq|e5M3D^1a6v#EX^u){quv;O1<I_J5VTYMWwQFA*CWGK+N&<tH>y^mv%=P88jibd8Q&9y1a^vU8j=^&nQs>
jyLn#ak?dDMj;ZN(cmEIGg8_;Nd-2~K)pb5#+gBF%}N+@&cU_$Qt!f$L;e9pde({#mC?QCsx0zkaq_c8_Q=pn`;D8sUJohklTa#(5X_aD;m}4b#ZF_0c5932
W?U`Mk!-{}_t~y(7$Sz7*?YULu&K|(?-&7^V{m<-gPR?V%4rWM9J<n4Fs|=W&~E-Vw&g12`B||C-_k{}i+TiRg#oOerqwxQcJQFk?$y-g5=5Xx*A7`<9GQ?5
XT?KtQ1}T~Z{hyW`^6g!`v==or=!$EdUx$8i2POK*Yx5u*_{nM<zlE&tB{L0Jv8R1B7N04fq|TxNr`VzB0^OoT7Qk9`L}ShDocLJf&&=pwdJkXJUv-B5~$=t
NR8EKCg|TK3&9?^P+c|PDSC}y^UHmwPlBV};qhQ;MRN>hBXvDTL6==+@MIc_D?a}i11vK^TD%F+p9ok};?s;7hTRh%Ryc2{1Fo7}u7*=NHLa?WzH~i(iC`3q
U7Y%%bxgJyvy-f?{z;Y`BHaZ=v6dHH`5Quro27@|(4x#cn(QS(nwks0QUurxED7-(E_AOfyV1Ip+@px584SgDcY5@!1G&BepmfHr3P;vLdF8ahtUU@(ZxoZ>
kRMOQTXcM9kY;toy$7*!xn(4P9rETgiTyv!r!1RXfNpDzQnRF;S((i|;JR<?L4(!+kG_W<9#uF4>6@%cbQ37Cooxvya$4R;PF2_?dJ4y1210e{+OQXeAMsh&
@@#0zwdr?ejQ{>(li3m)Ra{nRknGwO?{?A+<_<k@-qN6f-mEG(2v@VRP}QV=JIrtLQC{F95u%4tz*Z<QOyyQD5gjN^r#C&TxzHrp1I&T0sXK7Y+je0-T@#0`
(>jeff9ZqRM|Nb>d4fAY@S|VLsO97Nsq!4}GDx*6Z*D0_iX0Ywz8xxqcX8dtF|7UpT)+dbKAaGGQ7bQMm~`o^dGmd{6t?zP>AA88t99Lx0D^{E*Mv+@A_dtJ
>LA`3MvKfQ8?<#&r47D}aO1}JoBY@azBw})>{z-wFL0+I>>~lPx|t2}az<bQ^Flhd+Ib3WXBKWH`{rcxBea<vbV864L_i7rv>MZnLIh(QRg0hB>wo)zR4LuN
x83yf9&OStI_R0>4#xIJum&7mTe=gdt=YMqnrfSr^m0S&TdwNg`tX$!pT^3wVTq?$a+vFRfeG@}{&JVs<ejjvIOU&ay7FbkAlxpG&svwpN&~r28=IlZMl&Z7
Zh(fesO+4TvJdC>(+5Fq(2En${RVp=-pEr`*Cl$aR@`uL`(7s$<h&OMj7cG${cBFcJA7do3b@m}C~uSN44^q0zM9y;T7SZ5&HkdZ2&Qys49oabC4|>h3PpSJ
dn`CPzHHBv_xAge3WcQ4+miyS5$V9<&KCfFVHSYX;q!u9XNe)(g1gr%)HO`IGkvZd|5d`9LF8IYj+yn4JPEGf5sQ3L#N8+drRIA(aS|=Ht-*w^D0K>}QZ~{N
QEE6(g;v4E2v%7C=9`a32K+V2_DK>8@JBb)aDcf^(v}*3Ndf~;Q4WRwqYnqkQ8WBSt!JYUu(ck@xnwW#8aHu_g$JsP)xn`XmHC*upr4yaS<t@Fz~WUG)E=xO
M+hEdvg|2a0@+%G;RS9p8%?7J`Y6;<7@zu{oDBFn%r+fSEAge&&Bp(5ITU2j?Y?sbDJo~61G@wKjS^Z->$30}sR7`%>%MLL@xi0kXcF*??q8#jTv1)9ZjW&G
00`vG(B>`_Zkja&&Y0)=c{#uM2Mk|Bhhou)V#UOvi-y{@^M*}7w8Qz3jB%5)tL*jooG`}1wqw3-t$`ekpO9}aFhia?mj0o*a_Jk9I2dR=FV>wrJ2o^-)-Qw9
%--w1jj6}zk^lS59?t1Iam>2zMn*zZe%sA$h?n92IGcVIN<BZ<%bd+GrMiIA3MH$Y-P7Ohb5O~#QU<F(@ZLq$dGwF=moKHt!{L=EELHI;b$NlK3UK)tFNb5(
lu_i`uAd{Lwm|@Zf}oS_ps)~9BJC?{P^_q9NFglvUGvwfi2>=%HEfP#bA}Y;5eG+{`3||-=s1~Y1%TL+NWwVIV|ykX_9gD$g#O;yxMi%2jiZk?n{s+gozG(@
H-2=_0YofNH)`$%Ok5=xWlbj7R%rTx?Yg+$^4o`nFQ#%hbMgpSj59=o)7~F(C-y+ElrsKWHw`{LLJ~9)gMtV?6Gie$gD=<Z^*j9G@^h{6_F>|vE{B~>5GWzj
=JZ3Jde#lu2hb%FZ1`lh(vKCoPw%eVpE?+%hT(QE;5$T<2?}DGN|BB&+p)*z_z9al0$C5>4xusO1t5o3B~{=2`oL?R1VaXk!tI&^l;I)62J^0fKx~%Lj*;9%
_$V9F*Jl3-Y96fz2L4kP$jx9n5;%#`FCW8Ow~c^tVoorvNqW@Es`~jgh63qsxhD&)##GI&vF9Nzu+RRy3Ya3hzS`*H<LH&Xl6NBPw;J(ZvI=+*Ql08%_2yI%
EG|!A4>^#sJtp;KKJ*w_jT3))X@*{-vaIY`LG{}MQj3f4eYqj-oLd@W+sA+=$RavpX$LY-!CxXusfdV*2AfPCAB7aP+Lt6;P}b$%I<lvXNLbV&wn(q&`lXOG
i0LgcT`ZOtCN_uxV#b~eUOE%A3cFrJ2<;d!TpjeJTGp0Y{H90K$SVyxIGl%)cHDkyW1PO#;l2F`B=&k;C*3P$2mk!NXpCK(JkO@>F{8MvpvS|<Le|=f@&Ove
Ej)HrNq0HlkjW>jKJz=loJHvt*9n~)Q%XsZy}OCLtNytnzm3wSt4h$v5;o=uD_)RiP|U8ikI|{ZZKQU3zn<=SnWvj*zDuew+AE5Wx~>vo!R}tTLz5n(JJUDn
M5oQ3;FQCDBao(5nTBmDQeOH{^&|5&u~7}@aI{3lTz{kqz|t=DD8EN>)4iVb#jhM_Roe=b(#Lg;c%z>{r9Ke&wju0fDZgyh1^FMqgOwBHDdr%p;Az|w%IG&D
gFL3tU0dCO*RKx4w7!_0oHu%Mh8vp`p~M&FQ5uD@+A!wI`!gHK#mp!TZe!9famH+=6ZF_^O{Y+cGKGiB9&uR)qS;#aEUm`N#^G*)(Kg$Tu<)>VcJ9k}Pp)D6
rWZ)IB2MdBgsPnul$CR)Berrr#2tP)?@KTx7p9(Ru<paxvK*v56Y5Qz&%GGAgR4P-lwGTeD(r6FM4*II#x_#D1IePj`mWIGf`su)6vdVF*5|jW&fun;qWtq=
{_l2Q+fq7bi^x%)67#u1Z!;`718nT|ea4|Nt8%HQk@vNtp1hK72||>vET7186u^B0kk!Py4zMMY(BIxZ={QgDUvsV+Y2g}B<J2k9$VgNNEQ0mf(@U+*4j5`?
s;cD7_d=x2_5-%nt`C=-vZRq`i%WYzDzz3S$g0U}-cA4j{A*`%SAV!I)E3^|iUa8!Zw<p`c=NXsLdpdYd~DmEQUgH&mPVuya4M@5%<Hi`F<eaG_fmEFN2a6?
s*8Z$QR9mr@7@_1uISc<jk+rc0HVnMb&H&TdOeU+?`0sLm<x|SZwI$Xrq$|$XwjAekO^HEKkui*_4<+(8TlZXmo{sBB@lR47e9~fb6?&GODyo?KyMu?<!7^;
k=`uO1*y&CeYj84+;CV>=P|V}6sVM(4L;F#rdn+JKz$5SxakobwmE@#Te!<jP|R0@G<SIvxtfs-gV+1?{q1&Kw^{sDWz8#8<bbedP)yJ_@GQb5@Y101PE6$t
BI#-hi>lI^+^c|}_xbEhD#pq&lA;^dy$Kqq#cCmKy+cR0ECi$UV3<5d+`mRW!=dA7tIwws5eIUIB7U+Qg9E^^ILC@*ijQ~1UVHYVk~9MhvrU0tdbMs$h=3KI
!N%4LPPq;#>D#Xjy?I>lIIGSH2OsU|8&y~b)fk-;c1!+?68A>fdi9|sLP(FYe<jPLx2MJ;s*M|qE@dwIo2s=fTK?5xn_oL3{}i8Cj^BJ>nj^k&qK4J|_V5XH
+QvFWlTggAVK?5J17=5I9o!<YOm<l~Z!{UjKv)`u9DY-MS5T+d1_Ito`Hsj1uRdAYY>Wq?ye!;2dzioxF#wok&n4$^L%If6?D1w5<_9eA*68~fcet~5@p2g6
UkCa^`Z(K=Y`@#k@bVpc0*O%f>86O`4CRL>@O^2@f8|=zH7dIDe*qZhcqa#7!byU?Pyi4z&-#vtokS1#uXw^R1Nyh;5G_qp?Im498KTDEb}hgq70|2SZt09b
AJ|wTV0-+dMS;@NxA5W_ASm-G{l^xIELcQ}MHvr{mr?T&t4PW<GI92Qp{Z75jRP1z-&4HKT~Q>cE)~UQJt$w?0{djE<v%)OmCWrxh`7^B2McD(L<`cC6Gzp4
WP#^eVQzv^oE*4IRnnAc4SVD^jb2>7Hp|{QRt*RDdqH&3c)WW(;yEAC_QnY)f^>+~)@V+WQbc4Kq!-YKN>vu|*(vLK&E$H4b<=&<ZnJDIP~9x20B(hNyDN<l
S$tCJYZo!$2lN#KFc2sne3A2A*jl)c`9Xj(%yoz_akn=;8D=Ti%nz39_R{s=h`0t8rLn)nO8WNdK>n5k7=Xlh*^tShW3BPZP8sX3ug|WF(oy$cjaDCUesWC0
sw==Rly!VJy+U{&37T!jfW0-HDX<f(Yzm$Rc+yyON4@yg#F`w`!s|Y_*+PKpo>(JeBk%P3E!q;z41v>@SlPbO0b2X41ggnh^a3aduTScef#=lq=`@T*p4zNi
h|SOnxO&<95_t@l4?4zXu)}}q>-5)`LKI?hRpUE*f?ow6ebDQhtr`<7N-1d+-+`5@v$u~hOI!4d3rkbAuu2QCsJd7J@Gm7XAqjV~x;u#sA#&rT02RGk;Iosq
VGPg#EO~4d6DLWEsgE&YW{aTNOA;(n^GnMWselx!<p5)3XHx~A>GMVwN<QdXT|mJ>f?idKpE*lAwZ>P&9yFL+6J9E@Mm}6Je$e{@*_{qUnnktEPMkow5Dq~z
XqmCRYBydznyvmcVjXS2SjeL{AN7aLiOoTd_c{lS3Y+%Yrl7D>2K_3<GQYxx!g+UR;~x%&refj9zH`E})!}trQYvDLjqcO!`Wj+Uf5s*TzF&&bkjTR`cU(EC
lJePYiiXrdA!XlE*}@K=l%k-tbZqzm@zZ_$q|#_CR5L_R6HqTkv-zCzQp!n84Jtwh{^>49LGu0lx&yyry6M(D9o=?un)BEGs|rT6D6SlQz?~Vah-WVR_~Y*U
GVL4+mboDGK_+tLE;OaVOHz^89^^}%+kh5K=+y`SHO&N3TizB>XfI3ja}85#f>{8z3NgwI&U0P*fJ5TA)2v$RI{l4C>C##e{%Tevs#N1G=OqNs)W6$j{6Lm`
Fq4v8WH8zc4{UFw$+u4kT#T!r2}v8)mJ?oq!M?A2+#MF0Fq_#Klo2>_t=3af5o8#NMvM6?ac$UbQ~>`oPKL)p)j)9f(9S~5Ov}flQYeKc>m;|EOR&F*Nyy)_
8_qDP)VSfEsUMyq=gKaY8KLv!uWaxzJfp0V!NN_T$)d;}2UN+eGj&6}2ewqO9|nG|7534js(mZoK(_QRH(D2GM~3Q5l!Oc7SGM$7@5dMAcuWm?q{VZN=)OiO
xIVUFGn^CLb}BI*5C6pYd=)Uq3Xe5$smgn!G2XOyx1fvad`&u0_vyYOl$|dEk8`iKVKfI>CH5%#MeKscyA7=AUEwF+Z8iXOd(EOycKqB_E8*P1REZ7E37b4=
q@XCUP-x|BSSv^eH#Cy4l_$<pcXFbE(5EwLX_~N0@180*`VtT#v^0JNg7(|*FfFm_IjJEGIvD14n?(6YLB4jI5*jIhaoDT#iJ$)2Ly2MJ)-C$5Z=8xV8FT;g
Ha4WpH7-K2b-cNg_d(&SybR}a>3DXN{4o_VR$QbRG?(?2){>_-90B+Nb?oNf+upWElW_L=r0WWiZ5<&i@FC%ZP-ROh!<LY}B#%(DVDZp!)@$cGi<aEDi^_43
*rTJl^`C+VZ3hQp^?!(?Hi~_Qo=m0T=S6|+L^tgx&Ag2EIvhs}H}1I}mR!H88IdwA@XkDZ;j!ja1?^XVm$W<9MO73Kl|9tlm>3BMpL#nKlIvVnxWA`rwTo>S
gr_7A(Qst9#|RleE~KPk#Fo-7mT>8DazXl_an2GYCqn0O9089~0XX|SXm2}`1UN5t&3boSFO;SMptc~_R7~Drc02b$0i4?|hOqGwudfN&?m)1=>s#^kk)TaK
+mhFR>%n<iVN1S7_k>u?d3|<PbUyC(fW42H_9)p!xrB-!1zl8-vRDWY0*{NE<SOGc`u)QXKGjl@befZmQc#A^B^t0-BASm>-zk4|%N;(W_o}}}osXEw2*(K0
R1H4SQNxQU%yYgdMgGZb?CS11d05Kc-Sc!fh)Syo7Q^UP%;l%kF5oxCGyl{H*3m)k{fF^f4t#nS*Q`<)r|u-SVFX}tHM&a%(Su^?^(l@ltC<L!Q~RPi(`aNN
XC)v0zmOh5OQpcDh=o6~g3IS~O{$GGW6vsg(w_MshV<%%9f8V7XZg<9zNi%>6tg8v>8Wb#J_rx&$L;A9&zGk^@ga#<;muZ9O>r83AcYtkzeau+xXIR!W1<d<
O`SUEQ$HYtxRD4+>#yJf00000asDc?1e0Pn00E7K0;rn^iSu#!vBYQl0ssI200dcD
'''
rows = np.frombuffer(lzma.decompress(base64.b85decode(''.join(ROWS_B85.split()))), dtype='<i8').reshape(-1, 3)
assert len(rows) == N_ROWS, (len(rows), N_ROWS)
log('python', sys.version.split()[0], 'rows', len(rows), 'cpus', os.cpu_count())
SUMMARY['python'] = sys.version.split()[0]


def find(name):
    return sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True), key=len)


ice_hits = [h for h in find('ice_runner.py') if 'iceberg' in h.lower()]
gl_hits = [h for h in find('gl_runner.py') if 'glacier' in h.lower()]
sp_hits = find('spectra.parquet')
c_hits = find('cands.parquet')
log('ice', ice_hits[:2]); log('gl', gl_hits[:2]); log('spectra', sp_hits[:3]); log('cands', c_hits[:3])
ICE_PKG, GL_PKG = os.path.dirname(ice_hits[0]), os.path.dirname(gl_hits[0])
sys.path.insert(0, ICE_PKG)
sys.path.insert(0, GL_PKG)
import fuse as ice_fuse  # noqa: E402
import gl_fuse  # noqa: E402

spectra = pd.read_parquet(sp_hits[0])
cands = pd.read_parquet(c_hits[0], columns=['qid', 'pid', 'smiles'])
sel = pd.DataFrame(rows, columns=['qid', 'pid', 'crc'])
m = sel.merge(cands, on=['qid', 'pid'], how='left', sort=False)
assert len(m) == len(sel) and m.smiles.notna().all(), 'missing rows'
crc_ok = np.array([zlib.crc32(s.encode()) for s in m.smiles], np.int64) == m.crc.values
assert crc_ok.all(), f'crc mismatch {int((~crc_ok).sum())}'
log('rows matched, crc ok')

# ------------------------------------------------------------------ 0.520 cell 36 GLACIER input policy (verbatim logic)
_FW_PROTON, _FW_NH4, _FW_H2O, _FW_CUT = 1.007276, 18.033823, 18.010565, 1.5


def _fw_keep_below(sp, cut):
    keep = [(float(a), float(i)) for a, i in zip(sp.get('mz') or [], sp.get('it') or []) if float(a) < cut]
    if not keep or not any(i > 0 for _, i in keep):
        return None
    return [a for a, _ in keep], [i for _, i in keep]


def _fw_proxy(sp):
    if not isinstance(sp, dict) or sp.get('mode') != 'positive':
        return None
    try:
        prec = float(sp['prec'])
    except Exception:
        return None
    if not math.isfinite(prec):
        return None
    ad = sp.get('adduct')
    if ad == '[M+NH4]+':
        M = prec - _FW_NH4
        cut = M + _FW_PROTON - _FW_CUT
    elif ad == '[M-H2O+H]+':
        M = prec + _FW_H2O - _FW_PROTON
        cut = prec - _FW_CUT
    else:
        return None
    k = _fw_keep_below(sp, cut)
    if k is None:
        return None
    out = dict(sp)
    out.update(mz=k[0], it=k[1], prec=M + _FW_PROTON, adduct='[M+H]+', mode='positive')
    return out


def _fw_gl_items(items_cov, items_all, policy='H1N1'):
    out, st = [], dict(h_only=0, na_dropped=0, proxy_mols=0, proxy_spectra=0)
    for ic, ia in zip(items_cov, items_all):
        assert ic['mid'] == ia['mid'], 'item order'
        sp = list(ic['spectra'])
        real_h = [s for s in ia['spectra'] if s.get('mode') == 'positive' and s.get('adduct') == '[M+H]+']
        prox = [p for p in (_fw_proxy(s) for s in ia['spectra']) if p is not None]
        if real_h:
            st['na_dropped'] += len(sp) - len(real_h)
            st['h_only'] += int(len(sp) != len(real_h))
            sp = real_h
        else:
            sp = prox
        if prox and sp is prox:
            st['proxy_mols'] += 1
            st['proxy_spectra'] += len(prox)
        out.append(dict(ic, spectra=sp))
    return out, st


# ------------------------------------------------------------------ items (bench spectra -> runner input)
by_q = {k: g for k, g in spectra.groupby('qid')}
items, items_all = [], []
for qid in pd.unique(m.qid.values):
    g = m[m.qid == qid]
    sps = []
    for r in by_q[qid].itertuples(index=False):
        ce = float(r.ce) if r.ce is not None and np.isfinite(r.ce) else None
        sps.append(dict(mz=[float(x) for x in r.mz], it=[float(x) for x in r.it], prec=float(r.prec),
                        adduct=str(r.adduct), mode='positive' if int(r.mode) == 1 else 'negative',
                        instrument=INSTR[int(r.instr)] if 0 <= int(r.instr) < len(INSTR) else 'other', ce=ce))
    cov = [s for s in sps if s['mode'] == 'positive' and s['adduct'] in ('[M+H]+', '[M+Na]+')]
    items.append(dict(mid=str(int(qid)), spectra=cov, cands=list(g.smiles.values)))
    items_all.append(dict(mid=str(int(qid)), spectra=sps, cands=list(g.smiles.values)))
gl_items, gl_st = _fw_gl_items(items, items_all, 'H1N1')
SUMMARY.update(n_items=len(items), ice_items_with_spectra=sum(bool(i['spectra']) for i in items),
               gl_items_with_spectra=sum(bool(i['spectra']) for i in gl_items), gl_input=gl_st)
log('items', len(items), 'ice covered', SUMMARY['ice_items_with_spectra'], 'gl covered',
    SUMMARY['gl_items_with_spectra'], gl_st)
save_summary()


def meta_of(workdir, name):
    try:
        return json.load(open(os.path.join(workdir, name + '.meta.json')))
    except Exception as e:
        return {'error': repr(e)}


# ------------------------------------------------------------------ site: shipped wheels minus the cp312 RDKit
# Kaggle runs CPython 3.13 here, so the packages' rdkit-2025.3.6-cp312 wheel cannot install (first run: every score
# null). The site is prepared once with the other shipped wheels plus the 0.520's own RDKit 2026.03 cp313 wheel and
# the runners' marker, and both runners get --any-rdkit (NOT panel-exact: RDKit 2026.03 kekulizes differently).
SITE = f'{WORK}/ice_site'
os.makedirs(SITE, exist_ok=True)
src_w = sorted(glob.glob(os.path.join(ICE_PKG, 'wheels', '*.whl.ice')) + glob.glob(os.path.join(ICE_PKG, 'wheels', '*.whl')))
want = chr(10).join(os.path.basename(w) for w in src_w)
tmpw = f'{WORK}/whl_tmp'
os.makedirs(tmpw, exist_ok=True)
whl = []
for w in src_w:
    b = os.path.basename(w)
    if b.startswith('rdkit'):
        continue
    dst = os.path.join(tmpw, b[:-4] if b.endswith('.ice') else b)
    shutil.copyfile(w, dst)
    whl.append(dst)
rd = [w for w in find('rdkit*.whl') if '.whl.ice' not in w and f'cp{sys.version_info[0]}{sys.version_info[1]}' in w]
log('rdkit wheels for this python:', rd[:2])
whl += rd[:1]
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--no-compile',
                    '--disable-pip-version-check', '--upgrade', '--target', SITE] + whl,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
log('site install rc', r.returncode, r.stdout[-600:])
open(os.path.join(SITE, '.ice_site_ok'), 'w').write(want)
shutil.rmtree(tmpw, ignore_errors=True)
extra = ['--threads', str(THREADS), '--any-rdkit']
extra_ice = ['--threads', '3', '--any-rdkit']   # ICEBERG is ~4x slower than GLACIER on CPU
extra_gl = ['--threads', '1', '--any-rdkit']
SUMMARY.update(site_rc=r.returncode, rdkit_wheel=os.path.basename(rd[0]) if rd else None, extra_args=extra)

# ------------------------------------------------------------------ probe (one molecule): environment + speed
probe = [i for i in items if i['spectra']][:1]
pr = ice_fuse.run_ice(ICE_PKG, probe, workdir=f'{WORK}/probe', device='cpu', budget_s=900, site=SITE,
                      extra_args=extra, grace_s=120)
pm = meta_of(f'{WORK}/probe', 'ice_out.json')
ok = any(v is not None for d in pr.values() for v in d.values()) if pr else False
SUMMARY['probe'] = dict(ok=ok, meta={k: pm.get(k) for k in ('status', 'rdkit', 'pred_per_s', 'seconds', 'errors')})
log('probe ok:', ok, SUMMARY['probe'])
save_summary()
if not ok:
    raise SystemExit('probe failed: see summary.json')

# ------------------------------------------------------------------ full runs, ICE and GLACIER concurrently
res = {}
left = BUDGET_S - (time.time() - T0)


def _ice():
    res['ice'] = ice_fuse.run_ice(ICE_PKG, items, workdir=f'{WORK}/ice_work', device='cpu', budget_s=left,
                                  site=SITE, extra_args=extra_ice, grace_s=300)


def _gl():
    res['gl'] = gl_fuse.run_gl(GL_PKG, gl_items, workdir=f'{WORK}/gl_work', device='cpu', budget_s=left,
                               site=SITE, wheels=os.path.join(ICE_PKG, 'wheels'), extra_args=extra_gl,
                               grace_s=300)


th = [threading.Thread(target=_ice), threading.Thread(target=_gl)]
for t in th:
    t.start()
for t in th:
    t.join()
for name, wd in [('ice', 'ice_work'), ('gl', 'gl_work')]:
    mm = meta_of(f'{WORK}/{wd}', f'{name}_out.json')
    SUMMARY[f'{name}_meta'] = {k: mm.get(k) for k in ('status', 'n_mols', 'n_mols_covered', 'n_mols_scored', 'n_cands',
                                                      'n_scored', 'seconds', 'pred_per_s', 'device', 'rdkit', 'errors')}
ice, gl = res.get('ice') or {}, res.get('gl') or {}


def look(d, qid, smi):
    v = (d.get(str(int(qid))) or {}).get(smi)
    return float(v) if v is not None else np.nan


m['ice'] = [look(ice, a, b) for a, b in zip(m.qid.values, m.smiles.values)]
m['gl'] = [look(gl, a, b) for a, b in zip(m.qid.values, m.smiles.values)]
m[['qid', 'pid', 'smiles', 'ice', 'gl']].to_parquet(f'{WORK}/icegl_scores.parquet', index=False)
SUMMARY['coverage'] = dict(ice=float(m.ice.notna().mean()), gl=float(m.gl.notna().mean()),
                           queries_ice=int(m[m.ice.notna()].qid.nunique()), queries_gl=int(m[m.gl.notna()].qid.nunique()))
for wd in ['ice_work', 'gl_work']:
    for f in glob.glob(f'{WORK}/{wd}/*_in.json'):
        os.remove(f)          # inputs are reproducible from the rows; keep outputs and meta only
for d in ['ice_site', 'probe']:
    shutil.rmtree(f'{WORK}/{d}', ignore_errors=True)
save_summary()
log('done', json.dumps(SUMMARY['coverage']), SUMMARY.get('ice_meta', {}).get('pred_per_s'),
    SUMMARY.get('gl_meta', {}).get('pred_per_s'))
