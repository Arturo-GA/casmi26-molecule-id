#!/usr/bin/env python
"""sigbench_20261202: ICE+GL scores for bench candidates (shard f2, CPU).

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
SHARD = 'f2'
BUDGET_S = float(36000)
THREADS = int(2)
N_ROWS = int(11366)
INSTR = ['timsTOF', 'Orbitrap', 'QTOF', 'IT', 'QQQ', 'other']
WORK = '/kaggle/working'
SUMMARY = dict(shard=SHARD, budget_s=BUDGET_S, threads=THREADS, n_rows=N_ROWS)


def log(*a):
    print(f'[{time.time() - T0:8.1f}s]', *a, flush=True)


def save_summary():
    SUMMARY['seconds'] = round(time.time() - T0, 1)
    json.dump(SUMMARY, open(f'{WORK}/summary.json', 'w'), indent=1, default=str)


ROWS_B85 = '''
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5<Ho!1{#^h9gCnK~hTM~*AmnN=D>)?Jnq8m@8}k$AE6<}l4fLHVt-L|)M6rP3FqhTTS?r{Whm#CIuz(KLe90P@lr|pC
oBbg*9%dqCDf4ueSYcGBl2>4U-Ak_Vn=|C%`ZT5GLfNVdhnbt@h6r?S%GLrC`SMUGdBiv*9vRYR2u+FFv{i<QHL#R6!X)(m&A|3sk0ceTk?ro?&8mlTrlL^$
4YrZ?(I29dPj!=x5gh$Qbz}qcYFzU+F)wITV63@`F256iDJA6Eb*EGK`|cE5GsT#@FEB`ssxQ{-a;J}n1V)3%xaV$i0eak(<MCSGI7brS)}s|W^WEf}UU5uH
doZ#gk#i&^FU<F`!FD?|-~6}XV;D?|`1z5S+&aBZ4#|V{MKhS|C6=YseJX`SV@mSvVZ9_Uxvb3pWzB~Y$+!=J9|1MCsPWU+Ihpx&p|Gq+&eg6G%5+EsMNP9x
#Ih@9QdEz1W@o5Z0$UhBt2F<L0bGX%oRPKV#K+eGZUpjRw@?U2_%>Qg=6<U3JE9jSr(@h~U{4j&)aCnnXl#mKf;UWE1A-M*N8;`q>NV=OGJ+&){(Fx;#47D=
DmhVsoRSep=NJ|LN0V#tbUON*=#2M3ndAvp*yVjly}+Ef0k&iWptNMy)RwWzy_vatWsQvuf?#0@r-d6JAQ>`qCT&R$XD^!{y<5QQW5Ri&*ipGbza-3386#MP
Ze*|ob7;>yd+*nG2Nd3Ur)}qD>t0tr8<an$JXyj{#Cl~9VCHfS>v$Vc632{4>WWwFsXG?XoTg1*X8B7b>=A(MDDp@lOY0=Fch*d%>Y6Oe=wDDHr@$Wv+|fp)
ffLQAk_qPmhT-iLj|4kho}ARN5~eN+ox)9W2~Ti3j(sP`7jF=V*fe+e$HVOn*6>e$d6Jq4;N*u>>F5d<M!@D*PRC|2GT2U#fAHK}Wx1|3bEoL?>cP73Yyy+;
%*61#o^|dH$zJXoa1KL>!&j*yXw*%3_Q@z(2;bk)Qbl?mH1RdEvv8Ex)V!0~(bYDNPT(7{V*au|0>FwWJIzl`jkI6+8LgELZ8h;!<S!PGOk;*)SprdhK-2~i
z)dgs$EpmhRX6$$+4gn@tC9=6xz{%><lE63?^8buL9~a!bo5#ZDJfSp8+mif`YptO#qN;@v2Oa`+LvH<Ny;}(2(Z{rp(DHUSUr%{3=DO74cfUAz3>D`#eRHf
;ZkO3`BLI(@~&uY{J+13xLCW2m491VV1qMBbYC}Dk9xn<$YI7ILF{yi^lNfJ@-`_ZE>b^thES#f#&2o~!1OjXz77(&H0_e*e;@tXC<HppE}p!;qm|^=qsgnu
4)Svl3|!d6<kF;hsgvX{LHM9)r}||Hd%q>54Tloc<eeU`zN&061|c@EG~P4n{|6uJE824q_@P%VPr&L>XCU9GwMA*v%VAN)JjGoYX`3u(uoZMm;23uEedSVu
Y0QSpPgF6p_12Donr(FU%VFYjc!RMwaZ@20)d61j8b*pKL*<0@XGdjv>9OeT$>CI%g<x-{1BIV6AJbx9+CK9H^$fBOB(_WbHPori;Ky{;7Pad6@s4x@Yu`&Y
Ns-sD3ay%Q7)r;<8_Q{w-O;HL7fCB0zO8!e-0sMXW4=V$Xr^=-c@o8D*(O2RBc}R77Sf|fqI?}mhKbQ{HN~~xugTwq3V6TsPU314{Y;C5XV=bssJU=s7s^QT
gvy`0R8&L=Im%S_;0}P(Zl4na4-M;)4zw#q3Xwn2@RCbvT%sM^l^(r<(@S3_O_)R6{gI;_6jC$Q|23Oqa6uj<n41aL!jb>u-|cdwwB0YP^zJ3WZNglsG=O4D
vIClq&^OH#B}u`~@#C*H(a!|vul)9*7lu-2k`sI?SPbXUl3>CQbtq+*5+xDrraAl+va=Xp#zn)^<%(IIAWdY@IL#7iN|La21A|+HwuIrvj6qJ%?d|~`W)ly`
^jqLy$6@i*x*E@DbowB-k9B>)8&e8jlLal3y?ihyGh!F^BYowpeV@<lXRHr#XS#C%T^?BMk;I_a)v%#e_%|Nh(B0&uIQZLM&};937p%BvfKqp6Q;YRu!_c04
cqlmz+POxoE+w+4D5qBipt8ot4UX*7HauMJa$+fe@Su(eDsYHs%tnaMdPpdLRRM~uQfgf7oqJl>VVzTexPKw3x)J=ObdnE4(v49l+}ifmdfB4&-iu|*90TGs
{FY7QsoGykVxoZ*QOJI_w15Co{3=;?_}C30)GArKH(L8=x<L5Q8+<I>5+)HP0Ov$RJ5skIIvpW@yGTN%=u1Ie3F8I7%N?HZP_)7(dAh?CHRvE}8IJl#hf5(v
!wwX|d|jG9<g97Pt9WjX$2lua*29pSq<LOd=42ywb@JrZ|93xnP!G!$R&lmTmw#(-n4x-fgBHP?7hyt~<|}?Ho-EKx{?bP6*gJhzKzj+bsi1MaqsDDIId=WY
9aL@G0xFmVH`H{ZQZ9g^ka`c@@tPW>NcpvHmmywGzIgT5v`S<>f;K^_U281ur3H8vA?r-1ns%Q*mtStV77fcrW|N`#@^cYoE}2w1^2xM*qOPDaDnbH{(Uzc~
;G#Cvum$d|I+11USl4c0?kO3+VN5UOR$g8@D#`lrN(ve1*G1QXoHNnaIuxqcXmj<Qyp!7WuYINa5i8t}iYTI#9U~sLom8-xN)v;1od>ReujO0ME!55Ga{IsV
04n9b2k~A?+Xxt0O4E06UkuMsq2zXmBOXIBRTtVMUJjzfBG+yh%cQ4r2N0P|Tc;*^!H~!~=lSXeXEtjb)L}qpBW6ceszvSoQY5*)n^v17!Wj4^*b%q@JGR16
4Le+nBI3ILa^{Cxe=tj$eUfy$-9>eljUq}Pmn(I<Rni3@&DoFyLy_PYFqUJCEr5M|Drhp&+4i94S20?$6{rhUWaw6Xo32R%EPw4Qj5oJP?$sto!7`soIA#o)
IZ3kCS_{fM6CRq(PzJ4eute$3X9I+KaP5?`Tqd?ZYacZV?JC0RePs|)Tg_GQD!!DDCDHZravue+am`skNz7M=1rLeMP6m1iWxRbl4LHy%ChL>#8ydeUclx`*
JGV?DEuVD<s-+b2n7x%mF!)_?_s_uF5}2Lsbt?$jg`-%mrM?mR=2TT)x%$Mi=v<%FPr8$f{W-1lYzCFcKy#2r@8t5!)89H%{N|lbG{*S&ec(__n|<((JV!{I
BLix^yMmrx{VA^)R7hQ}I~k=mC>AA?v-u#wt^{k};u!&7T?77~XF7J^GvkVd+VFhE*D|d{;(`-8AJqWyHd@HV{u6Vhjx3hmk#Tj=T@ui4JFsr{y6d)<Qec~i
zWCCvsX!EeT(&2Q`g=O>eRa#n*8=}4XvVy1g}bESa`P^R9fb~6imgIyVQJMmdXLyMg)p~Ctc-Ge{Hj&EX%Z{$ZOJ4(j5^7*y9GznGPyS-dT6_MhP;Xn*S?wE
J4YZ#QrYjoRLFFfumnBMd-P3YgXfRS-WRzI3D(dwQBe)P!b6S2&$!Fj0jvw^mKUiG%`_iqqNJNqC1I&+x)CPb)9JT02K~VB7IAqqWaAj+JE%2Z4)+_yx;f%I
gGAz))XwpQ9m|hZ9ZJQAx#6^YTY*5W)SITnH&`p*c&Mx+V&)dg(`!84mh^Ma?K89#HU29|s3&CepPi-UWO7rxg<sxTP~s6M8ttP9V59n_k;shuc|bMFNX7Gq
IU6Gjao<+Glf6+W2^Qb^?EjRBf2KP`>@sQHf|04P>gf+Z-5GQhP0kFovu_ldk3k_YWQ*Lvk%o4*^{V{bnXGn<DHhR-fuH{uq!rJh)ox<73FH6)!SszIz<IB#
elZAp<@5lg7PLz}lcsJjA3wR;32!uWEUszWrvf_Nk5~ru;Nejrx4*7kKcWouWWZ4(R(;18MFoT&fJu@6iUr24qB;ngCeZEmSViRT7kf&d#xiBqq>1ka(Q%M1
)SBZ%f{BV}-;zvo{p$8*LjqkipnAtWP82tN3^CCfFhuy+ry%b7!}C%5%qB~|NOR<#w@;+Gl`Tt|I_dbueRZhMT}vOG7SB<&)^?N{klhFXCQ1)`gr4BONae3w
`U^}2QM{5>b(&@2{H_CUtvu@HU!WO99Ljh)QD_39PRYd~S&xqGloEWk%j^}Ou<l=f><b0q=yjqdw2^XMr4xFw%?EYtGN*f}^y=#V#nIUp_XI=DSf*ojgn+nG
Q0GpRl^A^&tnU&=LX`zyHk<49c7n`G52U)k!Ddyv(+QE&jQlPRwohVZ`NS9fDJoGcD#MRAi)2+@PP5wd?eYVI?Dg=tk0l!lK6#IM9AP*Pk2`0C+IPKRv;MxH
0ine;;*3lyq<s~BtKn~tVEg*XW=>(DrljycH|6H-*2E`CYNp-hd<b$i-xvyVP?EyV`({JM(i;5z(S+JR^tk&FMP}&a=F6428)>;`LAEBjN=_GvI+j2dc#a^*
RIBj{NESf{>UqfD`w*Im%Odz&D}$=CTM5y^FN-CA>Kgc%$NH^`2M3#vOIh+^Y{n2>`LJ}3^PG}UU8lBRp5p61qfhs0Az^0J!2B{XeUge{=fzyIG7cf&#slBy
fO`92awCFP*7B*J&nu0;4XnRX9!yy#qIU*nc~f$d=i4fHwbC9>pfJzE3Xnz|;P3b+5qr#{Rtf_-Zylrun)5J?sEk0aLtWI$^9n&FPH2gi&C}5r{5*c5zjL8P
2k@}B-9I;S!U7sH{3SHs{~*B=X=F-3*Q$6F9gsMtInHda3c=@0pt8Gpa_z7Y8OvFftkiTscQBwe7F4nQ`$6#4uP$jFdFm}6D{unv8r9wv*42kL6x7Wwb-*I^
@sr_zJ92vYs;O_ljm{W3`gm4jUoO%iV`}^sHUmqx%gcZQ1T;77Ps<ER9d;}hIoU28EQ9|RQ?KHAFJe2#Pj~g9PJN==3v`NjAomA|&0+=>qix*u!yj+yMP(62
NgMbSQ3-70JW_p;ljHW`;X<%naI#0NL=DBFqz6#5LS@}YS$D^^Tk&v5$xC}XXI=xL<4;=S7#KVk+ie;Da1!3?4UqA_6{b`8L`G;<H~ZaDKd$kB9Ty%&^@)P9
>9b+GjG8t$D9y5xVF$Dosf<;;A)n=92Ag;wf6^V~RnuT_+G6SpZ)LELX3)i89KJj*jUkMFEgIR-rk;V>iT&x?g}7D~noYAE+&0C4LAzRcaBwQ?s8|XmSNgSc
Zf5#Kphe<c2CQGa0(FM#zp<PRW?$%x<5(?_ZK7%Cv!ayPerJ%LNv_lw?-P((<Hhem>S;YZgsN^7`9@8v$#Jsbz6HjyvGtvdY+3$5!arYUHOF`Om8l$Y6&~`V
PS{CG9*{Tb1-8ao-@Fb@S^*pK2PN{&ffq%Y|F565|ED5$)Z!&D$%g+=tQ745FSxFc|3%ZjIc6UU`)<VlwG3+4MuJstnOy3mHM;|`682a5W&K$xKhmA(CQG)j
i(4Nw@6AKBso&O$Hs@7;QJHlIF^rhRZ&LyIqxcX#t6-X@qjgnbt8rR;CaV0y|15oejppZ-DGxsi7um($5d0@<q(E{aC}-m9siAUfB^`djvx*xKfJHqAubU4t
s_^$T;0)VBM~?Y^<ZY}Y4cMg>?o8o0h(`)ltGO*HMI+_MlZk(e)>%NZ+$NWt@vHAG?49I?B%{|*4)Pq)$ze|4v#V`I%x_Zgf0h3~W(ptCY0_w)LzI=Lwz}Oz
QjFHDj;xaHN0x(T&T>a{_Wkztk15P}5f1i`PTTQx!$tF+%|I#%yTalB$0s<`o+bqTn#9_$8AAuR%x!mcZ0i{leckFUn}P3-iF2e35TgVm)Y~(C#muK_H>n-q
rFj(q%U|})G8f5ead~1#ZU3~3ovD!L1R-%*HC)1YIDzW~mQa|wr&ZAPEGw&swIgT_F!4zGzTpb~8izeTu0YoKrIp0{D6t8koN+1_E3_d&ga(;uKY&d#p+$o<
NP!lS4biL>NR#|0Fg=@b6=8!Q$K{zte7f@3Y*J1!Irv?5{0)=AuaH6)?WkrJ@UGN@A_!T-bcpik0sDY#Lj1E@e$!1<e|kGvPxOqFA4fRYjWRIm&{QM$7PN(s
x^#LzPCs@;hE<N;fOsfGnQy^L$_LwoH|@ccFp{N;f&lM<wsn}B{<A{kXkm8NOogp93#@Wg(gsO5rM2hOQ-ImWCI2DIX^|M}t4nj8Ze(w={~s<$Hfg@f&H?wj
&&4NkIaz?|v3&K*{%~%m=sAf-M1?3E&9DLR&frM#N{7tEKq%&9+0?GBt3v)&TtuJ@FWfw;LvrNccFAXY`qR~konwS^nmOsoWY^{rJ`bV3Oomo-JR05S5+FX9
(uHJks2P|O<27aInG`zy8Tw-XKXSU~)Bxlu0a6bp>n^g%i`x7<`hI|?^){wu?$tnl*#1!07WL0AjZ{)~daJ*xRfL?HH(WdB<!dN?G2&1rM_HgnjjOx^c<i(M
55)J=(_aq~RX0>c=!Mk&ORVYO8os)ES(kHrL#T(2!mBIM9A4HmWJy>Lb}#S*bY|?w`g{vHLir%9f`!Tnm+ly5V@Vgn#|aYjtxc<4b?%|juQhzvWfeoyK{=JY
oQ}~Y1S$P@kzZ=k-{dYluYsD;jLo6neO2LnA=-xN=vf$j<dM{QaS%W-Ijs67YZ&N%cW)Dl>VhKE3V2XJz7(4-)`XTK4n4PL@;vf;D7Q|&V@QT0I>u(WYUr=T
*|0f@_O~sX2U}Z*G#CSR^|?)i<-8|$Sv_tLC(T@#$fu$^4O}W{WLNk>S4b>ct*$%<^_6Z_2LYgG`$hrwYz7%$bt|0Kq3pZ89D;oL4|++F=NI)&A#U7qK8kO8
Qbq9CC)r-D_6`XATRPtFoGPIS{eQqZA+#P$1BKjaHCAN>Y<cp1NGvm+UDKOB)e|!3Tl?5tPqthE1hqc}SX`se(W?9rn&0Ln!@H4jIaR<U7M0sh$xPO5-8qxR
CBXlyKa)cRAp7EBfJNqz0{bN0akW?~I5XWWXQl#lG}IRC`v<5hN#hCPj*USjnB~jqzMLIx<$fO57oZl#i13~6*5rMdwX`Crc;u6F>bN_Op^suJm>&0T1I=d8
0k>`~{_?JhojBc@qOL$+%Km~vUjuO8C%6cF4huRq+CSx;1N`jq5>n)l?nH+Mn$&>!el@Zm7CtfHU@)MPvUX0Li04oPc|G{dbEq@o52{35prO%ks34UYS@786
EgU=qo&>J`Yb3e4$<11wPE4Sp{qEbSc^o=gShShHS>s%DHvKHurEakJpAfI=hXNe&m5WT$D>%x!x^G?AoRr!>AQg5-w96*+LINLuW6Oorqz(b|U=m)eMIgm>
3>i_odUUhu^UGBQ7Kp4&yO3~X%;Z0-XHb#LY*vS^aC|26r@lK|K`MCy1z?Pa<VwMZFACo=%iQ9Jw(0gL^mBm4#r=5u)d~%RG~JNZd`1Akbaf0`U!uH=`1>h`
Xv#^PNQ_K-mNpu}sNkqHKfL|8)n>n3oA&%I&5NCQb`&qydXWM=P*5_>^tQ)zi!#l3yB1<cnfeCdv&bU`jNwifg%LiaH~8S9l@9<<1W}4txvw*KXWa*b&zS(C
G(3yt$6mHrI0PbU3ncB|=pYb*rY80&B<2n7#P};y?-(5r02ZX>F!?>&1{ODBqeF^Bm}-ufB(}<HKJnw-q`vk4h*-EZbdTpa8`;o6Xvc0(q?zBQlP#Jk=_MH~
H&C!8r5!3RwLCekbwd%TSQ)Aft@sLC@vd%CVt&cjAFxAcc0bYf*yxpx01};j_AXYc6~+!$XiW?NIwrvPR(O%5XB{n39=S@#3lnh0KbQm-BN?i!*R5lClO3MI
%4kW>4v)Yi2u+|fh3s1P1CW=fAO3ZLpzH<0L$kV5>Lay|agUsy)cA?>5z7Q17cU*PFhUnEZ7M?@6P8FCRMyiZo1uW{^DVJ{YB!`-i8q?NxQ!NWgm6|Q-1#n@
j+H>?3X#GA<3Odgz;sY8=VtxRKxI#tiyTH%Se%BB990|K`*&o=W#iJgHhrMNNsQedbv6Tq!t}<>R${_`IJQQao^glMrW;NcPN@VfNxh<~N=$WT;DlZRb#~b>
+?VDy124Zn2M_nrvb<$h2aekH+qn7W>D}A2r0~?H2Z<G&4~p1af1O>S(8>JRT0r$O*rP<_0f&Npb9vq@DPt7*cR~XLq4D2V^->Qs+L*-bst9!<lD@??I<i*L
46Ctqu_h+_N>r9L2;2G^w7ZNhlSP;+i^;Q+n$|ykHt7@umqMZ=rPyGtTyBmVJ#ra+BmDW4Tif34%`Lk4lF1!Ev7}WB03V=rjJ$ZDvQ?e<G!Wh_SUiZoQ*ygd
bdztCN;1#>13?>x<qPz*(P*QB1bJTxNX;icZU+DA_%!QM41RKH>}`BA7{@hHDMz&EZQocT0~F6$Y(x32Io8`oH)PcJG80B0s0o7OH9db^HOiprR)Oafeu`-y
aY%yE5=sl6q)n^#&)vpdZSs6VM=1=qCK_Nwb}SZr#Yfj#)mPeB>I7%h(Onn={*vu2DmHF&0F6<cUGGf_?fSb9O`8k}{7o%hpl7&nl75LtgCccx{X?bIQmo!9
*Gmo+^F76%!8Rk{zb)?e<e;~|7n#)<gReX^wdq6_PxTX(*#makB7HRHj8D#i7FHf6<y9)5b@2Ye)@B;_dnaFO32eeXAbJX=ua8RI>Q_9f?#ppH%0k8!L37cD
&aN`r{+qDpqvAmS>#&y|m&JVVGy5om1~QI96>34$)pD0k7Hb%a%klpGRAIRuN{p_4gNS|rr@<Kqsmc%l>s{7VN(_*>5jdv`inJID-}**{#k0W-2HQ?XtFL+u
TJRE??B%mRCgL(y&oUwAx}0~PUtMMZL$53L<0~|%>ZFTC5B|xLGO;ZPuR?pT^OiHGd%`{y25ICWF$ToFCA4fn+dQIo2z*vwo6YiCPGpeH*66uW8++JddCG)(
yZ6Us-nw*P)JDrFg(c5|)yUc%VSI5A75*T#U{vs082v1dVDObiyKCe)#1(eNns20yGBnsl@GM<~sUwc=Z|7_$=%F-cvBeSr+e<zmmDcm~BSw!Vy?y5e<nAW_
hLG}<2jK&85r6xO9{%R?$Od3ht-*+$7U-*DuEw<=9eYt{0+ba7cph#v4)pWbDNAM!eJ!}031*4YT}wX=`S_oCZI?VlS7|u@<C$?9pl`R!g%A{+assCP3tkaR
Tg~(-g6lTxOb7Bz>lXJyZ%lH?lMYpJ@!RwEVoCPHpU7?;crO3;ZjXatdQHZ>KnU18RvPAig6G|m8o}Q#nTOkoc+GE+^|hP{qLCj}_D}+2qKWRSC4Z<$?3=5;
ZlX;q4c`z_#s6Tb=Myz1>!B37r)!=Ob<oeHeA3Nzhv>4199>W7Nq*|R+66Z)iG!eJ4+!r)|NMOi#<C{=NaC7-pBoQcS4&Y1p)W87t!R|yQ!P8A&ifoz)+>Zj
4@Q9@N!&)!O1#7!qw2uqFU<=YSGcf-Eq7f`bE-iAlPV=GU!M}y`oTGi1ontl#CH(}_4iuie%~J-sLt;az;8&Z+7HGo;s|i<dw0)hD!6LmIHBV({9M^&?ZnIx
vOA(GI=m!`-n{Lyv2zQ>j%fKMvpH5QPPj1{tZ;Un<)ZuhB0=Yd!N~ei_6at5rV@OD&}-5=a_~GxX2DVf%vPw4oGa58i9@t`O>{ZGf08nk*d(h-iT}!wZlNX-
S@R-#{EA?h*j0tcN)sFg9~Yj)S*?@<tC4eRF80n!Ze?UIBDT^*S0mA`fRnPK>iy{(Y-gILyXt%cPKfnOJ^*gS_Fgj_RU<+i6LWl%&R9P1N;xE_)1ZblgnNpV
q1qH7O5s}?#QE3mQ=M6|fGB$~WsTfY9#Qz>(0m~d{*m55V(yrXuO3E`?c?K0CTMjAS{)qc9iu}n*NB24s@w??ZE-jkjPt&U#yMcUpkDSlhvD*RJgpAO(T--z
RIq&d5TV!1^58jD*9=%i3U1|D4Sg(-g#I)#|2^bhk2JOPAV0H(iDe~1!}a3hXt{m_lLdadJxVY10JJtqlO6vG1zj50VTe?5@wac&l^zC$xVq4HV#>M;JixTB
)f~b!`2MP=<lFg57}(*n=yM#tq^<rs3=Qr70L#TqVj4a^btK;zoQHraw5bTF!S0~U@sbaD*KXLh7Q-W_ONqO4uF9+z(0v-*)d-nd$5iwDBy#s13N{~e?dN1K
LSl_|c0ZUdUIC-ohWEdRDSyj<^u>r=rap-luI&6@lg@loZQhdZ<sk4=PA+0j-q(LZ<03P4x)lt(ji81<D50w7rY;Ovfndt)XCd^3ZDggl#x+e?4uvZD2sKmc
>U>+Dt2qOrgwYtB`0bdZJz%n3-N;8bz-vm(r<f3GqWS=t?mVcVJf3{b2&AIx###RN{!3H6!?8gkU}}Nvb4loaY&Xoz0cw{qk=zL?9l`K2w9(bWPoUEP@-Q?i
CInYavyy;9j~7LR5d@%1ew|+zj`=(_8kcxO4Hg7!$eXEiC#NaxAP?*Z%V`rsf<=<-2NVTavWly$fI{(QUm5|r%!~hAY~|wFMObQ}kx+MWQiQbjlB^9v2?may
f@f3N+TkJdRAZcUeQ=-87OiGtZO&f&h^cdIav$T=tyttB2aInW7?Ka0Z2!yGSVO$9(X<ZLKCy3g_?5ul(3-A;7+(M-EBK!&aCE2K8<7nss=<{Eo~#RA<Iq}A
tX<|Y3Lb0*%a(=8!flhQiYJMu4Z_J+$0>UPPzqMwI^t}g#`kT5%~TKIDofg1!w;}+R)?0x&Ky!NM5Z%=J)KnS{sD_5J&uYSAw`2pSis}mkrzYbg?OJidXZ27
W^C6J`HJtas#!s&+g#_v*GX?tCEt0|BCFsTY=+Z;0Zf_V<z_^gzrAx~3a%H&G{Q}sNqE52YHgYz7@L{`DE0iHza4Wgl@k=m7c%R0T|>og9iaDic058Ef@0Y+
Jo(nr)~$9J>LBaoVLk|z+0XSXgs?koAr-YIkZTV0!WZ8*k;k&&-jSY?i%RDbRw#KL$S}>gC)<#4ifAhPD%MwNyD^sXXVA9cY~+E%x*P@h*(9cQ=qpJ?s?VQj
M5xh}!yJkJX*iy2Y+qo><D3$T|0eW$4O7=ZQV4dA27$(bqC_9h<r=KBF+9s}68THYz!O#mI8aER=LLq|mzi(ju%_o&_v_pS4D<7bzoo4h!&#N5GP~f<mCKA8
#=nH&Z<mn6LNYK<B(z#tb-gBe!YE5Fu`gNlHo@T*70LYT&&%X3{G{a1YV8T{O@FRgjNu5?=c*rl_(hs!O%NlZ*<<ikV{>3#w-!!4GnhFZ>VP@ESvcvK!kd~b
gmR5C?2G;bx44sePEQq)*?Uh$S}`)>WG|c&Ukiw6uE1c<#vcP`u<wLtCLo9{u%O8V*#S@3pu{u1@5|!?o-h=uM7gTOiEHX73n`<#cK>|8TSzbEK^x#VPf(;<
`#nH5D<Qn;u<X`cgeQz;Z8MgWTU|xR&vWX8)n7>eX(GFX9&I|*a8b@dP(r@%S@Z9C;k8yE8$<R>dr`!Q`23o%L;Wf=#%V39Q}Ji|XO{`F31ylw(7)^6oAFcM
ib9Z2qC<|Qu%hP9)=@FCHqb>D`7x%IrEzX$QcoIu>Opj@8DJ=O9XwjPFlJmUenS>#HFem1O+D^w&(4GJ+FYN^oi#e}!^et<Pwbp{8Lrh&^{>Ffg=-;v;nWbB
`Ggg$PzBbC8+C<bx-u>4g0^r`iAMr*&zc0!VU9Ii$c{gk_1cH&`W_br<Lwi?u)0p2GE7^7tvf~p<hFO03S_N8y}~rpKsyqQX?-wsl(??5>?NGaH_DEg5FL2$
oy6@=AhM5*Tv(H#|KN$)jnjW!uk3c8Y6vENK48b3a$$gb_AlJ*rwuCo>bq_>Y2)I@ljMjW*@(O2n~Af`0s#6JDvz-9<EF9^2Qy#zk%IwR=Uu6xc23-{9yX(9
lbWu4qntB{9Nv27Q`LS@`b2tjj1Hj?qG~{y)sUx1Q{`bwD?NiyLy^rRg;jbWa#$666=ZkzS+?^~PcM<<CgW3gTaa7uAJWhr-7f@mF`FH_k!<to8o5t_r=}T(
84K0I3Jk_Lbts^MQt-6wrm7sw<FR4}Ccd-5Eds+~DBs^q*c2&*G0$BB^ueiT_f98SA6i%C(kx^xM1Us6<Ky~;>TIQzUUXzTd?0v5XIW=I(Lp|4MBEppT*qBr
^D<>sdDok82e<1YFK&Av30-OU6ptpZtCK?qj(@<Bu)K8{&ZuBYg2V2(>Z&B=Xd^5rx$a{$YUYr88SBW+o*aGAYQ!`j#A8W<+%}f5DVMdC`|k!T$gwzL9B2d(
&hpVMs&rcBctD3`!Q#~Ky8wEnb+CR}bCygkguS2)YPo<*ylvhv+>%Jvav^)f;8!gj>$F_y1A-9sn8F$aYJ><~<4O&j1myW#vqaA3wH0Ia3UX$jxEWB!UOYWM
F!l(!VtfSI!v)RI#OaJby`de?+GbY&4D3!iRAbeSW=Xx}HFWXRGsn38tovugSx*5HR@0g-%-xVQse#dcp~n<5LMS&<`fIvA>%t|%#H-w=BJ_f4y#!Ra8AE37
gyu|nqPaF0WkKO^NRbzIP9M76sjX;7iF_MczUd4fT{;EHp8P+kPLAB7yQ>(j)%P)Fae@EkdXN*B;y_N{b@kq5G2G7X`>&XLksr}Ie-=2D%C{+)MhFKCud6;{
KBQp1qc29p8W)nk+i!ND$RR<*MV}^1D%Mi>eh95WiO+`0#I?KEXZJuYDGdDB_t<YkxH(<4;*P#N6G*zn<T<y%B%Te;OsvwVx)s+WCNMhk^1BH?c|{S+HHx;S
x_h_@ukc=^SV1W;nACKHJ|&;0w10SZJ_nyT`0+CCe%|K7_n}TM{MK&rQ(uWth$JkfIAjoKMLz6v1(HXSJ>CZ7D8k3`YPu3g?7!L~hk1z`>tl81yG9)tjHJVd
;#aT&+Nxjs8h+ml2ogUiQLvj2D_<3x0&$7*Esh_NCW|H8={EpjH4)1xyxhdU7V1qb#ssWe2x=)o9iSXq!}u3sjh)hte#vfl|H09;6IRf={TUyA4O^%czuA|t
$>{syP{QZ^25Rn!`9Ozj$Qal1(LmMKSk#6Vw=8?}XcE))wGXQ@E0RdCJ!EV&lUIN&*Y3Sa)YPQaW6Yf)Rg_l{QsE45lrCkEdma^3JBuun_B#<T7qKCLcodyt
u-AWLeN}h!Yqi#LjbmWtes8B+baa@LY7;|`3y*fP@$ZFoWvqHxLVeQ;DWJg)4r!4X&~oaVmx{f5x`gezTN+p3fx#?GyK_&CpL|3r^#WQsBD-*1zeb&{q4&&%
bW(MrhRdF|24=HzA=8>$x5bjb-IEAr>Y`au^Em9FPNzpFdPi_L+4?&Iab*AGcVS^2_vd55@#YmMzRCl62eTF9C4Mry1pH2onpofRb1mf+g;uf@_5L{lTeZof
Y(*rx;!`?>7*`9jdYXlo42f=87BlxH&l(};Ky9HP(6V#&vWoukpLt^H!;H2H8BlD=|D1&QTaJ{TlESEDM&;A1J}chF6(vuxL{X9iNhj!X><KXbu8@)|M?8bO
!&?|-{V}FU-3>L;*^sij;iZRAb6}If)H8bVRj+NCs&C+`66&Mca%Mx(D7Te&><nKj)B@jAqTwYuI=78z^Opw!>6(zssxdMMF}TlmbYBUqNHx{z6a1NvG{UM7
fs`5(X<<1YR(*?faI|Oe;fi~U_^iSxh4DpcyEmGn!Ckd=<~JxDw8cIcQ^bKQjNy)r-7WYz0Gw<FQVv1JgFWXzrmu)gg8-`Em(I<ElJXywpSSkk1iULzE5i|9
oyRa%N7l!eT02~eb`^AMojR7uuJKUCtCh2DrvxodU+cbZ$rv5gX<Ys>g9)89?rVtcJwP2_igjo|a!m2dI0B0}&lrx(gdM-pmUIHIBsS)L5j@8czjN!E0%|1)
Jm}w>ztEWsW&~)Cxcqw=UyqU2Vg<}$5w^?^ttmM$JD|S>g{nG|C(NW%O^v;^&u6oP>NOsf>U0TnU>!rJRmY=~-x`^JB7u4>YDJX5H{gTu1Wf#Cj#8DDv1}g7
RWI5!@W~ah7ytEN+QJnt%MLN|uXOZfD4B3Y4@VUzE5+;pl>*QuMqF)hDqV?l((?)iE%!;PR9x?6t;IFuxe<^j1)(nBeGty@tlLMR$>1W4T_|Ki<toEX^R3it
VQ3zOJZdM)6C<+~%p3t`zaaoeVCf;GR}z(2*-yO|0)jnE#}Uey6jdsItTjzjf~3x7KnID^aG9+mo!r?lxR`j--NRLX#?oA4ERW*Qvm+;S{8cs8R!qe7QCGF=
>Hp5`h$%tbtr2*NPanna3BjS;BPa7ceag7?nd~uVx6R*Z7$x4v&~k3vy-J@N8>Oj+BQ3<&ds4`aKKgZ>iJ$&~X@sG!qpNMpqgTHC%bawtcs7bZW_j>A(8TsM
me<&U0fjOVcrht(taq!%XbzJ+v`bBH+^=6PXr0v>x^}-ypxP>v!*%XJ#Oe}l5Y=o$>VC#K6>kn4F|)y!+umQGNiTOu6g}haX^}P{d-G4UAuiAT%U`)=OfFwX
o4&jbBRCU8tc3e9$wVEquz_8U7NF_8T-a>Zif_$<tBHO_I-DTR`G!}G$hD<3Ov19Lo5@qi%zPwp(BU<Bs*igMayeLT+AGvi8K?Z*2MKFa8+UJD%d_w(q4xgO
^a+8+5dBD^hq1nJfWdXSaw!fQt@T*0ONWTESf-Cn!N91U?pW16){+Wog?mUZu%IC8C3epQ+J5E>pBQJey)D?D&^JjLi8J)YeN)X5B{D-D9$Nu3xl>x_xD29m
4eC)@!vJsj6EAs4OKuMn&?1zpRZa^isHOZnDMQyGXt3yqXdlO!0N#-501#}PUnj+^T`WrGhW#X}i#aQk-NbeH5$Gwf<ooqQe$xkUh~OXB5$h#&7v}-3lN@&;
fyiX*gD<ZreYJNkMpNLj8qx>g8Mb6;dFt)h7(zTkK9~L}9$`&yawC5?Q>#7Su|q>Nr0EYvQEwr`<XqK0C@GW(O6D-{C$dpjCkjA53W;c@1Dyu<-~InF5?5C<
r4tFg^X{5wo(%RElnpTCV=u-+OK%5&!BvXq{IWW70kbfY|MBAOy}<aZY9y*y)wdU!AfR~VRU5Xzjl1o2>qv;iiM!;d`Uo?KD}xNZcBPgFdd<>?v6-Kc0!z>J
KtLx@ySuP1+^5%uigaP4J~~d<#yFI1R|HcXL<Mg*Vr3xAb0j-vt%5zj%i0!nl6oKaEXf9vkDio9j(>!R?eRSuneIeSy6|YOxF#OoFWz93qv1&UFWQbxSJgml
`v34Lnrr1A!mF1)2h^PLV?}I^768{e?ByBAlJKPq_Wl->HiOd@>1W@w{*&|bUhJ>6lp;tVLNg{@7FjjaLLsIm=?Z*-$=u@;euHqiUp%Gj#NGIfb~-csMi+MN
`gQ3#XsF~LtTYRNf)P?4Yva5^b<fY}2sABRG4+?B(Zi`RUqqN`^RX<K_f|cqI%w2kBV|!jx9#{u(=;m6n6|}HT?d!9{O|ONfn;6B8xd<nPLD<EI!kKxHFbul
T;QDLBySdt(1%#fz-0dpK*YT!N;|9%RXPehOgJ^0`g~m+o9{O*iR4b@RO)%x9~S71l>$SSl9t0bZ(NlU3s_@zvNq|@<HQTs1U)^W=2?ALAi#!5)0oXDh}^dR
q<v6mHdS_P!U^so@Q{tP=qwH0ssF&6v&EUUfjL{LD3ai3I$-LCFX)u73qkcLE|f1S0YMN!EnSPyJT=-8R5#t{!(9&PBNpw*-^q?qx~cM@k*F}GCqO8S{>;LA
V7)zfKBK5?-lCVTproexquP_+Q4Du?a`pT>gIlZYXw<urHyp;r)_Gi%Ea!as;*&D8(uHWr@S^Zy4|joBcZO0PpK{sc)EI+TTyt?;qPl?gTfw8jY+V4Y%B7Sm
)wXiA@V(jd0=drX#dEn5#$Uown}Q5!UHcT)YpS;GsJu2(O}9(;&kVnUyxbSmz9tX}b?K+9t^H*_yh`Pn39|hakmLm@Rs6aeYtw_#)jSE&rnLNExC5&-;a9v3
m^_#8dZS_CWc6{B)C80sTe;vGDM2Z3m>zmj6-6bCKhDNDC#L1Y%ancb<j>+nrnS(<mtSh5VfLv*5KdxS>77iX1$4xt<J~O{c4komgHt0|jUuP$Fr=PuMCy;~
cOglAsTz1r+NIzC8F|qtkacJP5;b@l-tQJJrG_m-$h-1|^#4@Haan&L3`&`BeJ4@iBJMe$waIPKf7@{C=09+!z+QYAq_0X&H^*(j#MYvCppV8;Oenq{+>EZB
MsuSc@&CR&(h#+Oh*mVlLEPYaNF9$?3`;Qmfm>Bi;P7~do7dG!%K*WCIkSW_I}$$DE6^)lONe;SL7u+`_F`mcFvG+a{KIcj4by<7b6Vy>`~w%A@<Au_^<atK
8)0c1Yxz`w_~C#ZN+S)_W)I(^j$;#C)2es|`p;55gLPw%tscTZH>6p8g)r_7>yaHlZX?M`o19K?Sj5{cq@@F^a<f|Ls7nnbR7)i-i1$TG^UJizWz%{NjRCI9
8m#)g#b0i7_uZkZ1Yi%V$qG`R3C+)>sDobtN9~SD@{G@x`5V<hRNihd+GNT!y|nOeF^LBKAJm2;R=q!Uzd^~^>lKE$#KG3&y>9!Jk+3>x`TJF5<)bUMrSR1Y
3*o=1U6I~r^L`gu_X{QT*iYw;Zs+V+inJJ{{2_fTH;iZkN)Th{^^HcM28VeCIbOF=nBrgvoyqZ>=pH|V4uTI8@Y6%JHGdz;a)4f3-#komI7WRK>UsNvEf2w6
@cy4)T~1oq*F(ZEs~?Zf1_dz&eC~rq9ymfICc;PP198oNg9RhhpnGt7Q1&TTSEfWzk>9(wi&XLk$$&<*<50CZO5k3FWM-@p{zjuTq)&<j-Ohs<V+GKmiK-yw
YW`#iXFJ2PZRRdQs{pr1Nqb=bYmNN6Jpr48yD~iaImN`<M!aL%;Kw+jL5(jk#@l1kCpP2iIH7>O%NFN5vTHsRS^S=o7ER6zbDcj4$4}Zno#v8WgYsZ%9qXGc
Xjm$n@62t{%o0rd%7@CHo4KUumOK;CAq6SjL>taBW2b>}Qc<p^ZN^BHadJ(q$yPd{T&g2S3}^U}9~+4DydBv>dD3YxA$Xnm-Yp7;wIn8$EanSoHEu8hrqLMf
p^X>0i8-KlabNJVVjM5Z8EH95d;VUd-yyuy(eClG3O=W4QNvv0HI-$ez(dJlb4)nEgm|3tHzTQ66_#4jtwJ!BA$I~u1Q<b=fh%FW^G3mTpkeoY0#FcP;5CyY
`{q8;z3~TVY<|P_g~0s&2bcL}|9iS8es5|_eU6h*O8WXPFUrCVPp(s9XW^$X>SdK2R?Biv2)1+aU}cSxm8W$*<C0puz7-1)e@)D_Gsw4kqppKYLhgjII{mU#
yVWk--iu*wd=0T=bOam=aDH@|U!}j@LtU%{G?KqO=jh+6`~7;oxO>r9yM+CzGY5nm1z<%>eI0d@4{Yg&hdTa1#Av6--t$g(Q8I0Ik5wpzUaMo0C`K(tc^*o_
A&kYBNshUCYa$}jD7qv)r0Oy56$DShbOz?m7v1p#X>)uP5kguG(>{}z6-8-jvLN&MQBYsJ^=?e39H<id8l6a;?cEXoi%jem*Ui9B$UmDZXT9vbg=K>cWFP?%
+6=9_`EK-;ntG7L(JsxCvfiR?iqVM5>|%72@gUrAR}ANdD<b5mZ$R5aOn1E^WI&g!5p((ZAc|$yOXqj<QmGImd$BsjKYw4yU<!jQl<11^M;0B1C{RQl`BwrO
FD6FE!jNN1pCe&kOnczAaM1lP&M3X4E{e^?^R&w_+HrJk!P{2^5sA<r*vuZkkJ`W>D;1;=#c*vnE{3v7V$$lyfzV^(A%7|1tI*}kzxe0WCNexF2bv2WMHU&N
FDVb?s0Z3!O95S`>$TL3318Xl2<*6{%oM4)4jKdatQ<(@<Q5eRBGN=vg7H2?PmCnWK2FVW?E-FgMYPHvt0K&N3iWxSg(=e~K<N56<`-q}P>3mo*lRBvi-5a_
A3P_&mdL=^ELgvqCn}bd!fm~pTjm*q>cq14IMYa_#WjKm0hi8uDY9)ylQX^SAWuClFEA^n=UReQXk<viRND12LRDt>$4u_~3<Qe*KG0DLS^o{!DT2KA=@3F*
k)w0R-Z?|5qRmezEAie@X-t^&UYjx!zoV6Khkwn-MS*jK>ObzVKNx|%dcgZ*ywK1SL&FtlC4MN1I5Y&@L7^IRno#QJ&e8cR%@{ylVn*Zh>GAaQ`C<e6wF=$U
p)?2v$9d_G7~zbaozF1ACW4<W|4sfrG?hztuWy{=lB?Dl2%b}GRgxq?F|7F#R_~`ZgQ`bXs8x#R>l*rdl-bpf7V(9L%>%`ZsiknHP<GX?K_+@(6elATq&o1T
=IS?&Pd0(Z=aOgc#BfcF|C?dQBJAPPMmf=Qt6YWZ=e=UGbtxjn3T$EiV4H+gKamxNpmYs&5oSTQxNBQVS{7!5!<AY<7GO$!rw{5gwx3tAGtdjMh$gW`;zuq$
i_*dBoYxri`gfLd%T|n3yBoPS<#LbD?NYgn9rp1_O2YU6)bAXqv(Gz3eb#tu)?wAD+vz`{czg5EN~{M@%U;=6;**&dZ|+Attm5$Lyd++sS1iu;0V;?Z9ryUs
PyD-kH81Vl(NTMXmjP;0w;?zC8~y3KWxVkaoI6D6Y1H~@?{Grj5$gJo*d|ooasIT&_oah{F|f&(O=9(AoBhPdga8~z@7R%crrA(7fS}<ZIrFiNWm`Vc!$^FK
v+e1UR6_v*ZOzPP(n$R=$>2OhjJ3gjN^EAh=mRoeR9HgsFMQH2x4X9tENbWc@BNyu2{zR>P;)tF8G%DC%p=FRm6Jz)mGA<>SETt8r}MKZ%xu=HD?@)K^^&5m
uahwCD@V2S!tPb>d?fL6&DF||ZtObg;|H9gO&4~pknaL)0X_KbJpX^7SyUe4lxwkZX)j{x^CeZ;^uMTKGCtw6niE@^3ybWyFmnQENHgB)I^Jo60Nu7G5~c73
))ZUW5L4^5*F-@=GXJ$1=37dK9x`QuM9U=8W-)tECM^d@KNBkh(9l$^DXKaUPfy!kw3n5I_c;-h88CS;u~r&uNO{!j)T40={xPGv@%IN)!s`r&w=(a%2L6%f
lf}z^_*<|P!6CrV1NA8&X^S=8!FO1rFg{<1X3~W<#%~ENvrBts0Fr&s^!IDM)wU*PSqWc;3dRO<iH0KdKRM{g^%@puICFOed=Wx;AM<rc*Ou&rgk*(t6iUSs
F(lw6KQXs(b}?at)|u4}w&5_AvtG-X`4TozCi!jN!qa`#5+_LEuEck@1_+F%*fNwuc6cZ!+S00$FP-a-_pV}>5GC#p<z<VNRWphb{RiLo=2dVCtVDM{Lmtp(
ndfyhcSBsY;bQQhM{`;LiRB5EOiK7RcB_Y=j9i&w{DLk0)>l;hpjR_}^&CeN;SO&<Pc0nMe_W;c-539hs2Z|6!<=*ry?E-Q+kO^4zgIfHEUaQrZYQ;HRC~Tc
G^HkE(HvRfnHNvH8A~F5(k_zhs!C^`=^eQXer4pA507ULd*ry^?P^_zpk*u8APx_liqx6WuDX06+V~t!ahMH6^1lOE0;@89cQkn~?K&#h*&!FUSug(_Oif1M
EZ;#W=T%5bqv7;WdkLfQ#T4B}5~7y)a3FhSm*3#kirA$pOSjQJjfb-yB9`|ODJ?VJjS!|{)Swo8{5-263`25Zrwgt(Gg~0#X~RbyIkIP<OMYFJ&^KbSc{g`p
jT|<r-Fx~kwAQ4iRZT3C9mN|om5CxV`dH@v?qyo1AidJtgOm{pPUwPm#gU#@Cl=09bzREVg>8OC{);gzQg@`6#ljb~LJBsB*Ge{|VyGr+uWmKMLM=k+@d#Zx
NT01F3@Z{esinpTYZXi&;&5jCI^GAcGjA|a7U*)lgVyrcmnV!3Im@ne6wbcNR6g{GTtL@IqL)PpB4CrdOKVY>>QnTebqwOGoo>G+zM&a2dZOG}*akXrRFi!F
wrskDn}nuPs3`crs^lU<l*}7>!3yI7jZ1Mgh-?!lFu^l+Z%ulrBH@mxNTEEBhyC;J@m}vr5Z7(A)hmeZZtk+qd)3yNnM&VSq}Cm($jiKeiYhZ1f3a0Xvrk)v
t0zd6zo#S9WGEF`^*b3qCgyT?ffTnf1E`J6msq@bYB1`NI~|gy^|B$8xf<SYLZ6D$QwS{e)=fzBLfB)$rn;$-SSA{G%_bUhXcRoUmb!UmR{NCuhwyd&`n09y
ETpFMAw&Jrxp}CUgw`7-Af8Q$BzoirG3_FbmNEmru%&=RZt3$Gty_e?UFx72eK(5ycXtN(CcdIfLKnS*7O7A;6CfVd*^d@b_()_M`t_EOb5fKl0^UF2mOu$I
)$LfR%=RqEr<q^97_yniXIR{6@@LbQ5xwik&3`yjp_xjSFN&}aL_4J>IHr$0PFDDY4lu}*hLv>QI$P1NCZHoD85F9?9=v&L5iG~cxC)IHfQsc;fI!0zO#5XF
(p?js0Z4=h^xsLGWm`tcdc3h9+9e~+$yWRkod<{g!&UiD=KgkpKzg?(%2K89nv}8YVD4K3^+{Z3UL0nn>*nLMC*}OLg*n!+Tg?io-X}be<q%X(&syHgf{cFy
X)|_4A2ObbFY$jW6Z#RlPSN)7Xu?S?+QIoiH?U+p^1B51ouDA<gb>K>C4uQl;t#Bg9lPzItb?r7_^{^Rv$b2MN0V)?n8Bi$53-mscNQmRrsHUb(=;NEgBz7F
cs|-Eos)0%>>yCv)WHvDgrBc19eZrQBnI``a1QaU%8wX&=fHB~GCI|vYQ-;qoiEsFigK-T@oTbcf>GnuB12&jL~XFyv~=#)!<3}ZUFeNSNqg&tmi7XD9@=z8
`A^5df<M!EVha?rOq;pwnOiu${Di=CTQ$d4O*stA&hnx;m{?vilz^;dkWg_SKxO!U0#JKhUg=WxwL3N_j*257f!E-uF@-XrY+C#M*ZhHOyA`Z`^)q#G)|y23
K2ioJFCh4Wd^rLfD`O2GM(qgE%m6bwfus5q3e$qN)vdn)sz&s24$Eg)&IZ`eL6#HY&HedkMAk0zwdcIMJde*q1fiIyE4`-|*{I7fi_$ZK9`kMX1Hh&YkI(pQ
Q4SW`0a9feftQa(I(_!JY>UE~;-Pb(4pD6FEv2B*V{oraTO4kjtu*5!<f>2vVcArBfL$}a;Rii`BY<6VE{43cD`zO?^cFx!`4pM`3<&ho7rajSy|nIf-!GrB
Jc^T^OqjfH;0BFRSn>66>wC1cNS_8uw}?G9t79`a>dkEWH!X3S8UHeX{Z>P@Sa?y!F76A4>^d7N^TCl(8Z!~NSnz!bJHD_-p?V$jfsphb2UPB*ndU6#niT<I
paM3gbCIsN;_%vRKBOiK23<zudkBBA>$<B&oZhWKf*p73@aA|Kia<H9!c<t^`+mAz&?)N@H&r7Z?Z6yVl4~-s!g*mmgFEVcCodqBjZe4upyp8qg22Fkb}T4_
a-SHLT>kMovrW+tzk;|F^Pa(^%U3uvF*S})Z32aPDzFcfr0I_!!kSmsU!pKQ?ZnV0Uz|NWO7<`*9{$5>I_+Q{Po0*f$#C{7>u4=-YgBCDG;(mIf^T8_8)X0P
4$S?a^8=L1^+%oMBhR=vO_S*<0B=1sDZdE~?M$`5+$pIX>a-~<9qTjdr7VCl4B8yGzvJ|QZ8GLV+N1-30-N;25R@1$A)nUIOhhv2HrDVF6g_N?EzzG14$r=7
M2*f_idm^Ar!^xE?K%W+I@xsL7FfIj9p&9>)naADsg1quB`^Nutv?B4e*&>S=A7mOZZq<oi<sFIhJ9I=TgI@9zrbKp-LS!xIEQGq@6-Pxn`e~-_nVU`Pu}<q
cxcU2!IRGhtFaD=y2x(px`vwoW>X!2p~z@UW|(*G^?DIDDP}!yWb^Y|jF>xw8QT5iuDe2lWN~30G9%0KROB5!@P%3nY$}UT3JV?hMm4M+_Kri$^o?GZk_L|z
f6)b8Vx#HLSw5`U5V#B$zo?SX7YB}8LTjy?!F5}J*F!Y%E~6-Vue-az>yCOf_y$@XySZqH-sR^is<HRa8Zh9Ts}V(}!plA`^-2K|>73_^vlnJIhn#XGRMrVN
)}1J_WY|&h%G;50Z~H#ekj^m@d4l0~%;ATZr%&QcQS4Ta%7<OeM9gKNKFlH8nTA<%qZ;I=Q3HSbk((bl>;C@?Hm3#1x?bA<X&X%3#_Rm#LrxI=nV3_Y+QvF1
j@h%Ek^Ft!g2nXxp+#AwE{eeK>@R<7C~lLdnj&LWf3{X7T@i7rd4qy)Zk)+2f`Ddk*F8sGpDpa!WlUVsc^c2~bnles8UKt&AU;SAH|8|f*l6n%|5>Cnu(l4l
UhlAOQdouRtSd%0pCEb@Vft35IOL0hBs&`;Ub2u84tizXFSk_nx;W#s%9SgR`Hp*JK;2`Fb(vsS!7tn9TS%$~2u8+<FAnSjqfVG!<0n>;OnWw_XUTd>NQRBq
#cF)4``@a8fkq7@>}9{6O2=g=T8_>CEsky}$?o;c&nd~5DkKlK@584y$uzJJ2!SX5xl?e*ytQ*PV@C1*aqg1I;UPIDL#({Mt)g)oJhV%Km6aJBZ=aVxNjt=8
9KzY<h)cbDrwb=id9465P_;C1Vwt1z_4O&<#v%~f>=9ZlT!!~u%=UGnQ~d%-tp4Rah;m~9J1NNS`H<Ov{m)}cbXT|h3dELw*~z`zn*NY-{+^{2y)aG<nI!FH
%?d`TAK<F-a!dJoZPbyd%<thc=&qY8cn;uXVRPkQ6s`)auJ&38h})B$mV@8f5ELD0t+BV6K<va0PR?e<NPm(IG3%Qj^@C%OUgryszPU1pzB-oxTLj}e#{&lm
jW>VyaqO##-i?RP0_Cw?CPnS_!gLekS#fVaiSrCo4pM)(F6xSNSvoe0Rj2$%*n(mPhb^IJQlwbO_>}C`1O*MPYJL}-a0N)DbMuFirC=FajJ=L-TUKYN&s8&;
*7ro1+G%V$Wzx&!kAWbp@%YJ7Df74x^5NEe!6xuc;r61pyb||R%cKOmS-L#GIE@dM%Wqp7@NBL4*OXnKxlJgA$e#JChtC9CX8??(h*>mL<|D*|#FrBcCfpNV
JtJ(IY}SpWK>kk`1FN&;&CWzbymy^fXKq=f9sb<>|H*(TN<XzUq{{$d<vMxjqDxFXcPepnpInz%3p$K?^2n=PfgLSyB3&>4Tgn!NOkWXnO68R<@W`$IuNX^=
wciY->^6v4)}kmB56^%p%TpIdB+&|3QYJ{G^Nic$p+T5`y3#Z&5MqPCZhpWrEwn`*zSuIUv89*Dl{6?e>4z6BH15YPJa(I&VlN>8|BRs39H$XQ52p6|v|^EC
4?J2bWK?ozDNbt?<z&m#%ziFTjZt7vfHgjBBAZJg%J%YVZ#GA=C$ydmrEKpX(_lR0!Q`Uy##u@_z*X7Mcha><x)&=T8n2TnC&=*^y4YBcb?LB;d+M<WY)iYO
Qr6_Ls|#hn_TX=*ZbvDX;!_c-_b4RNHhFNk3;DIU#rtWPu@YxBrafMArH!c3|8@s-(AZ{hRiiwHcbycplIwv?x({5?c%~+uScBJL!RAZWAwLNIcT_Hf+qmCT
byjJMDPvO%&otcXnwmpYcllZd?HmE21o<)8ST2t|fIQ+ubHrg>hcp<Q0_VljMT(6T^;%wrmC*(leJC$g?c881ytADwF9h`A*OeVs+Ab>Rl&Db*AEy6;9-4Hn
vI+>F)5K$^B~MU*Jo$uHQ)niBZ=?$&c4kPQigd3J>BLW^GV;T5t;($1CWoq7et8Igk~Q@j4EFPF)0E%kmeA*cJ%Ph&N=I2Ih0L+0!9+oIAT^0KnS*0@Hb!o`
m#fe2MU=j0*rQABu0>Agbe%8;DM(cq(m4b{PfaKolHIp3Dn-3Ak2*x750NHPk9~~;fK#8-qRt_+kWi`T(tu^cTXJ8}!JISd+o8iGE%+Z6&nW`M(c8seF{+)d
N4`*%lqBwceXj>Fd%0P;`1zJyVwqse@lm~8E@1OmSV2ZJ)MiC+mtrTW#I2ARsTaPQ3R>&G1pU@O_*yH3>Yw41e{#gq(AWSHpFlo;p0{Ti$U^mG`^%pNgW`l5
n@e)rhl$V%1E(^LY2|?xGl@M4dELmLZyK8bV07lFjiwxX{!<F4&{-TaXVVIDja^nm4B5|F(gs5VK_3pz?s}(!Qz)An6Rb`w;RbzP^z4?gxgq-q>^)PR!oyQ@
_D$9PMGE=B7*}-}{Yh|j-3$a5i9A=@Aq(U|S!7@y1tACmiN}6C=%s4ZNjV>ukY11VXd>&jc^ADmBIDIGp+h&df=r{clxz_pKhL#qV9awHz!gP`+3J2*6XVgz
I$WfWtOwSgrAX8cw<atZ3)rYP&X=l@-5@G{7(S-<rj{P5{5@g66_?zg1y>+kFl|bp61NcMZQSkxIcLLkWvqHJT>YN}W%7Qf)2Ir#&bKs^@SX+lt9WQQvXpW}
2)u^mhzQFB`FWH`?sv!aX~9pqhVz6EMY#|@tn(}I!5W@Pb*Q>296r6_@u<jBg;VuM{HT8WL@mi_HZbOIgM!iL&S$h$GaZH=bv8{JW(SCl@)?N4lt>{3-Qi%e
hjm{bGyFOXEOj8xzUlD#eCG^{hwT!01k&gXHbL=%E|bx?r@e<mNA@j9uBQPP1ImykpL<ffEbbOAp=_Gm%}Sw;4l4Ci%S1I0D0z1165Xjnik(MUIP<EiLuD3#
oZVxEkjSzGX{x`s$kwZr{li<Gw7kmv$^!3!Xw#D0(Q5eD!hx)=<nrn;^zM9qlw!NjyBhP&+EfTpf*}yL*4*i2njsR?l*2&B6^zU$yH}fWLf|ir1KU|6sJ8Tu
QEo%Ih!3k1PY<eg#|G)EotFkPhf+ej7ju1vrB=_QrsRTG(@*%NU;M8lJH;PZCp>>_d-fe#e<<6X4C3fPcR(My%UL1X-Z@fc7X`9~!F$c3NJ4KYn=6Quggl88
d_2Oph5Otb0#)#<CV-EXn6}H810J(DYjzgsoA5on<d<?{6`te}&t$RmT9cC?1i6;|iFNcMH67*xewP#H&J(Tf;xG3-+c93()bzU?M8OqzXvTTiSi<Wjtpd)4
CfI<J#S@2s=c}ehZ&L7ZvBCXkab^M8%o8$Qd4!=H`&LlMkUz=1?Xa}zIpfOiRy|_b>{_r`SJ4Aovuv<uLzsV?Mb#!U;iHT`&JB?+@EC&zL!Iw}1%3UgZuz!Z
um$qT{rF6wxNR15`$~*EdmEZD2U`GuIjR}3KXzyv)v1Wpz`(-{4UaLb&>&pWqzbHqE`&iFvpjJ=b{H_Ww1aR4R|s`ZfHa&&!Y)D)HzOApQ&ja(2cbX$EOh?9
%MwNFL`oyKptqKXvh`C1PwgS0BW_W2^eZ~mG8qiczQxk6cLeGY4Utji22Zk(+-v`KnX!uL&(I7v`Z#Rr93&t3<n~&ACDs}e=1v{PVt{SIOz1)klFjYe_+(oi
N@wc&nNP&8Ruwn-ULe;7l)8&oVe970!*`nscAl<%=~$sRagg;w-=Kg!nGs(zRy*+Un`~xL^n~b=fBGqvOF~PHZ<WK{G5$kUg~SfIPs`<Sy294Qvb>ZB=1oen
B+FqC+9nD5tzO8l@gYXL>4|_8p5NsBV1gz<Vd8Iadk^kTY!nEVOsLeBun}MRbpmAf!{$-c8ih{>VyAE17f}{kroXmX#eZ#!YZe`07~`K%dJte*eqV%Yu9hOl
LzH$fac$*+slq(;*Sv93VQ3B;+8awJbY+)r+jAKsYe0FYvxo8C#Ol3?A6DX?Kn!YOH&lel@j3X*9eZa_j#}N~Oh-Bz<$K3ODuO3d>UTF*v;<mHzPAuEK-GV1
njD96m$$~4A*wSlqdn@KF<gOOsl*8jTzBD89ZoQukw*}z0|sT^^7%@+xw&Vqv}*_zo>3U*$7N`vhr5W$oax*4eJb(gijrGi4VC;}Sdnzm<4tpT9+UARl2Z&d
e&i{3T#lO?z|PuQdBBY-!6mykqAyp9yNAItqKsx!0f-x~s$bQ{v@%K8ld>xnid+vlS!kZuX6pJ9`}f8&KMPib=s<U1OYr8nkA8YbfZDZvdStDE7dxLU&}?Bw
h8O<0XO0*viW$LSC9<IUAD_Z}XJMT}Z40lGtRlPY@e4&T8JGFQaMJ}kdEI!gY_>+Xv7{S(SD<Yn|JI(yPR{t}e~Co-fcVqI)7>{86;g~p$v1HBFzBC<YdAR7
$&lSSkbRwJ(6l69aJpKRUgsuz>rf5_Vy};5LsmRV`C`c46U6&$n7h&zq&gFzWHB0O%adSmXATC~r&-76#2GnR?NjX;p}*4$7?hO3Jjj4<t)2ZHBiFgHXCCoK
J%N~WPYv$V@GNvUXh#4{#I%8td1z`~-6VCI-wuVm`U2`CO|VZSj7UTZ8fhxhJG1!wVr$ktaW+exLe(dyI!;3WznpSL=@9i%3{*~RJmg9hXt@)kZyFdZ!rnKo
m-<9MY|xMX=Ww`fGOZKOCstkvT_wtd!pgH3tIU<;2;@aQ@c>0;s&);y*NSLnigu`k!d<@@eA`p^;w_I}5b6KCk|pNw(vQRJQ|Ms%XuU(oy)BAYp4JWGq+Jg0
ntP7mJ;oUWXJ@0>H{Xys<*yu_K6&3LC{Yp(vn^QK_s|JGKJMw?`Aaf*As^ifVt#3nEv~J$e)mnVql;x75Aq5{7nRNod^=*DHD?IFRe5XrNKR?(`|PGjK6}cA
JM8KF!X*Z#YGJa5MZd~p`%MpxnBdylRu7$W@n-lmYG15!L~$MJAJ*A^hF5rAa=qes;#%ZuWE2F)QjP`t)YYkS$)XsM1`*Q;lIC$F8m)R^-edJZiGAw5&dtMA
)4!J*g~cwSIW1lFB4l4-<gwv(fQlqVVIn1g+?wsun0|iGGdl9+hFG3#jApDc`vE7pdWypfZsOyzwVSUfAM{V`+AO>!hD%YG;GxHAPT&O;b6YX}bwYFsItl;>
wx@u+xcuyoKLUinp1*BZw^#AC!4=dRd`-!LJ&>>n2wEfxLSH2UNWq7m{mn--W|5?<dG8hUbbajxN@&Rc@`ozALC|l)ML42Dwki>uA}WuA*d0!pP!CC$i{B0d
mhQ&vVKJ5^t!ynT$>QR#z6kNT6>$B=KWnW!EnD`0$KnxO{doh+eIm_Umqp5Vsdy~nf2D=tGl98$Sl_KEv?)XUFy%O+^EvPphs@v;kIa@^o(^{`f<l%{h<yH-
4Z9s@4$n*ErmVs>iUr=z&T6{oizHqR^bjPbp^*@bqokAR-v}ZL2Bc;%h$#B_p4k!;(6o#6S{d#6LmxQNeC&?Hw8QN2tBBvVl-F+Sm?#6=_A9L&<P%zCQ>Kjb
!`Pjf{?P^q#Iofaap=T###&QJo$v6`WDB{x;Eesl<>qw5*fqLoWxxaJbpu7iv@d4<EAlYgnRe$^sRtlkrU&XNVdKhZF%J7QJCD$r`}o9|ba_n55mgSV)@Tw}
zu93Lj@IRM_)~J1-!|nAwd1M=1z8_})$2AQL3p5Y_o=H=N+HM0s$W+41uX=I;x%;vXUSM^_^u`Q0gZvV3yW59$I+8#SeCmFA7R0na^_%vMd%0@KyQIgdplSG
dC4?6WB1%bfk7EiI2^@iuqrb(pS70rc^~<~vTVwvR{MolViBqy5dag<F`)R5jJjkN20v5iSU}82AUiFQbNoH%UK=Z}+d->Avj5ibj6`KwOq9NCmL;%rkg{nr
;i@9xU@5%^u!4ryDmN?e0n4K~13P93^7lBbl=QX-`~-sl!<ZEqn$^lTJ3znV^gm+tPZr*VZ_O{Yr&Tgfu5c}7974k4oY`7#2e<X4+D?n;Im*qm>2efidVlO#
WTonBG@3st`Kb*jf6W>-bb@T~mO<^Bv$t5<OO-u<mc)A3n=c3dkjGW?mYzst0?>oO0dh?-VeC)$Ia#c_y7A>`k}4&45X)LXY%NN+;9=$7p=#R#ysq_%W+2V5
j;x7jn+1$)+IX|Xqh-t;5KyY(ub33H%9>nIyXXNdiZYh}#(`O1zk8{o4FWZ6U3naAz9fW4htze7Z#~>Qa#zQo+fNPp!M#7$uK_=<4*ta%E!x*QfcoqVfmX<g
y)vW$+vUP-E{{2v#~$FAuN<m!h<BE)y}$<hmVN8HqF*pz#EWaSIr$dm4qCVuO_KTl2*`07m+6x`>kjn*!C#u!1lJ0NnB*teWml7nIf_T1{Cb%{yFlhcuuYaf
KaZt1btMu`Q0sVk01Wcj(?bwJ1uj4^hKturE*7;CXx4ND?ql<Jm=wQw{8+1AEK^P_Uzs&1#V`lW`Fq1_P1rGx?7N|Er0`FeVozMSuUQ(V?iXtB-F{q?vSjG?
AAg4URhR<P3n%$cEGzz&)=#a2BOg8vlD_hdAj7FyvaRCp@N>x2xmxt04C4Q0ei#U(KzSCx^-QK<Cykqy^%wqk&5izrJqQ_dOWn^Wt--@PVTU~6It!PWuojjv
!9x{a>|1@hNU6eo{h7!wtMz0D7h`y?0D+mT_r(Hk<O`g1kl9A~geK6nR9t$vu&T@W@nXbH%YIi6M$kLp3rNuO?K-dZKn6UH=%>BlCDRBoY|8y7d;FIVIo8{#
`0K!)IdC0lDN+V*u6DLJ&J!j=CURU!jD6^*XeM^n7cRAkElaK2%uE2yx{J6&JFMHKcWVn<RXf_8+-ZfLQA(xBR9qmyk>_zn|IUiI1;X(a$+`6B!tx!fJ1OYu
cGNp6$Sv{Yc_5MdKafzKYmSwe>bCVyDF<FjVoj>%aTlmR%Y+f&#a;M64tK)v#vZVne(d>Z3aPYJqA$KPuaSB&;Ic+cok3hxM<slRUpo_wgd>?&X62crf7H%{
`Q*KV*)G-JrC1rVVfk`;_?%>Z>wmLelvp@|4<B~qVxQ@BYOlZuJ9HORq1_Vp1tsDt--G79Z`q-LAH-A{1SqR+YzfQyxJTk%LhUP7XjkNgiy9v-iVO`;(5W@W
O>Vk}z1<oH;UXCPG$?Q|vKDm@H>z(!C7l$I9gxe@;2^-eXR__|+w{^j!ZJbqtCpq`g8DWTiF9$$5t^o2aoZecg<u5g@tYA<w;J;J0_N?G`_9$48Unvytt7EC
+ffI~hPN=2Y!xp8E0b?hT$1}#v<EQs(TbjlsZF)ZFfYxn#U4i=F3DS~;IO>_waTpFRM0vq2W@)rg!h5Sgd5safb#dteZWSo)4fsWUCMTADDf!hB<Ogk@&(Pb
twrI-2iqyLwP|}3Y6YZdJ2<Dov0#*husIVyl2<Vu(G_JAFm*PN)OAcG=DW14`p#X&c@F3M=pm8-D<J>)$9$8R1A70w`{g>R|M*J>jh^tg+MFA<g?w5w-nvel
5mi<6e28%y;bsMUrh<)kSvz#t#^RFqh4Kq2RHqd}3L|iC?^9Y4aV8!2oF<3lyrcsyqKiAXZ4icWc)TB?fAw$K<EmVKWZ!5{APeIGOYhdd(pAByck|z6ASTs#
LSb5lIzMoSP?aoJb*H!}OLKji#4y?RgK~2T=5DMi*%Jk^5?8QxkpiCsjPyQU1J`%eIdUQO!o_0&C`%*6yW9=B3$AEJI_47xdUQq7dc8iiJ}MvoY7S~$_{E!}
gI8?oacp4L``<g*<fw*^Y|oJH7<<TQXXbg=7cVCO8F5Y_IN=<^Qr-Fa)>6yN3aX!l=s`6shLgV`(<dnO>8_1n`uqR=IR1H|L#liUxhPE<kjH_`H7JplcLk3~
$Dc~$nW0&!LS1)9Oi1^k-8Elf!Dq{60rMg0@t<z2n5=^^eB65s^mB8sD-(N7P!fTJwOmVuZDBy4h&iN^k5ML<KEdBbpu7P&D=&4LWxv(iaJ_GASQwoQBljF@
OtFr>dALOT2-ST?>4GR4;v1sE2;vg^cC%w(?v6@K3A2Ytdn!O(t^xXELi1vtk=WsSsmle|6C8E-b9A*?!S;ad*UZrr?<E0~z~x1ICB^%U453d2Oir3$c3gS7
HZg6#-SWKF6yRW!><_M=0mga8;LjwmUmQC`5Q&`y+OVIz&EaUQ?;@6IQyP3g&3%ee7s$}wa)I$Gg^WZ7%*CQRt>vLCKC1v(Z)ZMd=zI4udw!i2IlovYNn#)2
ajhq8CP*%(Y|>kK7qae<sD?QXB%YOt34Wpy?I$<3nXR|J-aUCkrYFuWa{dBtlj5JAWl>cvo-d-so-CVUy7}}4WPc}4OCtAltHDuZK%C;<%)vgoZb`DBx%UjF
%VSj5`{{XVCzK-IfqAk_o^L5|-E-VY60BC(k#C-PIovCwt(yGsuJ<}W0GIZm9DrRQYXpu$6hzDgga96kGCsJNrC&$qkQ17^Su%^X{Y=U!<>keYc!uJYkE#up
H3%192e@O#TTCx!#I;y7!J<&HxIlWm0LBQJOc3xxSN?a4(S6EN?H2;+xoS*Z8trfuDq|7yWyYP&P2QZ@+K5zg!=l}24(gYUteK`hyR%*K8+sxK4q4nR7;-jo
^dIgK^uw}YX1%Spr#@9WbgYk^TSyaYqH4VX(i&1w!`I+!HM3)9Ex~YkZV|h8<>V{TEK?@3!5$jDbnUEG@XE2gFww^jI9hZ}MyC?j?8reZ_;~j4KXxWh?B@np
NaXk|HtR^)1chAN)COoaAD^VbJ;na!$NqfuNG!wlTz+DdFp2{A{#q(A4R-Q2Vu>#LYY!#U<A-caiw{h{O`H8Nj7%9^GVa7Nj$KUV^#@7Yple|Yb(k);?(8h$
$XoU$DeYa^Wx!XQC2w1Ts@{YJl6JGE#kDp}=O#xCtnmJJLphLEjuG39IlU20DcG5RnJOS$RF~uDn4<#FLqxE;V*XU)6Lqul=YcJVsd0OnhOQU8HH$1cJZUr@
*tVA%iOpZ1q~>-OqOb|Tt1{dC)Jl@%<!p87Nk4k4d{}a94z1~9`dC1EkX7U1iy&4!R(L0D4K_0$@#0b&*WD#Qc*(*kt7S#1NTRbtaZF{%cJ--tgV)5gj+?8a
8F#clVGZm&;AEM$KFeb*IC3l})SK>8cn|gTZJ_CWXcAa+XUPrlY*7*E6F_vM767Z48#Po6GdaD*p;uEypU2xi_k&n$AzLqKZT}+7OMUNIUAMOm_`k}VGHP=i
xb7V~uz9S`Pq(TWzkmux9SLCL_(w=3ZsJjGz3%pUbg41#V6Z~6;CN=ID5*eXk8gx}8XkYk&Ym0W=$g~CbH>p|eG&qlA7ma}<kk1NO7ofc8n|L84LG5TNkL}u
#pM3{e*{yM--_?5hcP1w)<ia~nzh4IxS3N+Y}f$qs<?}h7{m8+`p?DosZymn0_GWWo3`nu+HkOo3MPat^?ROuD}E`bHRQus?leQ49|;f3c7)e2>X!Y<HicS0
63e{t@^B7gOin=(Pe<N9MaU8C_um&McMsezT_<g9Jt8Pud_%QxA6mQ_GC~>;BEpN%NRlr`4Mn)cK^v#h6eEIg*@=}VE0hjTi|F1{wF#Ae_0)h`+cC8lQ)5gU
b-Y<*kQl*$PVyP-NCr`x^uT9DbJYG_)m@+ek17Zjgej@Q2PH^<G72Ak42+SYuI^IYm7IP?SAoM|C2}kp7SgWB#0^&XM3DL$7xvp3hXVyvN;fB2+T;MmHJO>r
+&nNm6M6=eZAxz<o%mmNYp_Py$|HqD(y-87AR>A;5i9(Gw1nYyk~)x6MS+O;=-bo(`k4tSS?J!(Y$UV$G=;d7x(Cv0Vt3{QpLygBuH8*1>tbYRowiy+$Cm{$
RH8(Wyj*-D)&NetC}mHu{)133d-k3SHz!98aU0tn<^>c1Z!sjV+#s-|xZ#tr#nxGim3C9DI&mG1UM!d(Cm+|5q*NH?_zd^{@!Knkh&<UKUv&AN2Bhus;05l=
m6DnSTlF0ooO#Z#u-gsW61pVA+aeQlK^7@=09S8&&U=XDp7u5{f<my;N_A-5q)YgewF_1^<-h90wuF=M%U3E?8wL-5rj1-mISR{jhe+D-Y0i^ji!%Qi5PiG#
XR3RL09zyX6(M`;Eg)O)*S$B8%0Yh7r*3<D?}_p=btV1P%L4G&z<LD6v{Y5ijBwKPydyDBN{Z%sPV@bGf}vVuK%h>!15^qZ&dgO)x3*XORYh|AN9PowGf`~b
mu%E&1IX<@Eq3MV3O9w)Ok|6+tPQS<)%p2`Vw;_diC=dS5w!f#$^A#b6Zqsu1cikW`c?$>WPeS`(!-+!b({eZPeVTn4Hj*3D%9!3Uh^$(bty3uYVlL7Evn>S
tw6lJb|^b~PD?q6cS+7q+cvDV-j1p70g|J*Y$~d#_u$miWx}!|TP2&u<AwgWgtPP))20BEX;+}!5{p}X7Bk+`A+w)18pXUeT(=HoNFl`#BEvM~`%J_Aw~M1J
sf!=0I?`m>0TZ6_S#IthgG>w@>Xg<I79cpu=9EiVJIUAGqp|=F*WRCJ(H+1YY?0m~f^BMt6`cW_#EAP$XXuy|=fMJ|lFUYZK(%~!FiI^EA=ZJbDaT>zEY|m9
O+#nfKw@=g?3pdIjT7-GkH@6;x+3OJAaw_ihw62~l0A(UOJ?DUN;B_2MK*mC?H~?)pGlww|M2e}Ya!%!M>cO8PY8fzwXq+O>RCH)ymV|NvYksT0rm0{sws&d
@N^71_3P41Z{G6#q_@v{9lH)%O=@9zL1OR|<%oM}mf!fx{n(6V;oVOs(k0pR80%?`^{1TLd;_IyMVB7K#M;xPX2y(3bM}*`SoT}A%<Ykx736rKSBeenVE_7+
$uUJ6=Z0Ngj5(9i1v6YtS;22DBkEg<xu;DR_Cii*mF<p_6C1VR1ax)R-$*xlXyOjhycL)tLPCOSL648s_c9QAG4jUz-QA5=5rs3oM}gm+r644OXe%wVqeo|h
Sz~NoAgU6rWxEo{twj9UB{8rPc-IxHg>^d=WhiH!T<8q8^Z(vNzkgP@GM&&wq#hxFXiN|Vb=I-%nki%*Gl&}XI2BZ-=;W9-Gp~@bR=P3yzF%$OOr^&H3JTC;
U*3pg@|?Az^0vHKeI2Op8w2jQ(*~1A!OV0QsnXBVqG2CsZdN=qMz3h`sFiFpiIus6aPh%0LSpT6;{-6Kn0fcD7$ht<kvl^|+^Q5{RZ*11wfw>lzA+8tfJ4Yq
dz!+!ES7xjdx|W-Wwq2k2G|^cS==%euqp~gx>9XvpLa)IzNDOcznX<GRG|3AjvCbG|EsBoK=|HefmTAXdx#PNFLSLlq~N~XU<P?Knpb+A;XiRdWH&i}>1$ZQ
rUUq&u(<MHghF|_J_6!@k0nY9)JGE@bG3-c?R&bo@>6>(>swR2+}p^FI{Y4T=T;so`6#-uAOND2`gkv$YUCGEeXY#oZ@A4D>#rv^136$I*4Ft)EM>_~ot&Tf
GN3^4E9uc8eB5QMUu`@i3bTKyv@9Q~k&U@KJzcEtA!`ku9JUqN<E7Zw2)W~!9%fStn6erSYFQ*@bJnTgp|+HgS$B-2HyfwR90*XeJ#M=JET6WfxO0zCk^Q{9
p+B<lF>gvG$vl_2`bn03(h`nNAqJ>gf;>q|>>4-mabx~iY8LOVjzfB!@<m8mbc9Ho2NP(a;24TY-r@W1NI~^m@@)EDU~GmMYN*WZ^CL^gDgtwiryytqkb+|Q
sXa341j5tGKzT!N5>78;?N>;DRCs@($(_tu(6N;C(E-*J8y32BQ-a3|o@x|i6n4D{T7)5Jaubw%c;L;!`&cQ^?)yB0K_dW!=(?b;3n=$bmBh~qi9FPK$fc^6
(t8w(92CU?5k)3K({Uv9#V0hCg)K-2^6I-VKrg3GH@cdp@<mZtrhkp^FZwRs5OcMYL60p8;`4%*8id(S$uT;hAXgJ*%C>x_#x4;Qd)-Z=LWP+}CBkh~x~?Pu
FytT;E8Y($P@^_lBjdCbAg;b9BAkC}8}ZXioT5ZS$uTmsl3Fk#<SFn`rgY72FOU$P9n+08dz8665h_l~M_<rJ0<4z?#x)nA@4lac>l|H$C?0xN;=X2{eOy`>
Fbrf@a);u#p3+E`-Y}qj2WL#KWn@B~m8*gp#^6%)eCbV4j!>QaH#Zi@!T&AtvFXnMbT?^V$Sh{ns`g-{qVZ=SdI^9(?T))4<e$Rgo*GKFt<l+PvreH{eyFCM
{~T5GilEFQV*hc)R|&!}4)(Z;J^@nmpQnSsUNqp5V|3ac(n>-X#LG_drcO&Feb9{{KHjX{8#W+(!}G7L<D~$$@B@5C^YMRPju|=~7e#pc0-m?Q+mHfX#tP5u
;NJ|Ka0){GqKb~9U8;Y(en*v5s3B84$!eTUgIuN&X5k^#tde95Q4inUqJ`o|db$+$br-GzyfB-wbG1M#lz-30xA@{N2u!slHpn7uehJj4gQiGQ&1s-GTPlh_
0Y?yT;iiZ8sZ{W{y+p#XKHUGOI3k_}KJy{F!tX$;U50xY6m0S=go{*=c*wL_{g%#hqX1>mY@a>0Qqm$9<)JMdAc?-!@<$`c;v42p@94hMnrIn1d_1;|X*O_f
E^{NoOdbEDz-93uz*7a>w-Wml!y%qvO5>+H)>u>Um6PKWkSqBvMO#=m!~0dJ76d2K(D80=t(>9U;S`B<W5>jFncTyQE&^)Ajx*hFCUH$AqF7!e`+S0hG~ld8
IV<iWQG|^$^atQZf>J{@*JEc|4TBWTHP$LcqpEDMwt|Zr`#>Y&kZW@`rl2pyA#@nmsM9zlF=Nx|^2p~#o)ubr^{qQ2nr+k}6rVxzt1M}Rut!MUy_FlJ-xQ9L
_~r}jk_jL%adncC$!_4VHlV$D+Mfx7bZk+Nl)vMkKKR3b@us^P5;UFXTvlRDBD_?{wDZ{f4J@%;)ECT!e{Y#3a!Ob_Zu%ywr%qw-0+D+`8<gJx)Oj^xe95z2
3qt?tyxyrD79I)4kU%gAm8da3m5Y%;!HVW!St9WBkc~}OcmV2B26XTd1O3+|0bhOtG1^EEMlhs@k%3`|^-Sk=@t|?I0;<Fr8P(_=t-Uh9@O=rV+Q0f5DIFaC
p6F&%fo2cqmmF#+nm|75a^(xJVDtk1aX0qqyGC_hF;AoyCXW`?ebp#@?de1Ah`l&*O6)u}u}yP1T9SAvpvRcYo*jfY%7f-mGsBJU#{}XRmbI4C1^Z1yXS{b{
SqFA@{*rlUPBF1<E7g|PF$U$O0Q!8pTaD&54}PLu*-EhKcnQJ?Aa6{^!4B;+YRK;aT}A;U4GvSAP8|b9OvPcJo6zoEXQVX@Fq-N@-P<A+{F?Qbv4_i-qcYe*
tGCY^j#&-6J#o^^R0p2H;E&q9-PRA2hPx3`&$Gr+?7{i9G?EnJoK)H}v&4V@eo|wW2=;s3(dZBT8VtdOeVYdL?H99d@J{b1e6(0ta4Nyfjid&WwH3_uBJwHT
>=g>~*+^qp{cbL<=D5W^02CKh1aZ|FUjiKTn%(8TwwWYY+_kTMH{>+c_;n70lsk`)HghAMlsted$#4X^T+A0nD+{hnG@DD{Hcyd!aas0@7h1Ciq;)FD+k2c{
InQ#zV51PFu@u6hk$%l!<60TSaYZUa)WK-*ai4wj`gCdx<Hq5oP-OgJ8b^NGIi#~gCI|20@x2-2dkv$F_Or~!*R(3<qOCGdUbzMNg9I(B=h9^TANeDxDPUI2
>SVe5Z^?y^i2$mZzwP!$>))=TchW?)M(D<w_hqTLCEZNDGq~zfMsaU5Z@o*B=RfW4W4@;aWWZ1;DK`ST7ilH>O}*$NBPD#}y$Ri?FlkOST&1B8oOa6VKvjU#
!(zlP;HwD$;>+~6fz^wQq#jmsTZ=icQ(xg8uXKu6#<7T`tk8*%|6L{<Nb*$GqSg$TezICpY8poa6}kV;Db=#Ju!ANxPr4UOdd}?-Dc(Bj_y4;fR>Hfr-u_>1
`zqbNp6vfvuQYNz>HfCtn8C0?|5j)v&|bC84b1?fgm|B{a&XHsdr05#fcp55ld9Dve2e?VQu&?j^1M^slu?*K{t-DPmsn=jV<~v&l|X+xX>R0U-mO#EEpK*W
C<Ec1auGQ6FeTni(R@u>O{XK1X!y5WRCL#xHxfAv!jiBUzu@jCz$4sWj&I7i1Uny$NUqrjx`8W0c)86kl)z!shM`X-C_RM0H1{8|1#x4b6fo-!VC$BTB>4Yu
l7t3UD%Sv14VhUCSmIn8?pk!#2DZDvX)oNwsu}mwMmB)8RUI)*9Ze}Iyy?=rw66sBAk`+i*T%yz@+w9VnfJ|<%nE7mxhs|*(sQulkzO`Yw`?0CiW+#g=_g3A
NyWa3>LLvL$d1Rv_SZlJNUbjhA3whVpuHjF$PCt;b4dH)E?KKbR1&{*ka|9mWcP!&8o>uCE$XHUi}!Fv_vct*okh{2VG#VjT1VK@8oY>3>OJSZSTScYZ&NO=
$uX7aW8)5q53!F_@v=K4^~S?%6E48rlVG+EgN?@#+0js;yR3^XUdG#O5sc*o>aSfo2QD#L?Rej<8h!?I12vg?K#za^bzk2k%ko<onxn4XRatUYo*|lM)gVbk
tTWu<QL%=55Nf4vd>7Bu?m#m%{|l;nQ;#4pE@?c^@MrqPP*S0A=@wpSP5GxRY+p7&sWu1WOi+gr*RcsK{aTpM>nY-t0yT7MWI!#B;zVb}JMr>p>5F-h5u=8d
m<w-AJalGtYx|LJQcOlVocOE@y{tu#-&U|la>^IqSMGh}VwN+EQgVw@R9QrCFW_)n?O%Jd<YW=kUeE!I<kH(iZUyvllOaC$p!h{EH>(1&8~j=TF5B;#=9hdm
tcRf0QWzScT@uwwL=3+zbCk-R3h{NI+rMl3Y{@lOUMJC^+}N_fY6~=w>Onm@^T^-Zb!&`FiUxN7uMvv5_W?3cHxFt$AWhwXA)7(~Om0>0z3A|^(?@Raf3FIm
5sX_MX;J1#yi9Nxr+{I?eGeG%0Ns9{>~1`IHofudgD;znjb4xwnu0Vnu!RrXdlw-aR;xo26;w+M4&n?L)h@<Blrliyri;?O61wlm)MX0L5nt)pGrg5i{zrQu
^EI&cZ^j;)(9+jaDJp=vScev-Dx_P(=id)!^pBGRZC52u+G%uW)qL#JA0M}PKKB^y%_Tl*OZEskEXLBT&XlHYbRza=RefdSQ_QJ>>cfYvTXDd--^+xy)#-Rc
Yh#oC3QRrw#9-EEe&S)x48-Q_01)22#M40tLL-cdu*4QTpaMAt-grF9GJ-$N;f6D5TCRGMZ~B~UG-3EOAEV9%`e5a-w2&iqP4uim{OQM=vI1j`W;JfpkyfR*
LFH`OUqs{8aABLcjW*85=5l2vHo|sWAalPS{J%B)sP~dfDXW7`9cEFq2TC!j&nty-NOD2>R~|utK6diE>hxMXnWyeC2-~Ht=Cio}N!Gd)B57P4sWoUTQ%K|b
1+TN;5G0=c7r}e*p4goSh1|2?REjqf*n9^kZq#j`0F%yX0t`Qsujk34#?`pA)+{3-iqQq_r$`j`(JbA&WwL^%gi7`Q$nZ!IKzD%MFqQuUX+^XTBR9UfPJXt)
Ae2jSoxl)kyBQT4z8p%e4AaJFS^0x9F2sjs)>fV87v6+260wBDV-6z7$}s}0(zM7(1!rogILq`1){j!kHxI+*wC>Mo=3I>M8Po<Dj)4S&!>d1R_uEceJq_V#
DKJPL59mg43|;}2rL1x(Vg;qjeS{ya9vC#@g-vXVp&04J5{HG9bgt|^9_MDb1<ckARbpImH&b{Xlr5oX)C)cxf*ZB5MAMj(*V>Ib4IuFX2eCNOnCb>ZdMq2?
p7(Q8!#|G4tp0zgZb8HK<X#X{bBppg0V?_8aDI?OCGoA{et`X!=P!Zx?s}?Z6_^h>Z+F+%eP4`3;_Lf}fw$mE+WKOr!mjGhogf9%dZW+u2=KAW3skY61h6nj
;47z~SBH0DC9@Zu5f4O&WpFI|$qwK6vI=0k>cHF&Y89CQat^`}Kydv=N%M3+PJrswIuJ(xxpl+BjwrG!Ne5V;6k{^Kd*<{mJQ?7{79TGZ84#TCaTd;L!sYZL
KI%^i_qbY(sFs}Rfg2<vamx8~^^czL&t@z91e^iHOjgQb)X1Qz9X*YvV36V~ArTo`Nd=1YpnRj;-Cmy4vgK0y>FxuvjY2`L4drj0>VQeb9e<#dM?l1s#I*4U
E|q)BAUn<j=7K9SZSUt`OgcTXu|;n2y-HwUGD&Dw2lEt$Wx?#LnQHZ@4W!&01v+&HVO6yvTRat<kq2@R$vafG=2Iw};E%|)yhoI?e`>*3-=z+Ejvo&azOx4G
<qnIKRWxVnJP9+k_pz&z{aJ&NGZHmKGaE$Wh3sOQa5#R*r?I5KVA_%a)9h4-i@8QYAr76ilNLO;aKr5WF36LxpI*re-XDY|K?NsuAiKC60nrQ5YKpSo1ip<I
mTZ1lWi#mS=_y{T2y#x{vk)N6S%8}pMl)tlU*sqyc+n!o#O|;I=_Ln@<%x%7o#M*oKJp$pR80Tr6Ig5B@weQvhWH{bPb^q?WH-M`Y^|+Dfsy1XFP0|R)D)9(
&2ENIAW$?p+i|(4DJ2`M+`Mc>oBO2gT4jwruuhd~Jbvp4!_qC{HvGZu8at;VNtb;co6*TGD*!realP|7AS`u;<uT?Gwxr7B2+z~V2%kb)3>?C4l9qm6S}S7P
{PNYK2k@X775(e2X$9bEp4*bgk9K0=(iuskHEnRsHK2E`$Bh&T_HiGcQ<-z3AT)s8O<?LjhJ`<C$E;-k)Eu0xL~r0L=2;4{dz7BWXa(pXl2-*8RAy#=V>$Qs
UP`wcI^<|2(fq+=LKYQGNmDzK7@j(A25EwBS<1UXKPj;G)43rfnjh)7%jU*@Sie)_N3G0>D4_?2Jo_Uh44VNf3&!LkDbz+?XoaqvPFbzJJq6fYPc+qgoJ!R4
^9^RmLNF*UM$l@b(GChaPvJ@*m*p;xZcDjwt;NLP;>YiyatJ`&@aN_7BO~8pQUfXar9cY^vLQ6KlG6p!5-bKIDvnp3_IPYhbObPyM?(%E`vr*I^pMFTnbEat
+0jC#%X}fG47s=NI&>gQPdyefywSk%eTnqa@Hb&#_a%Q}&(^2xNgYFog*Ql7hXl;KOYN@yD$hPUNAJ<r9P`lZC6WM)kBx4@9ditg>ObTuDLFIL*J|I_aon4B
2QyV5rOJ&M2N5R}*j^o4WrgeH6+nW~_~))I3kWJ>@~lcxAk#ap^_W#>`8|e!J{hJMkFre*FlP4#IXB$D#`9`?u=0;#QXagX_;=;bb#>mW=h&z1{ys@{ph+uy
J9<|-c^&XK7?BxM4gg}khW(u2*pDtxuAJnu&2`UjUlUpHU|s#$3tDnz(vqTLX+?5Zd7Vd3!_Bd-yO!=9)M%HkzJf$r$w5q7!jO%jB!k2~mgeY=@=@9CjrqiG
b__|rRFR%;fwG6Zkrj%})#M9OqVP*7t5#C*x`KZl#FJf;&!uxMP{2M|Jksux5N@huBy*Ar-y=p#wb;P=0_A~Z;L7Woo?6YcdC$pdv+$0ZA<_KpD27_bb8&RJ
M#_QMe)R43VIkkf?&-od4K#~hVCi6g!buAGE0qZ-=MYdDSg02oh7g$01ld7D1CGhgtq^o=XliHUU-M+=+DFRPa)hi(@;d+ouj9ywdeX|F&|w~oTu2;qBO#?s
gLCnK)xv2Aavu22j^Q^53#L_`dv!Rw>VkL?{AvApVm)>_K5|pWeda%d<BHa6kJmZtb*Px>re6tx%AO_9CNk3cmg;%*QT|7}ZylhgKe#xkGErkLbSyvuBWpSE
0iH@I55q05<qh#UVF*e|7zyTR>JiS#v~SY~&Yd6VhK+uWP=i+`gZb*oXo?K^$eU}yA{Op;C^X~tLqQpjup0jI`A$tkC^3v`G}o@c8VYV>FqE7@Y%&fa%p1rJ
6p1x^D4mH$KeXn2E4{qOFubePPk;JBFF6IyBU#hCNfu)PvT7PqT+y4N!#b6^?sXINc}m?o7!#>2{0%|NBO`Vcqa5g+*&|K{$~rS5)37ZbAL)b8nI1i}>C-DW
8?S0pKBzPm1HYZR@>{9=Dq@hl(fuvKlR}}?Rn#9+bU8|g+o5SohqIjA)%=)o;0Is!w<t*8TynuIz#8CA&mZRm?)b4DKp3qK_aeq4>eh~Jn%JBYg*7^_{P&;+
c_T~e;|-Rfeg`{G>qjO{T^8#zOo>1_GI^ZQb>S1NlPQP*fdZ#Tz3GN&;<lHw^1w$tZT^mOad7rP)3`8@FP#?|Lq0z)af`!<J+Q^uBg)N&rbFhdp_F8SK_Yg&
+4&!M-CjxR<mSTy<5k}kdOGZU*q;<_5homFmhfjiPCIizv7|8`xc1+9jh@Pf*Fn5oa%|j;Rn4yl5%%t<_+RMfZb_x>XeN}de}pRYZ?}>fxeRmDE@*?F5fY!B
QW*=|n0UCMFM(_9k=zcwb~4w=FwvkwBoXm}Bd;|+8<0BNj7XspA!@6QyH!YwJ~<a`n9-PR<V^bs+p{?^hXaW;Lk%TBJF0M292pZNHrg{wP$?P1vZ6gZegeWm
k>jHn+UfMR{_}De<z{si${^~2!*3{dZ19&s_Sd-g4wby}bfV@D0qrTUsQ?6QrqQdUmvx2)ReWMOkXV|SZ7SnBu(MmWC$B;Apz=VTo~fqf^E<PZ<WbS-3-zpq
De=@Tj-uQ+O6PI!rZp&v6FDC+H3B$_!jphtp1j{4S{N%9WJ|j98>@#6>dG5SC-0#?H=Rn8l%|c91fad_J+?_4)Q#W|zTy69x(?u=+?$Lz!rrCtnKIgSC&UR1
&J8gyk?2SgLucE)*0>tGhw))yxB;Ng<^rGd=koJCme29u>i6uECc2U1d`oO$clsyutqwNaU<B0qW&h`#A0k5l4#KhdDj80v6We!swaJHoGOX+SM?XsdHVSFP
kV|e?-Z+($WV`5`Vrdicwg)w4%hx%DxmO1%%Hv4d7Ub18%mRoPYZb4uLZ;Tu2lyJBJ52k=Ib`b^-q&{P{_~Cylj%_zkJlv{pRyyPVl4#kwk`IH2^3U2pb+-&
EP2q&vT&!2Zv*vi?Qo<<ummE%1<_!yk+X~=-U$lPsob6df3P@y4ved^7^lx8Nrx*^9IBrWIh6p~%Lf7xZkm!8OH4!$7g{s%n<R#ijus6d-=fRpntyk<6e=aT
&#)-&Bvq?2)*mAsvDQ1=&{`mw5+MQhcUoBn&WvThv1rY-eD&Pf{%L$cI_Yyll8pXKcIO#+`bmMxAEgfKVw@k_|Bnvv@Z3(%Lt9_~0J+4OKPrf25~nd<j?ZU?
(kPWo5zPNBYtLTK*yZM-AeBdIT+p$Y^Ni|DlpaY->wz9sojLpH)hD%fEhB1FGzvNB%9%L%cNd|`30cfX5MA<b`F|@63^vD5st-}%kR}xww6y_5-{@v%!|UWR
^^oONdpncFLjehjL349-jcu;RAGz5(!D98!>}C^WR7nY~bqIh3l-WQ{z8L%UU8z89E44XD!vFbDI+{H=m--{m?lA2jJY(TpPhjhXj~y|7sQ`PwXkaZ2p}nBM
nF&+qW7jM2WBG-7-@FMwdZ8>16E)mX80o#zY%c)fw0){TX%8qs6BsJ;A?$bZGay-~L8@fxe?$9au!|X%dDl<h!VJ4iE6yt&GK?$2LoUcUFd;`VxAMbvRl@_k
Pap>YG~eBJ--xY&>s5NVUlq{&sA@vW9dQLsI$yMM-l?`~xcvVLbRjn2@<kG%ozncNL&hTC{B6|z8>f#p<Eylg2li8}AVpoLiaU9MiG56{Ut%|Xo)%lHrj(f-
Se>=ZYk=jN$s;J?4H)8t0Vb9)XMB5co-yh<7fmwdBVxHzBv@mh;O!TXP^5+y76U<K2U<CVq^?9e6J6Oz1}@Z+i!Z$8%fARXZa19M*&3-K>XFAeDnzu4uvuE_
>RvI@<M&Vci0OfO-n&a7S?ZV(4Kiip*NS&gb6*6<9-TBilcPz1sus{pIQm3c_X?;LNd+D-cD4*A0YeenA#))<V2|3zgJ_`7R;}8GVX~@7f8@**`d&6{F<ofm
(aI-$!*;bWARuz$gGa!kgIZjkim#BUL#u0qq6Iia0O$D!Mt|AHTjNyP_KZ!?7sI#F2^Lld*zNtWFY}X`c%UsKy%;)<AfRC*o;}8~@x`cWJLy$MT!@mAyut3s
<HiC@=nAS8?A&dUsE8wqMl88T4YW?k|Jg!CUM1`V`*R*A-Gt)t`g?fp_cG{Cfudb5T}JzCvW#EtWn68cbYE!v26jo>i{;=y@zdHbW`Kmy;`f(?-i_%@oQ4s;
9toxN1$+4zpKW*3X~V}enoagEZjMCAahn9XN6bnNXsD@J$ZqvVbNDb%a4L&!g7w0ps?~n}8!d~K=`4xp6Zf$--vPg>#W^ZI+-)!kad_?!&!dr*n43s0)65Z8
6*)a0_^-t+$PwHp4zs~ry-UH^;w4-7nBo{vr{rE4gNGYxkJ;bGOf0w^MXR(0ypo1LIxj*5PDQiXgD?tEzW1Nx02y$x7lMs@Cc%9)>@^(Q!c?w-H~{w|{`?_I
M{uvy+LDrOWBoJ!8E=`OTB&w9$clxel68h%#=J!kdD1AUl-5nw<+XNa7Gs#nQiO*i{0+9kh+RzWOc@!g=179)x0e5TMu69ZNXn~ZhMdoq?F&k)EQUOKPbUx0
h$;?}nfVLhIJW}uYlYjgzBx-R8>-E-oGM$!qSNsS2l@$h+6)OF3zkNxN}qAwZrH>%)Yjij>GRCFV$!E#Xv^#Pz$So2Lx26R<u~x%A`ScOyi7Ef_=gdh+6xa!
AT6e7D-{uDd(MuExHO|=fVq~?RVVKG#83%s?kl1o6-tXT&PG1fAVSrK0GZ#?12`4<=KF_-3lknGzc_>$G^lr*frMhoXpyG!n3@TZ8UldbuEuiru5K<mYY2{*
?l4Z(kmUORZWKTT0I0%VqL8LSj@)gyQZ?JE`O*(jPt=5p&nJPvukUF?&4n^drP=g4f)pk`eapRHI5h(4iu~2eF&eqqBiE4t_w3`}f79J7_%&0`v&i1%mwYx-
_8bZVwbaI2qP%e*fna-h*6-F<?2WxH8(6ha+DD-RzeOx@f_@;DlWB*lj{LMWRdDf%04e6ZmF=s}j7;6e1m^J#-MQ(~atXx^wjcI|5;>mmtRaye)IC0eU)&m?
DLGg9HXp}pY9O(+*%vpg=}ZmWG)-v$(OR!9c89;~JO7))X;ZFv&ynapD=)eJ=<1P1E~)!7@?o0l-{`omk^6|jYeyv{NV80X%=ee0dPTa2_DKyVoyrxtCDJXm
+<51})<CB@s;<5i`sVLL+8~KDJSjBFH~`Fc<+M%Zt}Eo7^e&D;=yzkJh;UX)H>}|#3lp`Nh%S6;-F8&CqvMh&Zht$N*wqp%dhJo4mUbff!IirZIFCaX9+c17
gN-C*5gcg^Zw~uA)Vkd28um|hGJ5=;5_Ck}KB1;B`<y>ahxGLZ(=W5`+kj4>aCixirRwO0DG3@oJT`?f3uZajlbHj{;q3E_6H3djU(03$#%-~RcNL$MRgy2t
P$!9>ei>{~KWbc_bCz1Y|F9T&SQ-mGV}n%dfqP&lkW$|_{IJA6r0T%xs$VTe?FWgi%?`6{;!wj8<m64Usgg7nNA2&!CQpEV8Cp-cE*_e%GxZ5X$Ete|13H?<
`#zCuWfaHy2c0%xehR_mafDpf+){)zwP?2>-`*--Fs)E_?nW)a$r(hk1g<PSNngLt4uJfhH5*kAcT}Gcgg>sJ5Gv1OH_)ACJEUyX+*{MN1fG#jHakU0<|cig
EMk2%yGeKYWYk**x&SQs!T*Agwt7DJ&wi?`=#<DXobd+!z??#mb?2LpL`m4sDQ(cRdu|f~#CYMJSet4|+QHX%|9nft;*d+tDBx}*m21%P0#oE*rLKi_P^}Q7
yC+ziZ>reky+?QC8*k%A+=fF^b4)Zwo`V!*v3m=&6N|ME=Owc@YuNizoWS^p4CcSU5@OWV*gv(=TO*BBq26<^++U>RCE_L#(v?gTG2u5770kFP(HlSepKzF9
Goe~}^VB!(^d_*j8yK>@mYSNBA6<Wb(h&pRs}YjJf%Cj6QN3_+Ka>uCrgi<cX}9WssLA$nUQPV8)fdJLeuo*^89d_~`TRNP#ayV@&+*~)=n4?I{rLsz{;=5F
$vPq_vvX?QtR*!TnXtsoWEeZIj7{>350Z6;Zz3rG_N39>HmrDmkC){t%vv|>)9)F2f)eAWyqe$tbmBhHDa6x5NLIPGsY^xkK0r%hB4Od+YH~k|zVgvf#mzoZ
Y%idrO1GN*f!Nxfi;91KB;O0-_AlN+d#>KRHCZo(%uTT)0IM^@;vF~3Rj=mhTz{`zi92L;Dcz#M(piZ58JqO%<gtS95pee*aGwtvK1Fc46yFsEw*@FY5BiO&
7OZ4$UpxzwZ25)nn$VIP^oHfLwy2Wg_~EGwbWW9zwi=1N8(@djf9nccc9886AP`3dAtWdD7BUNxx!K;~hWG6IQyWg-LYY!Ms#TtxJS(Zmv`nQ@_pDyCqJS%L
!EDLlh&s$IKSe7>L33K=L=6?M^deSpv(ZdN85oAx_v17g0q#>EWgj{aqe&jfn4+xHLt*xc1%b?yzm~=}8NWaIBNIfGzr?@~eex4g#HxLvON86&llx_$Nu?rQ
5OCG}t8_)%IJArr^}TslOYL#+l+kZ>x2kvnAMs50;!&Ab?Ssn0nSTgedcnVzJN?Bhu2S1`vyn+23{GxQ#cBZIZl3UFGd+W9gcRyjWz+GUVcnx>o_LnQ%gc>9
Wgo{LLX>grDE!$DvF8a&l0oal`Ql<M60W~rKmTb}4C>+>F!wLPfsjvQEsy~|q9GRX)UZ2l1HtI=1a@h;NhaYNb9LjTwK4N_c!F==(daFF3V05uVr8KO!0!B@
n=|L&`f@Eo*wGTxzrE&KwF%b;vHVNjy_jeFKd<ZS(#|gXnhG_dOUaSq!X+~Qvj0VOL2m%Y5m7Kz&#vAM!MWi9xFYd@7|vI_Dv1{89(s}Vjn&#62<9jeX^)5)
8!(sqjeC|#mEvP>bp_*G%z|$CCwFzqOYL*};r-R(b+nCHL^h*^a@X4U6!cl!53RaZMR=X&@wT#G8_H0NcPFwuaw=W?ido@!sgKsi%55%P@Z@Ihn*jte#f82N
Cm=QxRzZLTLF!$g+-aX)baDhBL!b0U=5dw7Cf08_Wj}~8ZLG($o*ML0!e;-PU!<8_$_;hK*vF@#TrDfwig3hJqW&)q%EAgWc72aj&~)y$rOT{u_+-<Fd(HHC
cWWm!^YFf5&VcH$hUVx=4Le5FNkIB&&8FRqa2FRrW^A@O5aJ_|k!Tg#aOf+PpxMkMPS`Y9Yfz+Tr2N6NNV8fQlb<QJsIvYIxf5ySICGR~-Ly9U$}jI;(-IPb
K4}tR05~+(5+>*B1DHpgQB2jgx#pY%ILO1_ZE*HTw)cPCHXBV_<A?r1!OnM}^S`(xUhNZks4$_G%?1-M!HPof7i2sDtO2IVAbNG-<wspwYOb6Y%)%2-krj!M
lkvf0Jq2d17NC!<#OmE1O=T8p?ZN0%xz^VX9NE1PU94@(gr9^IwokUPK5himi?b=Lbw3X8ocDCW7I^rn)*tQc+w5)Zi1bvfZz4MPO|VY81wLedt?9c0cN|ix
^UL`ZEcf!gu(E`Cub@p$syDGR8C)@VM$zLSJiNbyr>{V||9BC$QRL)1a@cK6*{|}dBTJ?#rP?}sTqv$l2I-|j4#)!?BnfPB-i?6#l8x@)W>QR3kV0~1&Qodw
V<j&=Jf6JJ#dVtSkKM0hIdzojC&LBVw1-5O0*Dqh1ibv~E!1NggYBVw#xM*=vpzX!_DxlbSzrL-yni1bJ%$$K-H>pHA(HKIwo!>XhAkp*c`S`ly}^w@gYY!%
%$XApVwy@usBzI@mcZ=WJxCE4-~vwIuk#>_GQjYN3g&wB)Dq${)qveP+x-g7N@?znJ~*EM)8mCM2f#l}YVDj=_GwGpJ&k-*w(&$v*TCMbJZh6(vrV9Dsd17Y
r<MLh4jXi2r0d_-n%tF70uktyddFGWDjl+LpVKF-?~4UOykinbX=B|c=u`BjK0JzmZ1+d>gDLYc&_|e>8kiBk>~avV<6*%jhCX$Z*?H(qGel#QTOwr4#h5#v
59h_?-7)N$IjYCBzG0Ox&U73h`@mmujjh^QoImid3<&V5%_ZU2R3MHD;=p0njq^~~1KP?gFSyRIC1Ddx_#%^ueuwiD^Yj6pWaqd1C}i*)d2;J5LR3HX#gN&1
xCV<7(kyQUICC3|Lt|X)Qw}{R(BMY8F1B)K3}WHpkMh<JcBjsQ>@OKJk)WxL@K#ppLj05QSK(uPYh8hcJjrpj*ljO$E1xs?P`|)|>q^2JCZA=&-LZOqR~q;<
255*2$-J<ZWZt`zmGnw?M9zgXwBoo9N>~C0+~%Tg=$yDenRQHuT9Kp7hk^n9`Atj_?GhtH6R;sySB8z*{7DWz`i={yR>gwVjmg@_CqW<Y%zegv_#6R-m<7xF
u`n7n0BQxlaM)Do@jb(Px&SGR{I`ldYq*ro<$UL-CLd|!5r#F<pCaAP>2f=3;0!dv>yv_z8M2&m=K{>2j+Fbe=7+gMM}8}gU|+6K@JtTakaCg%B47JTmJ9pC
Jx9*wo&_sv5r7o-{ob_dpq({zEXNu0n2ZPfe(6Z!?XglDcUj}oD=9T#qA56rEfn;Zv+2;&kw24S3Q39aR4;B|41->%3G2D$x(Kh21pHYPHahp=4|H%%&Q?u*
4)U3};M|haBeJjRf=`gj>&2I<*2LYmgIU*Z^kd-1PVzyW7D<;{d)w=sTbUr)8EfxEuQe5<bGuWvud)_{o9EtA?*mq8cB3MguUjTQt)1~u$k==d%%~*oT3jHJ
nBjw3QPzb1CL{?(I<LUi#T`Td2#+Om=Z1(a57-Lu9oA;9<x$c_zmP%b^X3EU3m`L^ct0mZPxPWS<(Qss$Ce3ZGui_uS5Z%A-b;R<tEA75MVnTU7HnZLseu|3
5C++lWOCGLwB4&r0S~aLLKAJx!<^f@h`BC-liIN#mo}pe%uHIzkxpffsBB~4ZmO=sVzsf)z~2ojm*Ws$EN+twL6`rv6_TeI-z@lgmy)xkl3)ZikqyD%gZq&=
c-$c7Y}tm5<m$+Hon7rILM#dlk{6hm7~(s$9QCGt6sg)a{ZRI{9#k{o%Y`0C<H};ASyitsiWLZ=#R$cOJx_rwrFNCj;P?&!9K0!)ZJQRYgZ)a6F#bw$Ix+#r
QXx5YbHP%ftBRG^E?ddZIy3nIypt}kn`t{0<uS_GR*cbKfXmKM?A|9wf}1b0B~)OE)7(1mxPVVJ$U5TR>~Ird##jDhJ=Gylmt^X?w_VR1QBWNe3o8;*j9M`e
XK2!{y>VF`oe*{ur9QYHS*PvzGtws|YJk(g^Nj!jM*z$KfOsIbt?Sb@lvx^cs3#vxD8^Nk4T*q-@ixpateiJ(SgOpw0Op*k-)I-m>(-N2vXjbEfPh5e?-oH7
y`DjZ%{R#f0^ICM+Dfmr2uY1l1hNvFTh8?dj8naRJ$4oj{`vg3O7f<s?d0#Lrr{}g(e)ewayLqc&<7g0Ww+`BS-QF)_?*uv@UXQXoXDh2YTjVS5=CJzoc|-r
rPFA)Q;xJ0JqdBFUqw7>h~-FPwe$}7xR1}#iH68#n+)S}>xtM_00VQX6uOIzb^%z+V)k#%R;~hasrOeMl60V30&&=jhYa3u{(6lg9QiFRw!AmSDyu^sZ->ZM
)DtZWFVJ~ZqC6+!XE0*rtsvRx3?9~W4tYYQT1aV_f`^J8++aN=FtD0j%o|nqFk50>o-JC0z*KIZ8N%H(teCYQCd>uAjoKH{J#{|Lm}EDh{%7k-q0nkqf<!VO
A4Eugvk*z061jKVI%@#&%dZEKDK4}A;iTp1@a~eqC1+u?OQdQDP5NmKFM*Qs#E455S)L4WzWBXR3}4`De;>MH(mH&MT2PQF4_vx7kO<{0-B+L;hoVlYc%<U7
t$Kza#ka(Jt_~0K*w}N9I~B?$4qRy9-9U`6uae{z4r~H50zDv(h=1<rf*bt!Nu8grrZ7Ju13M8QEKAy`y-JW0)fI!V^UCZ#3wNC|3i8Ahe{n5S^G!9O;98Bp
XumoMjl!TJrgX(klv2UR?G{o85xiL%0AIA53ilyMC-T(iwKTQ&w$?@wDT_ZZy6t{uWgGXJFVS-?ae;|w;^TT&lwyz1cO~VHodlsiEk1*d>XsraG=YgTo?K3{
suPI}II^r0jYsrQJ|Z9W$iK~QS!Dq#HejDjTm;fLsgfSRcW_s27YEohf`Ej$JGrXKTNaA^C+<qi4wt!>yi^PdMx_`I+rfEn83zhgrc^5zyxdOGg~*QU$Q`<R
m>aWSNq03E`)o<dj}fAQmuzkfY8Ce5-`IJ3xX)#88N8-QS=uE_$_@pg=htwTF|g{Gs~TS{tDv{=bE;$L;v)>_+=q|<!^{RGR6(TorxxwnFX>@v=1q$Y1+yEI
^%=Uncq4fOn;+0_MR}!(Wv%QXSAtwTf`k`Fdw3b!UXDBZ?U_&v*8j|zy>%qu`@U7dM)1m7ca*au3aI4)8Ws(M1&k~Wa?%;Y8=9BWN~u<LTYZiTs909)nCKr}
v6ZWTa8sp|B-ORSt!W<mJ=Q@sdfVOr{LcE{pY(q9l6hu}8=Wky*Z3!bAZC+o&t!h|CWsmz<^kA$9J%Ywt@;4_#|OP8xKgAF@{EyOENMHL98?lUG)RvInw>#)
)sIi6(NCVg3iS%?5|l{qhf6vusL+%jc5Wi}UjmEXuYPf_7Q*I#yRQF74YkUYJtN1k4%M?Ikb8&4k~RLg|KC}?swW+TUuy>R2@-R!AxbFC^ELfsJ8t4zEHH==
!m8{nYp*wb1Ch;o2`<suoODdZEQb_YZUUctjLbHIVC#y}G3+Yr6$#V&PfWx(Swk$}HbyJe{t6XI3NnkdoX^@}-ap|QZC;7|^itfVb0f;lJkL!)T=<vl=R^Kw
zy8yp2C<%xlvo{`#=kc!`3le4Bf}Pyr5?)LHk2R<TX07f=v7T{ow@syjDzkLEH>2~d0@G^1j33A5VddyNfBWrxaO=(B&d?hYwRB@>6E&;fm1s>RSPr+vdCP>
LfP+glL);lBsevl(=!Mrn`{j_fpSnRFbBp~^RcBG`6oWr-UL8fIkk2V<iwO!A`x;I9MLz_($CiDuOq;JgUGTV+YsTi+1*Vp>sfPw$l)@=M?m^KxdbJ%$oRrI
a(_xnePVK+o%c)%jcgNYK;vWpW5g+Ax<LyLi|I&uCS`+0_2Hp`zRxL<cGv>8#P|B8z$0Es<MhSw#<2OiKA{s)jBfN}ZY(~*J)SV&qAvT%C{~I-Ntn@QM!$cM
a{T3*Wf`MFc&{<!gbVz7xHb1*H}WNt!yNqesn1(#d3$0-15Aq+(UkLeu-7lXk>>Ggz*&CQbTjnYw^9qB(ON^sT5+LC45yzOk<$Op-U&dF<q(nF+G<zva&x0M
AW;rs^!0jAYVj1`Q3_ku=lYu%9L8jDE)(^bxglvo;f5BVd1k=&Bf*lI8=#06?*73Db~!1}ONj~e9c|nu+<9pU&3w#dchjVM4x3c}vK2LqkpS<&NI@F5WA5Ym
F2_12IsQ_e*ly3OPsWF!NNt!_IVX18EIZaO(I8)k$-y#<H--wu@K+W~8y5q1BvkSUB;kYMdY2IlN||^5mBC1E;ERE)dIZJf*Y^~#QEx&5C-4Qi!ISKmWI_fw
=yc@-_xYd-FF#qbFW)#cO4ADc-5<nLqr)aJD|pjHl0B~w#+C6DCf+4r!i!+oj3C6jA72K{{afh%521S;1b=)}Lmg|-8`q}rcbB3zDrHd~s13Et+BNB5@c@G8
e)Y`|ZP%c;EC*_9k@Eo>|LTh)hCYsS!=WYqrwz9?8d)=#&Tk2CkPMdIsXz4_rZcPT9!&+Iab{s^X$!cXA?0<cW8Eqx%-6?Ld^bx<v`%$R%w%R_;v?}{StR&P
)EQkg%Dw2UTI)*A0n<c!Q@pXS2p9y%=qluBTwVB5U@Uz7`qC_wPbBO=g29%MN2BBUnK-f32Owuj(pUMnADwTc&(}5(sZ6!LGo3H+M<(NzDBJ`%RJAUDHUB6C
@~(t^GK&CD^-%XHlcD>QFE$`0s)4aXuMnlgWRn$IBH;Vomi+`%81=W2NR%dqIzU1cO+N|S#Ev}V(Tczfk^qA)xP>N6=F}Gjd_hhb<)T9h?4-oxK<SOay7;l<
vqx@ir)r@zKy1Abu4`9NjWcpYqp6=iA)5%t!S{haWNG8586`SxymSTm->#JPN}{nHti+X|t?|><Qc$wxGMlcso}%42;#sUn8{_&pxJ^X`l|kq6U0=xiBmMx6
vSN19p7QCqT=jbygFsA32!?ZGm=znq@f*+itSkLvI&;Jh0~$fY4z0X4UX6_yOOeU_E3t2#p^TZ^)lfN~w7)B*G#LeXcTe77oWN64C}cRxb+D^uzP+Q8$}#q5
$e>b%(>3ixd&PkXP=JouMElI6H-yvaG;<>@VNSJVR*V_E(n;kZ0@^XAG`PpUjjK|N7y2#@bEPcIyhU(Nlr;&|X5*70ZhC}KlPhj)4%ni?Uq#(n>)a%_Vi*e!
D#0_}D1O91t7l1UDc7}Gt``{CLR^WY%-s>q8_Vlia!wa3KMQ-BavWg^-mR>=zvO0ZA1-ovRrpv!k{o%qM>8B|g_!<Qm*^vm<4p?M(~D5|ToN>`9kFc4(GA!d
f4g{6phoQ`Lnc-2_Y)e+qS9<@r2`A*x#gDsso(Y?n3f|Ib#oB@2GOS)O_v7Bc6MN9IgP}S*H&H_$P8S{j6o(CDLyHY&${6JhKNDFU=$1dM2?OU4|4%k&xTSx
(K2jxGC!VL5&Dj8(SWg~o8X<9_cr`+FM3diBpH|$1-E>NjtHTfLWvj@o;Dy<|B}wUlW+`gYqu*pU5UC)zcjXOa?dk+qua)nh7F4_#*J4%CA<&8_&y-x)i%df
nlt>mu`iDM<_=#u)%I=v+~x!$!iHYIXVIdd-UZ|9v@CBB7c>$)E&m@sMq#&>E~B?u9uZo!6G^MlHp6dPWYJu8XDHv;lS37#Un7P}YA<#bxkhO@Gp3&WR==9_
`f}XbTi|*4C<G2!7-vAnCsJ~E6X(az34EB7<fJOI&#b_)VGjR@@6pFeoHIqw6$T^eHDc+~CQN_`L~DGQM)j;d9G`$<BEB;IkKyy|_D$A2GV(hcCY9dX;IL!Z
-nHO6M6Aw10oOG?K63F^AB(5aPY+G+P&-GElCCpx@BzHS5&Z2(6Yqe<nINT)XWaSt@Psa4$eM>l@L%HAGhJaH3In=lSq>2oy3bFa%)Z<=?_w#8<RgQ=Nz1-^
cTDy+C>JM(w5mxW?Vt*2Z1cJz;Al)cj+Zr9-^z0$UEt8mT!cxpKlYJ%#8~%BaI6kRN34(;t1n6`>Yuy}*f+Fhe|!LkU=QM`EJfhjvWp^&9Kuc5nBD|{kF7jc
iV$}{#R&0Q{p)(+JO$?WRGfR>RO))<YR}RdjO*M!o5X9Io=`~|MRHnEQrhtRzKUt1Exx-uc0&%*E&nk=4B}s}*@F&0MP&3KO&y9JVe7mh9>LIyj<aVZTs?f?
r+nIYsi_WvQ%!1@VK~)rSDVeMh5<==Gjb_J_|CV_aQepIjnw;;Pin`cKf36>m8<V4v`1VtprLnoe-te&A%wx(xoZlR5sE^hb5F6#un&50m`+~>T}oFqe=+d`
C!H*BH2$k&&S!p5?Wy5g$!N2vw2>YYQ~`IJ?f40u6k3h!-pMbX74<#v@xw`4YU1^Z@ibO|^Hcoj|HNr0T;={U7<uL($Pgh0lwT)sOUSPtxFD8`%U)cRf30wN
r!Z|m?8;-9HDa6IIwu$Z;{fP{7)N4xsg)zW5{SNI5=+lV$H^_>woL@j#Wt0|gQBsrkNN6q?XU@4-C`qU?N3bv@2EPeF9W`=T+gAkhR3syNv$L``3k&M5Ym7w
+DoWxKj6UqUi|VHuka|8j5;*~SSGsQ_x@q)MMYXeGDW`kJNhWyS-WnohxsEHPemv-lK2eqJ31U8+&0r-JNP7ARv|k`j&a@s?|X&L)EnmR)yNbh<ReDgG<3-z
nV}9y^9=HZk=j^7>*V7f%i$NI4W_*aQX7;9yP*5;Od_w|yL7f!ItcIKjcFP2EK4*V_!UQ?+#-@A^7{$)+wi>0T@G)klX#iA^hi=8r2^yWFq9_3*x>9TA%FY9
*M9DWgvHfSSrxQH5rV#mM6w}naPGoXM$i07o~TBvcL&4Py#7UPCgOK%?oUH8>7P~d2;wS3s6;2LberO#-yyM)qQB@Jhc}FkuZsZ&aKCL+94!7&Wp~EFNx%C4
QYz~CW}f*em7`A$q561FWbn!F3S4^00BXinw<P88cJ9i0^hF4}q2JQ7S(lZ2`qM1kk+r{_etbftXLA{JC%tSehzQ^t^zC&ss;Y))TqhXYvP2rs7DFODoRI2k
-~FHX#Gn-X2=LrxW51)PGz!h#rxwnRbrIJ%R6h-=AFUNWN_ACPzcyzs{uA@M7(17-7@XQ(e8(brw?$<Iz=>|7U+ulq9dkr41V-cwA5oo5f#!sKdt`3CW{65`
xa5~ImI+9EvwC!lInO2)iAiqTS4!<m+dfa&?yya|>Fag*I_BpLAKqnjq(xeQuw0KxA_~i-*AT1y%VH#$v%zT!*i%Un9ecLcEf%hWVE-Ux>^kH9=Z4;wDeVG;
b{S!sik3`$#5OpI33+d@ccV4gs2{xhr6`Sz8}mpXZ-2nV!9^_H83;KmZL>s`7BE^TrtVCg1iKM-`PNR^2PtEo4Z3iJvIP)GB$Su(uT+ZkO>xs0_bUtzKCS!C
<RV23{v&GQN*K-AT49~TzUO>oDfDwP5bTvjSIf@Hbcv+P+nHi$OIb2&zCOsqo^|LJ{M6n!Ab@IQ%QcF#YV)n!n#!ULT}xE^@K#i)1%<vt3qtkBXENrh(yaOX
6HS9DNWNC3wt}hF@UIXivD&k4-a1uOx?!_lU>}Uex@Ws<B}wvz*JolIj1-V@Yw()S(3q+!DgSZ^JZbblkBGqz+GE&_x>K`{DIsOGY}7C`U8Q;tbX*e*P-=}6
dV!^}n1hg?DKmk>Vji=|-?(a|!?b3FyL_p}!OQ85XSbJBL{>(L?Sf)dwvRes&C;($|9{EdYaTrluE%ut2AmHo#RZ1hkd>%_D!}PnVJcddssN(@=$(}R^a2MQ
nIj@J1sV&XuxBq01V?CbcWS6DzGOFIonSl^kF$dPs<ZvGtN@h*&#s35;f7v4oHqo0GC_4ufCQb<6S6ghs!bAawH<`tEP?ErDV9H&MZ(u&u?*;@N0fda!rA``
S?-MB+P;BF+_-%G8|P&z1!yr6D0psxgo0Ix*@_%dJF4ObvSJD>%mGqXH;?!I4|cPecF9bZW(%9Yd;fLCw<;y|ymIsEBeHQ}=jYGWD01`Otzyc6YIPq&lrZgP
XfgEt4PR8ZX!Fs8@-8$+MthVpksJbW0i?dxC4kF#&AStz^|D|oPa0yN!PI??C#g5w^j!zS4~qNUH*Z2(0XjjtBazFExB*$b|8mtIVss3JvOit;coWRNuZtwU
3~*Q;;y7w%r=PPW89h;+F9G|Q6sYc*|9Zo>HJg9UHL!nY9zTVCj~rHk8gjc}+I9gljBkOA&jhNfGA&V#2ZsPHoN$;0DJkEXvSrk;EnO$bC4%U(INifm6r&}g
VEe$1pbdM+wiC3K!T*nc1|7N-1v*ua=Z?zhF$KK`^p=Nm@CC(z2o4LLis!q-4XHs1YSzPP%>NHx8ieU+yT16IY_8f)Y?x(Z*lCX$I;uyBCJT(>D3+Wq>p%c6
_B5`6I01fyyN3JDLct7t#=ZN<-CJu3-2qNWbTV9b?#oW-AoS3WcX+-Z;SBBa?6f&BCvI3PYKLQ}m1A&@o-#mqqO{!4!(S8yMia`QNQD*5d&lZ$?efIme8HT?
=hsHhScCZ)DYH+ZTu=Vzp)#aMEu;=q@lUGE*^m3TL%PfQkQ1qe64>v3rv1%si2!-X1!3zS0g;aUwjJhg;c@T&QcQL<GtV~8>e<c)&q)n%!3x$ewgE;>Am(Zr
E?vG+!%#7)K%nC7A}O;2`&!(UsEMt*@_<3aHczh!B0?o3YF>pOz8>I#PlZCCrulrVk1eo+YOLE^s64OZh5^w~OH>1p$!&Wxn%;2Q6<n>3p2ex>GF>#N@6SuJ
-E<a>h6SOv&}0AmU=~%&CO~l}0ugdn0=~akz+Kj+F&SpJE0d1Fe(gwcel#VW>JWRD#C#@Bb-)w}vK1{i3Aw~M3SOCIY?08myX$&&RLx4mgo|MQo-r(q@b#V|
Gg{m6O-=->%ZlJ{4t^1d%Uicf7wY*&gf;U*dr?RhecIoC!?-$w3)X+t$aqd5SoiCKA!~X+blfrq;(g3bf|s=OnHIBOZ=S8>BvTgJxGa<k5e1wTb^tU|smS@;
nLZsT$rwm*#KM4@p~daauW6C=tQFHgdcf=jDI|%|*{}(O-S8haAFEUfLVoOEiRQR7K)PA9BsXv?{!w^eKB``8sos|9>A3l_+TnU%=fmBM#Yw{Ozb59z_J08L
=PA7801M^g=M=Cgx7)}5oozOCazON6l<xaO!V6!(<FEc}TP%!HQD(3U8M{^N;3m4|7E|mvzN2V}1Cbok-C-d#=fg8y1tf9Ube0lv25*_%ePk#|N>^Hz4?y@!
1I1jYbpI?T%CD2wyp$N-*yPJ(;Ti?6YK(KC>j`r@whS~-9CC$hEt3cX6O%{GbkfBLpE{wsGT}Me`Pb$VV>MO5KA0(a6P|z7tDGtjaOhXUrpezBtBwik0km4*
m-*!+srS+W66cmY1|}xH8Wjg0?{k{Fz|AoR;%aZLk)O-Gs>XtQbu0*K$VRxmj^KB|{|1tzYxuRNeCsL=%|N~tYsVW9^4YRbr2C$oKRlbicn5d)l41}=Yp|I{
SvdSyHeQIXRPg^LH8~ARI$+DVzAQd*<=YPtm9^t_SIl{sM}$(T5N*XMozis@7rf1qx;z1YZD9iha>IFDlOM{2+u=w~wT7rzoBy6uj)x|bP!=|LnzJpf1|)y?
>iO(WJ2Ctdp&#emiz&An=HkBE@E!|HdT(p&MHQvUj{~i)L9nGDkkdalaJF?xV*UD3s%%e-LNta0qsC@qzfFyA`?;ykPIg+Oz$+KIL9oV{%;Vy;S@h7^h=B3+
O~e<M@Qrm~&qf&n4HxU8_E#>4hup^!p=DcVT^w8(pX*_%yOeld(N-}!GF9W!^<x;1wm+J^1D>oJHAuDT#yOPClI&(dj_|sKjhNx7K37ZTBu{qav;<f9p<7fn
DiBB{mEn_yOoL1wA&&)8%Vy5(s@@n7HY&u`ZPX?_F$%m}E$e&uA(c@Op(iFB-=dV|>-bpM($N%g9$HImMW5DOIjyfd3ov1YehXyY=&^5!>`%Z0TUH+)S0<G;
RVzS;6V#i>@N;+K*R4D>@K&Nm?^fG`cSYZpX;pGZ<3B?k%Y=o7*!H9#biBQXAl^3!+j=i6J3;+<oPUkOk^e&5*A&{BN^ou{>2qH=v4nhym$)_oBN2!pkeNfq
0y?A<kZ?a7fdp;;bbrbWR|KMI-^*_=Uln_<0K*C@GgDnK&!3_|^258GWjM&8BFbbP(fgQh7A9X+bq;1F+vGju>`y=Mr$4L36dYkB>rW=b^3S7u)aYLQZYbsw
&j@6uIDUCQLE8JS`efI>wrJf1I!1A?w75>ToFuP1w!F@J6Spr=*!~tSX^oKf-Ez6Y26W{)x2QIcN0VZqOTl-t>N;s*zJ#NwpmLQiHuJ+8m<uQ?Yzllpbn)tp
=NtwOsxgx^DOaz<aZDa!{mGX-iaU9wICP9rDI7QGE_V5aiMaAN1a>t>c<Ei`6jA9TUqUJ1IE(;C5T}jZjvJ0Oi+dC{?E~)b67Wf8<@VZ#d!H3Hkz8Es(o<TE
EGl+d)!8<P6Xgdh+b|x4zdT>3AnpmqTpp8!3FJf`wVR@YI})3*A*TK-6ex6M1-k-0B16K?c}Ky-SO37GWQMkKA|i#BUv<qf2+l}R`_WhB#R%IeKgpwp`;?X=
w39y?x*kjRL`;shvUCM0anwTPu2O{;oM1VRmfUc4L)0}KnU;XnWHSI;TuvC0`UD5s{s48(GABeJJPy$iLN8x4vCto~UX-|S8ek@=&2hCtyG<wTn6l}JeN-~F
K|PP#Wf@SUbugR1#G*N`Wk&7@*8=4<&-SK&8N9ibbw$pGv1z#~iVaX|t*z>j$M_?>st$s{>Zog{B5t^({HUU>5o;?lC@|eBdV3hm6oA-qi!T|=3Q6IiK*vCI
QX$Q^n+}5qxuQ6#)%e8932Zg!H8oQLGBR>MOq{p!x__BL;&mR|#?20mrZJUp9fJrS{UoxpH_hu8_Mi73wffSa2iu?F$MF-BG^bi=2?DI|$P`cAl23r-RpN_9
79@d`C9p1G-55acfb!wMsn3Zmo3mJzmzdFA&Sg5vc<$aAvPiJo?bc;X8t6J>h~Cf6BSmD{N2wTQIjFWmWTygwtu74G)ch{930n2tGneyFD2?YM<NeorC|5{k
;;ptc5pmvRwoZkPd=RjPcSuE*t-Fht%pV~O{jq1j*+JE@HvQA@p_QlTdiO}^fa7Hqq<I(un);m@`dTRcAWd%)?H@niX4-%Bs~?9Y64out_1IZi)RJKUqVt7?
Z+RivN1uenc#{lfgnIPYxgQ`&eB&UBkB5f!AxXWl=fscblK=$@lPjhrLOkfsD)9l~4!7-^vOn&j==>|^;rBkKX)3;YB+h-c?uw8W>kNvOHPd?KWO25bMfD8F
-NT;89zY2}QJB<9`gku0h+VpNiaRx>DQQW$>fy~J=Ms|}t>O;TzKdGZraJQg4<gW21OZ}Wg7a;2=r;72lU1n;U$t&Mgw)qi`KgVYw`!{_aE1ZGjP;kJb8z5i
iV2u7nH+Mnj?cSi&PKl<diir_ni}=wI5_&7>DJl8!ZxR27hQ=IM+i{UM7!>yL1oi=Y-078S)&=HPu*BGEKX5%!LdC`xl-Av)Dt5<Lgn8X;4E@=+Kb1Hrn206
hIf|@ml2QW4GQfWTYkrw+8#LImD|#U_3wL}Rw~OYx<Tq4-)2c}*_`+I7lKtr&~FQDf~n-9F0e%-O>08QYQs_Atxgny<Ex_6$h#lu2)P=_^HwiKRj;3$cvbLt
TQk-U$ESbqyQ5LGeA6=&X;gRR044D^YIm<cVAARHT2RLXvv7`+2TrCH>-T7>pVbX@RsT~(8&+1;Ml;n>9=AZ%I4sHGq@3DKw)56sr>c!@QF<~)?xIbF?)+z3
TTS9sHs!7u88NuYL_WngrgENTQZomu(~J5Te83{{)JmM#9&7Uj6bm=RVFer`=DBB5fV>uBH6>_JM{E?FQ!q$!()n8AGgLX&TjP+uEuL%lF`6|a=;tn4LG>-c
1&e}B_f?k(aAmoHVmxOwv;$SHZzN+L<!W+8WmhD;Q6uc^6IP^6hkL2kLsrq0ZJ{rIH>lB&NYsSeesTmu5zQPvoH@5gPhhw(#%~ml%H$u2OI?PfzebCc$>tjQ
l}9JT_Kn8?e^3m`w@$7I=@s^>61R-2DUjmYh2h+wUE@7-`zffS*RoF|-vZ2n%kW;AMHp@ORUC^sENH2hxivxmx-b2W4v}&DG@msX5;-LdzFfq1jQTw-C&Po>
C)u4;VOS@2{pbGsFbL%pLmCazwvyE1(QIERDU)p>(^zETnrwVk&;6t%v%wJ?9F`u%!o=^Ki!ZVvHOqC&3op;=WPDsbdc0PMU>q>rfdin_F3u%6ej_TPH}hL2
ol&t2VN*|{@HsJ2_du^(jKxUlA#-@6GyVyFOYP;hQlr;$*4up~l>9c*_PmsJeo(ddW_y~&4?5~kog@9ffc17>Q0MDB_W$B9CNs55V0@jx(pA@Cg#X;YYku|+
pp1li7k5me(_Z^Fm^Es>9?J#-%mjt-gL!>R*dI|x@UO@fn+urf^UzqHz;E|P4={&f6;!7jd;2Gx-m&gl#CMq5JdM!>97~T!uLbkb3{bNYJ9Dz$B9&^{%oL)h
YPHhg#0SmKd7qzR7FYC){tb%w)b~Nl=rvHLZzS_yw7!WwDM##l%J7`?pY9^eOU(3Kl8EPqMvzhZc_a$oPon<n6)0g58UpO<hB}ZxGg$B}ipsz{1DvBhnWJLV
MGNTY86bT5b+X~0+PYP3)X-nW;DUx-Cfr+1UjmL^XL-t<ULE$mPE?XxL(BIiwD!{3NwRt30~VVw<0m)=$ausc;av!v#dRhV&Jk#kxeLRF;s_>@>VIY11o3wP
Solj0MgpkE+rZquz{G}boz<ZOa<vF)hu`iT{pMkDGJDk~@qVmbAdf(O{>Ts6GR&_gWkN)RjNv{6<sho|RWj28v-kq333AT0k*}bjjGK9cY_?v@e)kMvZ(;WU
Bd3{c7LUAIO^QoN!!Ju^Xn9;MhwSs(v}mP1Y{h;CONGjIF&Wh$*LRq@sCzai5`FyipPngqj_+Cll5yv)R5ef?beyML>ID^C`bJe$<j^lsk(k>?rwg5qXN>}5
xZP=fGPBu)FiVolP^Hx{f-e|u94;oMyiWUmGc`U{r%=Zx8H-I(fo-XvMfN!#{z-AZAu>!oATE=q97np8!NvRX2Z3vmEKoQqhZ57aJ1k<r*G$qIY|M}Kp%VEu
V#^FuAI%NbQwoad;qyZ^Bc8ZJzyohi;_a=DRSUTIN<sU|2i!?4%{DnXm>3HQc$o!&gmPHB1%o9^jbvh@i5k$Kw!D~3)=aB2=<w?u=Mj6~In2Pm70w=X4XnOs
tqnS4g7_3->5IQl46cmzP-0GWk+wwT1S~yO4#MZw%`Od66*ymM4=`vhqx9vZSkd&`IKak6_ij_FLAxu5Cm;-s<vi!)&kJS@qxw7>rjIIVpS#g7W;60?oAP+Y
<&8z1GvgH<n%d%G#jY<g%S{o-7!TecgmVk6V^bJWnLr^qdM3S#a1C&Yl|FKi7+-ovKoS=6mt}zOdu6PQ1O}=h{lT5e3hB@>Ou1d;^pq|o-}-DZKFPx8jyWbR
J}CgR$TtB_fQ7DEN!ozq`gcfxF(_8Cj>oOn?v!*2Ahp98&Miv`#wCaJP9peY^ph*DjA;h`*;e>!KLlo1CSj3)ER?y_`pVreV48LgUqhE?&2^NE4<BM;IJS<g
uMNVneMb|XUf)vDeBn&8==X)C2F)%HcqC8cMH+D3^2GoX!3rmecRIhO6tSFL1yoQa?f!?0xP6Gwq5cq#YgorDrhlw()J@=rW<~({8O>2|*$L7YBHzRYQ~ug6
E<r#t6`-}V`fEG5G`HFey@iKZ%thESim{}%VRimZwC%^Q7LNV4z**;4MeR2#_TG*&)gJA!+w;}wKy73wy;`uELdds~qtbq#^dbMM5k0j(_5|GsDy^lE%Q2fl
3MPqU1pqra)J@z-2Mco~ysMX;p`sKC;OkwnvdD1eC=wsHoPM?d<iu>3AvNxY0Z0>oJQs5%S4Qp@*vR^JusQN!f##-$ctNXTZ{3>yD#I1U%jQrq;>8FiWiL>V
9w+iI6Ar|Pj=^Z2?@tZ_itxIOn(*HofVbPsz*g5K5DZf~4MGm1jX{>41+9h6o~f=RZm*5as9TUIr0l<yXWIPqMaW_Hpc683%77ZUZ@K_KkUBOsvwW<_4&{Um
%|^K5{RY}|yb$bY_U6et%wPhjbpFde)vsWkaSgXI;e}EeRQ<dLN@mUyE$T&O!5?c^oA(zN2M;2<zONf7tz?dQ4L{kWfRtjMc>J*#xQ)P$%NK->{&h2@NPz1B
`MTbLSAnpx)sy|CyoF5?f9mWZXMT+H&}lRa0E`lu2euP}0wgo_wDgB}_nMyD%n6F;vU7zNs8CrM(tlwK8lOEl_L*9QtgC*NlSPdT&pYo>Q^(73$jjMP{=fXt
-I@v76D#7M(pJ9Z#e=W)vBgr0G3GL7uiyvwTRH4fJQ<9ickeDMTAkQel5PeVuUk?6REf-42r($jr*113rKqTN<FWl00om=?{&g<HLSRU~<sFF(gf%W>CN%xE
E3zA?gV`8<O6w^uF@Zr5c|Xu_V2L$n53F9;*WR`Nwq>LLo71?h0cj5SWcwcxdC$%&DN~dvGgyd#mT#l=HBZixvyBcGkpoeyvBa`iDck@vTC|*JVg}plq=!o!
t>c;OVF<XrnL?4(>WEHEc_W;k#0xWq2H()QsVXVC+eLdtGUBnOMUlPM{~pJS3~Kv@+cg{RC@2|PIj&WwX>g9z;=qlvIl=vmj9J`>BV<ms{ifBqIEiKKZBbYu
ZiM{^F}xIH=ITU=-@_3KV@NFLZDia0q3n%s0;+)L3LU|=rPnLc;)k-=7iZsgk&|d$;H!Pa)!6#`(eU9%DV#vuOAlvoCnFn0{$S39vz}D(h}J#GX0A|8U@202
c(N$NqpJ~{@MC6@agO|4)FJ}1zCkrz>6iM?KYZ}H(6p(UsDCy2wE6-t%E?SS)Kf%qgQ`LmRR$XFEH!PcJA-;%2;dG7q;ne26u}d2fQhf89A)JQ>}}$0>Mz^Y
foP&)i{$YSOb!S~dBmz{rYU%?uL2o7RUp`bSGk9?BPyMzgj8pm2}+f0G1;c5*A4r$9<bwanU%cxPWXxYg^_uYFq1XwQgEQ_thnGDx118d_#>>yDknYJ0(Ag|
DgL-Ht>R@V28ZxD?pT;mH5BrDg4qB(PSgq*r{}5u@(FX*jYu-V+<@reljd6P40mu+%mNlKmOd|U77~#EMIyuapJ$5}5h_(E2M9T#qM9wu7`pt}dL8yjlD2y;
QbXsr&&diG^@*3tQB1Mh$LgD!Vt2^R0wf$XjH6xXL!vQ##vI+_shDV&QJ;*&Qp_|iW1UtpgaxRi+Cyb~eb<%%Y5+uIpN1;F=osFCC?n#v(Mv+o!ZP1#)bS|E
;SFqbY@pX4V=tf(?QvKx5T3l>IuXFo@qvopuLm2R4g2~>17&7>9|Xxm-f-O^uSbL5)B2%tVTP(Wq+TxMA$PxUTxmTkTwpJ|;4CAL(HJ?7d<p}?Hj)!Mk3etN
+RBaCr$B#PDfq&p$$UxY`vf0*ZZ)tV9(+uh^UcNqIR2>mm)G7nE6$b>iL4fVY{A-}es)m8O?c2e5<0*qyEzgibyRuw_1Lftc(A(XWRgCg_pu5*AUVa?<eX?~
K0W}-^>g7^Rc>8lt7YGXVTn!akWepO`gg(Y_p*1fG51%sD-j1UTB^KoU*W{#=Jqf-5fPkaJFZaP|KR9jhNIC;Ppqqupk-XL9k;r(j0ReUx}5|IE7;$!cuoW%
DkCZrT3P<6y#Q0<)%GBJmV4%Al@73U_fRM40ri!VptR4=F*oa5l>Mptwf1hwPt17|dX=%)1g!QMb6z5fYkh~U9>3nM0(AwjpS@cP3z|(>*7O3J{qMeHs4^GC
pCL=bFBkka3pIS(i5x$+!cW17d#C<mpIHd$0fnsP=oUZess<SWx?XxYCUx})d2n@dDMt2ttjeZ36woiW?&<Xj?;6J)Hsa+I-w~|s{9M}s<Q=#G5g^6U8m>+E
x&F0+7m(U+&XCAp5P6Q^fV1|4J&L#61i7?NRxa6~vUr@o+|!-{s9B(da&Dr{h@a5x_<4hz_~w*o&YmbXB@}z@KiNO0YB_SKN-gWNp2GxJiXwJrRnzF-{?(Ep
m1&R&ZD$ruGkD)?zX=a%m@Zj0K(Gy3GbHA@#lLGq4Bily*Tmod-YvIU%C_g&fyZ719VOM9Vp~i28Tsu}A{xfS*q@aH{oK5&WX%IMfNKeoiRdxKTLa_&Ck5B`
G20(3zQypCPxJC0{Dn#v%>W4iv?3XWWkp2Go(A>_X#FW#3Xe#yC{CBQ3d01}4sW28AbT(4z7k{~z*qsJEDH>GisV3JES%BRuI{lMQQT2L*+8{Zr<ZZ}vr|0C
+c-*b^S?K<H}i@+5qG^ExPBmhx#CVgj11>9d_+kM{6Gu|thK;g=N0%$PTJNR6C0<bI=D|CUOYxAHw`w!gH|U!$l`fu3IJ|k^+m%Il4P5}39V`Gh#Md;rdCL7
)6|A&2t(<ADW}*aT3)D}cnL2Y5Txs6nP`=lyRITqEVTs6g1GA6R(HxoP4MOv_>#P-Hq)ayh)i^k(x(w@XA~XFF>Ar2k%=x>x#agvJRv(hBBFY!(o7Tuy6#6f
)juV)?=eS?nn-o=lR!6@hx0R~mO@YqqODtPN3aBYRDF1P5Ui>%Lluctb0xx_ZQW(n$FVR{QB5cSO&3ME*>c@xh@78chI8bUlDbqP1W#S~#H8#zAV0o`U^*TP
{|MIqd5vOXD@>*Xs@lYvU%yu>=OzK~?~)tbG9rOqlK3;#%s@(rap6n`r+1vz#wj3j%rnSf7ka*07;n}JSaNw2z)8MJBu2pe13`$HMV6f(<w?T%|5#FOwTgBN
xCSVHz7#0Rmu}mSspQ(uQIyubmvb_MWX^j>BLC056RyVKxD3)JKig>(!CmVX$Sl(r^&)H_gS@6dXFbZaJ&U6t_EbX7P&`v*wUp?3jQ&<H7)d_sv}fMN%@&wP
yJ_Rf;6a&o)DoA7i@1wb+u1{J=oRh)G)S#dzaw&QTI(fX{>AJT_YO~Dg;$#ZeDU8v=C6(`;$69qGVW$`UpvDi-Ynm+Au$zpSRVGYuVt^i9ipxqi=9+Kq<O_!
Lf$P7f%HU(voZ1k&KwWe-IPD;A=g!_rm+rhdWG62tRRc#Z<DNe0cJTBUK&S)?LVAPjq&$UHWuaXaN2bHP2tiL{25H6!kYJzPHZj(??B_cjXv82?Zw%BV{2Sr
$-n5p3vKtP-ois?yN{_uE@JxN`GH*8gSQYL+U&D`&cH{wZPBz^`twN4@>4PYy9cK2{(($%9Qfh{$W*R}<E!HUs{U<1ez7^Vc8?6?&~8}UCt*4o@31(@uYMpM
<_c`opJ2qYkOI((Sh7=J?tP71A;La?pH|>ydU-Vgi--O3y;$<|UfZ{kT$OmZ%A~DK8PHXX+}4)as9`J~dLJRCJYiL5@`Cz>%a(kP12&!I#SXmfv&euhUbXt{
#X4yv*`&P9vhwYF94~28upbO}3+d5Y{h5d+^PBGy$-WoZyk*$>*R^lhzKc31jih5Hc<t9Zgne{XhbzWlUH?anqIVj4VPz5fW?h7-=4oP_+RXc*l(1Kz+GwF#
f6llWVeZh$%sbfoHuFM;s;_a`jAQIQKv|;ZItV5V320qA!f>c7qOIoN9;Fx#J3NQEJmoV<>)!!)!;TBNjKT`4Na@VNBvu8_WEMW!T$U)K#;~yxoZ&+eO=k+_
awFf2n2XGmV`Xlv^FXTuWnj~0C;*EJsdD4GHk6{wen!aEKm<nNU@uT?GnKx$;oW<fbXlN^ak<tpc7i&W@f;r84|yHII$hBWK$Hj$Jhb)K8Q?o5Ae;RvapwM<
REo^Xe22C&+ErPr`-%qK{wZ1$YD4fe5NTZXb8BBo5D(nsBqfpfik$}SE)B0%)h>Iikr6hUtg$|6tzXzfjM|Q2J;ywDO~4@YsyTqR6mj|+C+_){R}-J1#~2Uz
x`AgHv20ez=1PYcTMLAJ%7Tq$(SanF*nDx_(=^SQ|2><ovd2R&*5WpYj|!=tSlW28%ffp{R20UK9ocw=J*Q0f@$ZWyH^)pZAvf!camFH+(?Mo{s1S4UWsTDH
{b%?nK4bSwvw}E=n2Cw@=t#ZlSqY<_4DeSIKu~x`AxkrJNP_qp_&c4xsR358y9hW~x+e*&SinqQzRclK^YL4>Ts7ckvVfzh%O*HT=bhQLly{)0QgYcmS=`}P
ZbMt;k}EZC6ahm<HII6tBLm$B*3eM`)OLr3Mjcq@;zbtQ`6xau_<~PjOCM(uh?ar*!96bRz2G3V6WPPvxIn>{PzswE<4!TKl^Jb5RBRE02cc5n1`FBlr+vLT
edtEyd56$(;x)=cnS{b|vW+R5_=)Fz`y$K38QEHLAiwmT=DbRW@4pe`OqW8(D|oqRA^D+N@K8Z_5}BuD?{#tP2KblNa}cZM4$~(?NgY)}=IT%`=SKz+bDFH5
Z#_MdMXZQSz*IH4@j9=<e}19Dba7+CCO9_cI}jye&KEZ)R~!f>yH`WHRPi-+F{W+LLr@G^)F2Y|5=GBJ6E2g%B%bBS&kQh%MbP}gUUhDOrSZB@e#W0`L4=}p
5(e|zw#Z-E$R~n$r^ixZBJ=SSrKneDzKsx!eZZY7RN9B`R9G_c5~FWKmrz%e4x*aF<NEH1=hg}o;=aB!NoR=nAc#SJwy@!xBheb9^Eb$pd8bUuFqT_M`KrXL
;z2t8bXnm=)9SLMYba|oYFF3q<C?=??|~oG9dL#aFF58$au=EM%dFM+kf|ZRDxBN4Vq0}Zn*1b&6DV{@%mh={=e9TDaL~@n5j{bS+f4Vvjb^POi43V*(B_VA
jiZTSRVP=H71{mIo=PJ;B|5wc9BpyWW@+81MOgKduYxBUU;jALfeHYgSQK6nINlpuhM45vH6{>y(y>Z%7tkQjLdf-cxqwyc_s0QFEFN$N1xg&=`E=8PoDcU~
9L_BpicuT#9jxI&e`8=VOYaiT!c-|s+LAnEFf*K2QdNDm{G()sJh~y(|97R}VNTCK=CCP2AMU;J2E3zFQx6a4dH1c*ycKibecJg!#b?10r9??TTr`KoAb^Xr
PGmFlrrn5JfonOirviHX83zCtlCXNKUx)!W4-rB7iT$Xo?qwR@!{@h;<qz|oyZQV?Sy;BLKtnp?FF@hUD5ID#iE1coypvDK{>t}+`(<#|Bq;pW{Tc+qbr5CK
v*hhO4Q3CYP1=Y6{^puh5*W^K&oXCZd%$Apim!5W@qW_u%+KxxM<k3HM3SRtzV7OvZhCsI0DS|c?hX;L)_b;vjHuK&n!sh(9D(rKG#!Uh<LUoqPF_x>nhc&)
w3jt7Tf^mq=|Sjp{>Tc;muQj|2*+r(j!Gdi*iI@V)mHM~L!7&1qy}oSK_eI*bJSX^<tfw!FHLW)$(2)^sOTMCs(KYB{Qb>|&g-E+DghAZ&cuMv;)3}O<0B}L
$}_-?75BUB63-KLyaWMMYjeQsl-Of$7K)Lqe8D~~_qmMk-g5JRk$sEGUMe$F0k68O3?`bJK-*}V!|`(<*qAj-kEcomhVBzcM0+Sk0GGayRK~#h7+hbTvy)HV
-YR&jl}OZeMUUoUgk;LKMRm)#Ky{)N8E@4Jh23}IZdcFRUVla*QNc>=aTTRoTFLW+O%JC1v2L#Y$I*)>RG%(cpm<p`>Yn9D%S`aTQfXEiM_eu=Yd?+)*XyW>
+X=#;bpc5k;Et=V2a(&Vs&dyD^>=t#S%C+YTPv6YpEr-ylTxN?M*IpY_obZCohJ(A{)&5T9Ug|OEee8{iur`7A=`{hhvF_rcjj;RI{(7T_ZuvPd6*S8J2?wl
YDzSp=k#|bBN+cCw#@#PPyZ@}x)yf9f>IoSWgY)vq^h-MEyP=?{8_HfL^`M>gY?8fNuF57#0X+N)>tMO>Ke58)J=vID3*MjYP2f1r3v4wKOVj&Vm73C&LZYx
^4nUDdXPm*x%5<g11{abH)ADS@IB2!WNw+sU`G5^;1$$sYL1&JZg}_nIjD7L6aSK{1?Atzl5?}K(cQU*0teY2#zA^_H`vHP(0;h!!v?tqV^-@~AUk%rtA5Ch
WgrCo1_>KW;^bv}kd?55d#W?Y1oG;I^t=3)Y>j1J)NL{2b12w~Y<bZ4%%wye17|y_>d81JkZb4d`3avCKMo@YLMy!ik2&u4Fy1s-qU<Y$mR8qNstICCCI&oE
2xm%NX`-z&{LT>?fJy1T8t}$Cyf%ZLyPT#pRuBBwzMaAoU6?rItQ;QTX9$%I59eqfF^@?NSNgF8!7F*g9eL_MaEr$5X;@Y*+fn%96wV56>8K-i=7Xxm*r6RC
!4njQ$KntxS*@}GXxNQBmp@SPC5?qP|Bjl<+<7CSgLvwGRgV)CFS3+!8*5@Z1-AG$e~8N~4Igsm+r|G?T%P9&xKpFL-pm1S*W}0cP-)H^GIHMPn6u$?R^Ci}
a1a(q*{Okv+MtG&SGSAuut=PA{NmsHUJ4o9tZ{qdI=S%82w&}^-s$U5?=we1g4;L9KmgnGRh0d%_35tAYKGf5`jV&=rUi^pp#VjQl#F<pu&3@5`o-u((!|2s
=OURn+ss)lJ7Qto11Zo~sVfH_EaNf|cQl%zD^fjY_)v#?(0wji+DTgwdNL_&moX+VrB;piCgPkZeEuZ&?U%r@A(xbaKI6sgdiO>mqYJ>S$9B?;8U0+I<Ki5c
Tn=7VsClk3ijbA7Ylgw_?diS2*~5J@T-d2Bp^Fo$u||SXDl!uhfJ6LgO2zQ=#nDL>5iMl3=x)>QR8+y`aUXl$CYMEXQpuo=2m_{tC!L_QUL0P@SiBzy63YIV
qm-hyt(iza*nAJQ<TY(dcgk=N1o-h$qaP-c3f0R}Fah2{Wq=mUOw&zQ<Bip54iuhe-U~CzcxV5#S|_Dc0u6%B2Etv-UG!8OD$vJ^uI{A|0GUkd==f}xb8+Fv
^ALtpE<i=M+0-Cy50!h4j2)27%Qh8p?XBuwM?8L1&BtFtYk~P9Ob>Zz?HM>km1&?cMaZv$6pI<-<O=Dt+K{X!76TblH6$?FY8yT<P|bR;Ws;HIxYfuuJTEUd
pWx6@yy@v?6s6jTEmA<xQ;h31P4!6#s0IT}#l4q;TpiFDCs5#1N_vQ4v#3{te6cA0LztB@r`u(<hh%G;DZlrc@^;1{CSr%@J<Dc4SMumjp9kl=xoRK_fAV1o
BN%e3K5U*XBdn%%(G`tMnMZ4Q&Xc_<mJWzT#4Rsvmw}MFfdS=jKw?G)_3`8+X*CZg%%d^`@hoSZ#&zJNPO4jY?HI!4u|vHDAzc4qljHw$IFC<tzBNCU%Q2jx
Wf>4mk#*^+ke{b7t)!hS7^XD`d$u^N^2Ilvs;RO1eqgqkxuF$~T){YhS`c^!hfO+K-%29UbIT{0JDn?Cu!L=c&VS=HJ{flmLxyx3c1|vBtb@D>UDQAA`^z-M
oti+kEa58$0P2%T5X*IN0ibWRH>-We66YQj^$E72{9})i0obMO49GZc=JIb`dn!bo=O?DVBB{GV&vu`Q(=G78^3X@fen6zQ4W^^f)5OrWX~mS`WgBCBTn<+=
Nt9YOVX6Q$M)zkZsNQF!A3JB`Wa{#<{5@OstS8)stzwTZuo`HO#Cd@OyiDNN)4Y%-9zX+LjYhyWYc@E#zJ6?B1`0tu76>=AEp+D!lKL&}L5IqAqEH)O>!X|=
Cyk2NOVUSRaeNj6I~qm{#y80EQn(I65jdfzXsC72K#}UUwnUM+t$P@o{v__98T24@#1a`yKSO@7wKcsi<BVBg68^HUh<H^Z`oxRtoQiPyMLb8?2p>8~Nc8|B
O;}H<Dxo>-AK*UoZQ2(d>c8Pc+ZNm`Pb)Cn$hKuzia%m+S#cGfrcAZd36Kii-dd=v&;Tv{ab-s%8u1Cd0vLXaFYwo(NL25iM3_$;*X+;<n#?FjXjW&Ayen;}
Cpe0azJ*N~#Z#LEn71@qu&7%uwp2|<4&ATY2@F4V@T$~p+HaVCm`XD&qfIY#y4vd;rgg{)@n~Jf-7KqF!_UJpP_VK{B|Drr`4;hzxx^AItlUTh`_a(uJ2HNM
NVH3gyQfF@-xWB|S+52{UBSS?tJev%LQ>D7`Aq>THxKLzaTD)N#aY1ewsJm|qmqoS($CfZKqx*WX+yTZ@)VuodJ%Pj!xK7guu?I!|Mya5i{|Zkqc9KS$?%ly
O~LfB*M~$8(6!pJ6?|-{06(;Hvnx@UR-7Er2!9OGt}Fhh9P|oIiT~|RcEvn^5PsI>x#x5wZdo-~3qcQSaItxVVItER=Y8n~ja-EnB;&ke3wDn4XS4pN|5BoM
GUFo9m{;}{Ghc?ZpgXeHEYK6t&`sF}yO$WczIbLZNEpzXiTJP{wE^cnS_v3bN_cSNGN~_ayA*}3$rV%%z|kC~v)b_ReBb}LCl-BH)Ud+esd7^!f(Drro}%G&
LG<k+m>PoQ;zTdB1P@S>=EGw4d3<K<i+cyn5>Sv;ZFZaGR|E1gbn)^Be`5R}rTSs@0fA55i?cw=(D5}Mz<u8?d?s>#5ndD(sFVKG_Xkppp=}U~XY&X@92IuA
RFX0H69-q4lkt)Kee{6d7mbb$xaDG+kIQj!a)@mDK4sy~uqH5LkzM3`P=2`aO=8Tw$lAr3P%ef6m0L1k`AfYtCGvn0&I8CK+Is7a$H^q-L$!^~f*fcgXa=t#
yPN;vTv+q09awU=KL<t;zQ@>XmPB-dyJV8*Xwr&RPS3zDV~`6`X9vAz$qROUTnsrVBTSCP#MvG=I838)m&7kXS0ikdSC5Gh0==VZa`<!DRD7-l-UJq;MqeT9
CaG+-qKh^OpMF+u96<)a5q;kw6&B!FqTCSNLe1`S+kohIq)QgVJ(1Kw^F;sava3<ts`_`(?qE`nuYccqw?MrX;;g&^g;98A2XKy={B#Nnp<jW`G5e;W(zh=;
U(Sit!SS?85J_LS_{zH&4a`it8P+H^8}?X$fdC{N{#iK+x)MG~pYxbrT`9ym(9r#~w)-B$c*TB@cGn187D3WTjG2k)6NAhLZN_~oHCK#bG%&>0`h%P1mj#vy
*t;K7?8(!z;3R?4XE|k<U5SkHF@l9}PTES%pwo9nc!|Z&+Mv|D<fc;t;I7}FY)H#-MYvw3!z>nN@}~RP=Cir=LOGEqBvR_x!{@A&+;#NDQ#_(eu=Dfh-U+BY
V7N4Cdhcg&n~Xikdif^QZZANm!4xMPY@)4@Sa4L?QYJ8af14V&c(eLzRf?kkLM}L4Oav^P6}ELyh194SzYc;`3`_2^k`Qrs3RdS%Vqj6#63Fd|sz^0x$u((j
WtdI}(Qy7*I`noDx7X#|Eme3GkXQ`;@#>Eodrh^&&ALgu&6HsS=W!+8Myjf2a0;r2Xf{csP$RgOYhBs4H-)hWXTAwZAW9+FV#+|viae1VK4xP}Q!u4@Wz@to
_yQ1)d*=5Lq74|JYT`~6@kYDXoZA|xg!`_#zkyUpP6bV@2tm&u)%%X=$x;60q_fc`6v&b2h{XS<Uyc6%CCo)+B*h~51oKTg3l><9F>RawL@4(*w&Dsq&uppc
7KXSLj-#RXM;#hmTbFa5uQV<d66^1g(jX!}sntI{(X6kaDJWG7BIOdgR`gu>OgWb#Q|z`*b?*Xa4Nl61!n<OEQ0wF~W)0_2%<}cURupE<d|%NHsed$EaY^yH
TKq$O%Hq&#tKGv>YnQMjyfL7^0?o>N2z^R6<Stx9TQ<Sag0>LOQUQW|!0Tu6!(Zm5zNz4tuH&df=XCirSaLzTwRbwhnr<^6;3@1WKi$=Nx(Mu_6fBNnY95N5
kIn+ttyGV^*PE8vr`=K5H8B<VA`ndugAQ{YAi>1Vy26;rerYY*8DErq{W(H)<aZrUBf}WyfcPG>@HghR-a7yDOVh8<nWA{5&a7?(BT*bx7Rd7cf4<S2Lk5g<
M!2h`$1a9=z`)zkZJb2{*wYGIa%IVa^Xueb94!l1OY<}Kh)oYL5G*r9FkkvitFyqLXJz|>rnaALtr@?uA(OVx8d==6vKqDr33+uCoY#2^k5kV4{D-WGIB^N}
4<f1Y=fYp4mg29A?~cO(Cx|$p#|9U7?1{2|tu`2x0nJ~8!2-RpD&1q`c)t}j1&f=N--{E)QwgriH>l=w9G3o{(Am|U2XfD58_p0Oq#v;-9$$Ve;Wpcy&q(rE
VKGGJL*{jqsG&s};LxMMM=lA+P)?^nZYNNV7=T6$C;#!pkmtyjffuj7O}Ad%*EJDNd%$y&EHS~Mk5R2(1w)-6@+$Sc9V+RxGtBV)zLYzVsyX%7ZE`fg1!WpF
6h3pmaIcc}g^He*AJcI#seH6G=Z`ky=(PuOD_&PnZP&{@{)IX=PN=-?t7NNtm(N);Ak+AltVO>-?hs`u{e}Q+qW)moMlSU%l^B>jnMz7bqbaGI^alydxpKVI
H~D9zw=f>j+qT7FPI$6jc|KrKU<Fk*awUZ%ni?e|1EH?w^c(UB5ejimhP{%ULl)>&+`hy*F%zVrH#0yOG7lcYxJH=lZtI6}AH{+_o<8E;ue0ANIJZGm8Trdg
a25XBhE6Lir544@g{uowHbv?PIb&}+g(b}paX<Pn+t#xT3H@h{+C314UU!ycKxN;IaW}-{-}=4-C7zm6sc@EYa%x|$>9NMm5KOkRm&=0F;c~a?PE;J>jrvR;
+Xu;NV$)uZQ$roz=PWpJil(yQLL(5CLwi&QY#X+ZPoG8WBaFgxa-DiD5ROvhR;R)PhDOQjLsj4+9s+p_xS8^;x>E-4>l74RarM3V%;wq3OuEn5Sm~fIs7Nz%
t*1>!Lj<lI3;lNDxo*b##t6%U?DW$vQk?XHf_}1hCWd&d-8e7~q-sA9JTqK{^`8G{=(8y}ij`=sEt)Q-rwwxa=zi@jga#;`))u#!yO7S)g^oL9d*{%*#*Sf3
<S0BXn4-D~X{s#5R`rlZ$5n_hs?taz>lt^F)PeqflAy}Ao2KHzZ@P^k)Hh?;3iE>}s$KLZ%|29YBkAW?*8{Q2QpvD`_y346-6aS_>k>@1(N>78eR46P_3>lB
?@RGy5GjmvlTI7)89?9Dq4n3{F_UJS|EQJ}Yo&ng1tw4W8<&4g^i!;Aa@VQ)GW4<^C=1>y+j}gIi_;azIqBu=I;y7IKIC(&oB!x<)-i=Zd<L8L_xgm@`I7=D
)KNMXwvi0HSov{AVrqgLxw)Mkjw_7<9;OBF8wqy&!$CAJXj?lE(V+cCA%U~+Yj|3zXZEfu2e*gwIc2#MQ-X0*P^wdX_88zx09ey`d>qg}k*@ZNycn9DwTcX;
8f!kBG&uI>GD%W|gV(*Y(!I%48(9Vo6Kw+^p`x`A%KkZ0zB0SZSfq~lDVFu=)?F$xf;3X!GsK-afmK{A-T-DMnMY`)3ytb+xr>If*k|2k4s7i@`1d#Fd>5tE
)PT*yHEC0t1MdX~a&k$DsC|$YADE4=&A+a}@G`ie)@FT;pF^?%K5a}ro`M9V%?ohWp$Yo#+JOAJZ-k5ST4{#BT>vnbNj_CMn#2+}6K`@O@!C_bCU%>EG<4!t
`*Y`B^KCrU)MNTd+*Th-R}GlT>(l$3*(zu5p*)za?v`lknV@(Hv;VDPUM+F4vd1n~KLh_ID8f~>D}9Cp<_lY82*vhrtc!LsTK0R$Fp9pfaIZu5qZ+m&s;VxU
_Pt#{K`QAuuZ&RD_M)4Esf%OZWYWe+^lpK>KTyO(LPjx<H-TaHfzS|B^@^I;Oqq3<A}W_zEi|XUt6fmDCK*dL##%Fkl@dM>(J|)~8Avps-=r9%s5&QBU4@n+
D3rbf=3rKUJtzJ;&%SMzVbQcP6}w#DJdHLEOG;Q+cYdzHrP5;<p)qL_1Meqs-GCIM%fl0I!NNJMc2x=FMeV>Nmu2<Rn(GtG!m@4z{e|O(S11`7Ec|Py0~i89
{1GyGy0Xs%<}D|{WcjB<Ti^f(W9H+7DvfAu#I{x0n%v#&;#bh&e-;)@=v;tqpQ`9m?Xl7#FbeXNsRrm6fJVGapCh#<PbAD=SLraN3<KWrUt-EybWF%SMT^bx
6)j!3tFflDC7S_C&F%PJXSc*{r0qF)t39ba&Sf|MI(4weO~O1hr(7A-$eBDgi!1TF>bF!6Q=i45&%vMnbvWfMcrys5X6XgpUk<%$#i`_&UJoG=WQiL}l+hq#
aaHsP(V>sqK5@6?PG5tl_2J7-!YoaL+bgn*((S_0Q^dom`mZ92SC^@~s@BX0{Pms)xSuseb17JqG#r^B6AZ%p)Kqh_ZHs!?;Gx3kS!18pnvq9Nl{i2fuwf3D
Ult^v*1L{4sbZ}Jui=!wok8DM>Rt9J;!jP;EZ-YdN~s-fJI;jv-;XG)oM#_qc=C>NfkwJbH^AOO)P#cx)#0g)P*r(58lE$|@-g*UHCJlnq~eX%!i$8jyf3@j
P6`?>?<^U8dqmm|Gh%{oJ8nnMnnISz1*fwa=$+FIzeUu95KhvDD5>_Q2RvV1K}^B7#4>E90v&-JV$D9NkiR(^Sf*~udzl)T`iMS9;^L_nZfxJBQLt2=-K!xz
BUGyGGoX<b*BXiamZZ-Stq)0jLGCL*dh-9lq0FvvmQ#|I9Uwd9%0=9c|1}8Ekg56e&77=BL}mj{^7Vv8pexf~vO%hGLZ9uC&Tt5Gu1FP^An3cxmA%x9ANO0n
zye~v)9Jd1xs6E#qcY!5d4?vCHp)=lW7-J@xc@wFb)YWGhU8Bvwh^GT>|Cm=&+whOU1p~ZIR0cp<#Yz)K(p6Gdk{!ta*5UopWJgy85x8OM=zJdGx8gwFiLt9
eod;9obQ!8{KgiLuJtE)3n7>Q=~wvb<|;X3-M2!A6ZA>0JUlyQP=67MbuBya4?Ya{NR*hH(bPPAMq9Mi-pYUVERXCv+<BP!vK|2-j;s5kZ%K=AGJ>JB6kZ)W
VQ5aE)6|hW2gT5!Z%%;z!^nUT;sS1|%mJhMkQ3Y$8~sq&Fyw3`u=oz_H^vA=h^%*v=Z3bL`P^$^N{ER3%oZO{=eUon{ktc1GZ&UD{I%Fn*6=e}*uDAf85!r)
e(0vk>cJlmKo^qDRR`UYTrI&sR9#|DmuI;3nFsg^G7z}Y7Q_(%skyTd=W%yc+D}%?&$?9X3jw##WTP-hf?pGV*cOw~<$eF_bG^O`K)j5kiG#|sLNQ3#$oVP!
pY*v(O>~B7yRRbFKp>o|icZ_wNuFKEpGOU8hH5#^GOb*fE=AR0$+wFxEk$n33HFnAQh&^zURwA$?X;1ppiui_&!_ftH`z?Ox_gYRK$49=x9g=t<I@0j7g@AC
13Z2JqJ4~tLjB`wd>lbMt0vUwhv?3cCs!fnRzg;Fo_HangC|C{;L9-SJCwOz14!^kNSHf=UU0+B@2=yqZ5PJx#Rl+Vy_2Q&<QfJeNbk&4ds6(PoERQPnxj#)
za<5?n0h0Fw69g_7T=~SzU^J+&w7^xBQH{7h-U~aI2v6v`D!O<$e@&t-KT9vmzJ^Z-sqWcenrAj`4pf+GRBRaF?fHv){hL%HhB`8pFQwXZgMY*QqYJ{{tnCc
$gUf#YeLj6r-;pCUu$Ig7m(1@v4FB*<vTZ%xRp<P{f$!o33?;pY{Zso)1Sb+W_um69$;g#Ncc?+GfI49clC#FUz6jz4u1(Xod_#2d-b^U1o@>NWxKK8eEI~8
Tj&Tq!GfGUq~5520nmAhuTHf>lj6{l9r%CbS*wQm7H>B6BkOO_4Js^QD@act&q%gbRlWGd^<@mfgp3Zg3;&+j`^S2JH7e*Ka5!-I%5Ml~TRwIaHcvHfDU`GH
_&)_B2>Pj=5s~)W?qy<fV&P8SaPlw9_4ZC{-$wbUUMZb3tot;24arMkm4<eHF6u^fAD8haA(pl7l2xFWjOxm$LI<L7)vg2ysaVd(*czJ^Mx_zndi*C7b1*@{
qfh_}AQwygL8HYww+k;(Tt-6Y$Wya$1n&L!9CQ%2bpYF%=H0>x-oS14`NOJ)9q*$Kl)SjuETb7Krnw%TyRE*-t!4;$>jZ6&PU*I)TsU;!-DN!IB*7T%K5PLN
4`5(hVe+}f&X3<2Hw9B#{#^p67YT8b(z$5dU!QLqjvJ%M;{-(`(@7GIZQ;<krTw-6xVNc{VPqn+&+l#i)74oqq|JtUJ5CYCkJh+;z-{HaBkiGI9=l6n5#)D&
+Y7fb27z3sfsjDI2xmTf>T3~aHqr9q2zeGHDa#@!T50!0&~#9c(X%+-uoej3ofeOg@@`sbIz72;87S|(S9|4P2L7kt75z+!VyR==LflUyIE+@4)@Jb5vT+$=
R?_C2{c~2G-Pt<04)IedHHGS~9iM?j2xlqgjxlO3<t16}HHrrFo)K7-tl-XQoj&dRGE<YOa{Fti6{ljZ3y@R-K@iUE&(Nky!SOLesI|!lW)kvf+-C_G7kT2}
2*yA)Dln!sU9(Jo#?>_qd4)#LkNhht(L%nvi|_lV9^i&lOPER<DL!=oj6GDhypw7<3}CArz1=SO$LHT}^8A+SF^%p$Qh1;0pUHs@B0}45R&z%KjO`ath~r%i
gU_)&Pa%9}8AM@#?mpIZytSJDekK9(spI)KdE~H>8n1GnqRNn5PM`%JWS}EFeLy!rFA;5W{pkQ{@~s#%iak8CqrD`+;nhFTw7r-va(J;s+XpC%S_bd=CJ99F
xDbSu%t(<{j_1PL44{#)RH|dMm<5<Sm6a*KBD<0YcvT9w4udag3mfE4mV7*hs^A_rR+lgIo-EN1M+z6U!4)`r#e22i7>2(s%HjuU%Zj$L{DmXb@@hQ!+Z_;K
=V6;srYD`6R8goeniSl>b??_UZi9oA^bgfgOS#q0eCbcoC^k-zi=Q7mJ3eYs^=pf54{+g<`WmqO(H5JCf(0D~FDd-5-||y|&nyQ;Dg1vNg<_lC-q|_v7;aw%
N_EXZ(!wX8w=rz?FX4}%WoMB{Xwky<VdbWw=Q$*_1%mkl6B$SG90imh39mft2z7CoKunLIHY=M0O$x$7TL=Nn%bb=~*Cm_tOQ~%_eDTZ-j)k+{I|7Y6YY^%X
c|w0O4G32leFgC_Ov_HR22h3RI-3H~00`96TIeMjD^P73<7Ykk0;GdWprN6Am}C5|6{!XHsGN?qt>QIBHA8Lv6mNmTfg}z!r;u=iD^+f&OZLGd>xY>-rAtqc
=n;A+eOq;DkNK}*$$=aqUiB;yEIo8Ck%KnAjqZ$Np^}?%e`<<l2#cUxGt5{zoUjo5!W0Eom9ZjhJx{Zs#UNV{$kAZodwA7VvIJXTES{dWmr;v<YoGK2p>QI7
|51Ynsj-;_^ev2v9HmK`hIam-HKN9A?iQo0QNKpMIQr1}|HKN(o;e(xPn@^vtoey5UTkW^M4cOgY}}~KA0f>nikE6SgFtOo8vpNrTlMSj;+AAc*NN5ioF@zm
a;^h#Z6|I|;bSYQ63GIpeAEc?$J0kM?rfhjuTB$S?0d0B4TkSicye#KJD>yaK3^O9Hbv}F{P|jf)Vl3oE9pneTn(4aj|*}Wpj#GeGQZKN>R=9~e=dh743E$G
*5j<e^i%?~j|N+b4BfV=g)j+s6Q^i0HWnwy?*j10UhlJOD7I6&&;VZ@aC)wxB8=t;W$Pnbamdr*mGw>};obY>zF+VmcqacRZRmYwWnZ-Tt%2(r-f2qX4P%9;
V*NaxJ5F8G(DLZ|O`nV@TRvTCmQ3wK9dJm%4!nSc!Ew!9-!RH2^&@y?jQMjR_dUkE%4%_NQjCVj8}Rac<4T@Gd5I+XbG@}h`T+6Qkz}^e8l-?l?p18&V-Ga^
hoO7huER=QyW;{))$vzePd4>z-x-wy(8JFJxH$-Q0!Ar@@p;N?(ej0r_DDR<vUGoNSE|qR*rg#R_W(FWhLV!IBNp9+fJoZl!WSfGu?VkAp#^8K>lb@Xws56(
1Uf^muD}(-kN?lP6+?>~uEvuTs0vhuHLJUw#M!gH0l3QuJ^EXCu%kd#O0Tn;w$W8mp=7e$MtLgmO^|Pmu{b7szy9cNB_X`|0Eer679O+%g6RihZz%BXd7nC=
Oa%EB&Q0yvjOUB9lMMyE7+}6+-kM21`XZGIX^lNYm55s8LagLRbf4Qp(w_Yy)etoCwL!)x<&blMZB=ncn~-?d5@}ocReuTwspKUG<d$@*oDIuI#KBu44p~W$
=9@iM`RRD0YVcZ_X)>=JmCBK~B^gFes<;jX_Ay1y!<4_W;YpK#eX7?PxBYft?8UP`qoG{OU^Zu}*(Xg~AIdb}sU}ITAr?5R+np8gu{#jX1{6Tc#z&7_7sOKc
r|KuOC;P9sHEj7VR<giBf2Wb~`V;u&6*9Bqw@K&Qzr84XMUH2k=hEdwgwUT0oC>E40*Zzqocn9i@fa*6@8{?L*#EUCy<s?v;+v;>D=Y6hrCDch7^jg&Wx}-l
FNU66!hz5A#}ry3ax;d7ST?JgMWsJqYM?{ORHRpT!&n=W*qk0*Kabu~xD2&yt)N;VFZUcB=@ZRRWF#3YZBsvv#q%G_5k>(F^K|%%5sb{_Bu-IMUVADVnZG^}
)f-g92>;D@)$eZxyf?9#!fDSx3`c_gMhdJiUJn`PtYpjEAS5pkGej{eIOQ9#E~pS7f(PmaP$qlgb+^Q&2gaIC7pg~pj1bb&TACWR_<fuam$}PdF5O29KoEQL
IqxC<g|#}$8Ovdj-Us_TkwQ`$6$S7)yz*;NaxsVFc*SbDT{j?8gSZ{?h66@Jgn1U;nIP$pCky|B%bhzHrfU88;6opZZCY39`1s#4q38I-ysHjbwZ+VqSluv}
KffRq+up>^)Cv}mPM%V8KTu9|hX|4cFzlu&@&L1GcFvP+TB2s1#<a5W1IVP3W_W$79}KD`L=)^;?iOin)dSe<1}^dLJ~Zf%A2!m=15r3=yN!b;13H!9bKsV)
f9&!(R`8Y+3a@8^*kl!gQ7--dua%ww=fp6xWe|$2n%LWzMJ=lha?VrP>5k>gL5fbiEDHeOI5ljKUeKg!4vqZFG17t>ogz;Z!ZDp(Rn-%mfs`xhh4emJd<&Cp
i&Ad%`R>1laT&-UOY6gNhX=<Kj`r+HG96XyqNX5xSiN2Dsmborh?`O%h1Ad)6l(XM60&KRvG1WR-<U02;O==xgm?YNT_)z?9Ow+W^*=!p^CECy?Hj}ALgV`^
W}m&y_gE$FwM8|{X>7X(=aGFOn91yv-_FS4R5dTjuL;Cj9?n5XahR`dR{)w=2=oI9e&L1E>K%N0RKvPexcQltNS+i{qPXD`7V2>T+gN=xV#y~u6gjgLaK*Dw
O=TQSJFu@mL@5oEocOY1<OhJ~=C#{AFtAG=R%P<DAU5~KuFiUtiCVLG`J7CyKCLXN1_DtMbQ5?U+<n$-QesO-d`(NNC8#?p&|T4zqGIg)>I<8IGDn<6(d_*P
&MG1i$`&``+HL<0;L>3W>K^GPt9|78G27=^;|4k%P#&;AG6tHxywf5pC+jnhKPXg1a3fbRKk?w7C^%53>dH1h-qxn)^=&hWu{NspsST{7_fo}kl;`t6Wy^~W
)oH<lc8-z(_)#qboCfGwbh%`4)l_h$+6m#EMahJk-#F9Wz5yiC*02t;lnqaPZ5keLL~V!ka?Rv`)NwNAmDZWs-l;Y*9UO_T-=uGdBC}7`&=n_ZA3_lY1X?f|
O`ZVM?~PRtG{Z^~3p+7}fZzZkd^M-Bs8$L6mh?e{CscLpB?MJ<F549?0GZMwZ~t{9?g*gB@+q=Za^5&h`BZS2GCcFrFUpvc3DfHvBvJ{L_%+i)6f}6x_p&L?
<6m-e>(KhOm~>OLNoZ)nq*_o4@?9CJB&4w#)e}8ccJKfDmesgI1e>}u!ILN+Laie*)dUdcw7BYR=UG-lnyRK_`}xWNh`G=A%jQez*zm=pA~#pt`#K(1jE)sP
$~?u@veje8bXZSwHV*A6CK{i=a!>Azqi}0$08=NYc}A@JMD9i(BwRg)Rs{#b9>EFL7D<V+FOMfWlv6MdUM&w2-e-GHKiPh+#&X-->dmFIm=w-A?l90>-nzvw
T)g5ul;wqeFgw5E_b7$v7hfrn`5^>ZsY2_A4x{%epShaN-`1c3yvS||3>lqs&9IcOpqazB7+5Tg$LQf~c{4jO+o=~M#R&AG6nRm_MUQj`Az_I)R$;XjIgn~u
2haYWI98g3hI4hn9T8Qd-mLJym@A-HU*~C-Mi>8uWx4yxE4U&<yTe7=xZoSOPWR4*_GI(MRhRjlh9QNb;xd$z%Pop1d>rQuBnJ^UnbD+UiIt`XB&xj&o^E74
{I0p`m>o#=AlAlKCCW|wEK#h${e!WBO~%nv7J`t4q}WlSdxr0-=TVMkcVwB&g6I6_`GO1mI1~jN#9JoP#mV~H(nT~_L>q<|**<ioxzE&5ZRtRyi6zyfzmn~~
>1pPWLHpqz#j*0q;NDzmjH(d(K`p^KIR6i`KNm;trvJ9Z1F6PV&GL!ob9M4()eb!1VnfD8i*!M)poYT992W-|!ep1fJowQ7fw#iUwV-@*pn$&P5KFxd7`(Q~
5T4}2NJgh@%a=kxI%P9ut7eY$+vCzb_Zl48Wu4j%GjLwwcUD4gB^Wp6F>vc~mC%#Z4i14VL(8EAzflRsLHc_noOr->Vk(+H!sJ9;&*AZE@&Atz?NY@d)g3j*
e@2e>I)_Q+LjD-2Lqf2ko}JD19CQFj69P#d2A3G;j!$`g6D1Syr~PJxB}uGa0*CidPpBk{4?Ytg+UZ+EJz4qu@n>|$I%naQC{cI)6T%*m#B>%<)Kx7P4W6}2
5Z3x@)V%z}yLj-es{-943Y*Bh0Qi34d0R#JQ`kuS^O!e9ecQV|=x1t)v=qDV<a)b_jv#$QIfUi))_k}ey@5AQ=U`66ps8tPOdaR;oxvg5XulB^H}Gw7J~~h6
b~*yzg)Aj`zke;aOxNw}0td8DBQXs#=-xNBSh2`CU5vM)jJ@yIw2<j(hKm~z#cB$PN(r0yw0V9l;<s2{OOHnT2H@E@DnZYyRZCL*?t>zy7I=`tjJB%-lgA;h
)>@$s0&suiA_@c^6N2`jxml)<M~O?=l4|DAj8;0;-K;C@-L|f{kh@DC4f^uT^!6|`_f`4VH_bAJi@_#@9Qxj><8CL9NG89Nwzf1@fW9nz52{gwZ0!W~k2X&k
H?H+eWE~Yhyo?RmG|M{YJfs|tLfuLfYq&LrFi+k>9q#y%v`1MQn)A7)4_wY^Y^7K3SPTtQV$|h6Xll9OtlGH;<#Wg!{9uFL(&Mjq5#A2n53*wxSkuppDxb2l
mY*iq+Hyk&w&VR1VL@IsizC&-W&7g&=u%ikm%4K80;9rcWwY#VZ_H$WoJ)7tMiCdfUsH`sDY_kN9zXu)eaCM3Xfj^<?utI9B4@C?>h9Oy4?qPPC^7_$3+BSa
pBdgaQ5h3l&JGl)^V}j<I}A}#&{Z~U_}@)W=L-Maj~jXOkUb;xCU9=Dyxb22dR{6#rvZ8^ThFvKR4?S#nzOYMARh|qd})hwH$FR<^xn;d|7CkA0ZY*r&UP3H
j92$79%JeA+wStqY!uI9@U=h#%ii=zRLgB72Nx}iTqA7HM>_za6-o}{77f%m&9!Kc8<G1lBA0dpF$~{k2dBmlWL!zPz93?Hs$!h05}QhibwDHvMRA!<#DKbJ
%IfBYVv#iUL^0MU#$A;Oz!*&y5R9ZR1^4s`W*pfVu2E2*aFS7DDp=gLy^h=&`A8P}!~21BVM0+vV+atL(@iwdF}?Yhi;yoQl|;_YtlRSL_#2f+fdMuxLR}Wb
^?eAl(M6|0W&BRHVCGcsSkA>@`jndkHWtg&rG7q#4byT=Hj0&JBUMEMHUEU#y`hQnC8Fhbus-9`)T=IXssls8tby^(Nmv*xmBS?6>_<e6W0@hk8A*C)2&)gW
$>qX(r064NflIu?n8n#vBX3Rg(rm<_66)avU%^9@RSL7LZUXE5l%<faHB<wa$Vp}layMAqSo9PE`S+oc@V&6Piij)|<@NW^7qHYu1r~Ski230=Efo${rK9bp
R^>~>{C&F+32R$cV4_Lsvg(ZCD*XFzr*?UEPy$7V?M=`KFh-d%1KuNj;(Ey9xavJ%0|~b)i;t9!yVPk&0tX0MlqA$ztHJ1uJ>LvwE0@k30>7C`J@XSU$ygjv
9hL(F1_5^;CZGCH<o>wAH?qjF?!`8(Yd1>kk$_^;7h3?N;C>Bj!}K3$v}(d_cEVu}L!Pfto!+t@fgUI=om}vLe;xcYKX-QjxK+)k$f8TkYnNOi{V{&Gf#GYq
m($#gSPn>E>3d!NgGWQpYB-1g4`Zk462#liPD2R7ZZh<ninGblO?8Pj-M?Bq%mXH%+B?DMvMflj5%D`x3NcOhTL>)$YA9{Y%Yi^M7g(>yv4^CZEdd*RJY2lo
PI$7G(K4A~RagZs$Wu_+XcB8*I9nRH^g}wWr~&{pB9KwQi(%fEa{TH~O~wCf>f=Rw!aK)B=622RURiT2$VZo@%(AV`DWHsWF<E+50(<TbP+GDM5pN|F8>Wme
hnY~+J&$22BX=wN-37ofl{?gi6Q5bxwA9o_t1KbvN9$`ZW;&fGqCU~Co-MG6GS|2R_2MzNW4+l67QRL6_cw}>ef~8lK88AaGCKLJ_*CKJl|=-Cb5w^FHHGAq
vAfNx0uEbAd-2@V<Ch~_YDR;4`BMSz_U;o#7^>z_X!6jZagBHH=I?!jn}SX)G|TNpd_P5qCucsErn!g#Gqi5)p^zu%c&xdH<e@QHowG>1IZ0#itrTa5QwB+F
op@(JO-we-^MIjjopa}hQ>sV&Juu5j%jv7OEBxL@IkB38>AIPW31o*%LB-UdsrZ-UuXAzZLiePM>d+OWXM_u%fJW1oTF3cchT-6EJpo_XxJOhM+Kudyhg8hA
OT2QE1g%oCmUp`TFAS1z?xmKk@BQ>D0U2$l;L+8cDO4APX?RdRZU6Ub{63D7wmj&vj*d)Yp>TL?*-m|~xcM21P`!eo2JAH@Ke8*kj+S&sdpFtST=XSg;9QZ(
$NkZzL^$A50hP<!IsphjB%(;RrgP1?v5g5Yvn5UT%{2C+V5@_WjK&7RZQW(Jibfg%m#b3!SQAc?)AmAF<=RI{(bV$Yp`&K?T8%8`P>LQ8tAHL)nGyMbwvJ3I
?^VoqGa3{!Qt=hq{?@%5k>JagV=#|*5^4&Rf$h`kY&NpLsB^aM#)-=qvkmu#RYC8MU`$Y39PKr1Glk-kq8#Z1e*tbJ8A0&m4I1j=8ZJ*<BMPRwX~Koq-EDOh
0?3_uHE`3*;q|B(AMU(nHC(i(VC3V5-7-MLnAFMF%Mm1zZv>ht_F`nNfkd`xd16iKUOcU`bTKAEq)Ho%!rhbS^zQ8`BG(?Hbv=&p4EkaPXZ6YE!skSYzc>QA
^>0Ceo7bFdu&-@g8SPm+n{1;P`Lf_;ii;4@ptA~Gx<^;JzAh4uIj5CqKl5(*GsJ={ob)+K-^a0cEMFvj+)IfDy&Y-%SH(7g`)fHMZI%5^LZkRTV77v2#T@zf
Bsr`)Ge3(FgSd}xgWaS5rY4>LypD^1#Zv+;roR;%_BZa1E4NsFq$_+8!*dO8vC&=mnHkZ^V#za=2Jg{Fe`-9x+p|8{Dj==_<9SYUn%(GdpRsxPkt2`~yZB!~
ie5|QzMiOGD?tR<XV1S>EY<{7gJ83e;}*FY@%kc7I|E*g_W(uusFvN11~h~l?SKVWmz=suo_B;K^%NDz+i@VN9onr~ZpE$rFn+xBm2Y^Um-_gClR#ao>hx}&
XS?<C91iOwv$^wFOi@i*Z8HzaunFd~x+_L$yp6A``F)Fu^_W(*0{=ujO^g(}no9X*sB(LZvi-bBv@d>8?TBf^FfLj8q+f*iu^wD}&r4tej$NLiu~poBilV25
=@Pgq|L@n*(3<AJv|Qw2lWgfwQhsV|c~)$Eb6dCI>ic%PaP2i6iZZ>>s;IhNiGhPQ==wZ1gtPs+sCyuu6lYi(5FWoaUxhSq#e>o)VmA$rzz!f-pJl>9A;%KU
D)h`tk&=9$v7WvD*b=v+e6|C9fo#V<;oE~a!>(@$q~wW@|7uRL^eEYUJ5@l^F~(LztX!qaa(zU={Y(0;d~e(7E4pU;Z2^PNC>c^Kfp6tNFRe)vF~6gAqKLq`
8dbJxO>b76?fg7U3gYL{guldFZ9-iN)FL$aHY(VR?JeepB-T}e+Lg)cEw1gRxh+JUKhd&?W2@vi<ID#Jd+K#0O27WD>SYfcPnCzA^BV9v&FvEGuVnMCQnIZ#
t;`(3W+rbomG!6p_!0ndG9?7jF}SHTQ*}GtN-j8o3~bP+8UUVDPoX~Rbo`|BVj*sx(1!~c>4Wun10;yQ7mF}T!!2#0EhJ)W%R*}veQ(I5lrOi4>A~tB5D1jq
@jS=2?nWwo^(MEF8fvuKyU~4fu)ecYp(N&Z4M+=v>aB_^$4a^3nR>QzP(X}Asc~1idp;0m@$Gz<5or=(g78NEa|{=j?{^(UQPzQST@`>b?2SjGJulLhNEnrM
ohfbL0l^mh2hic}eL~TIlE(NXxR82)ZHKjB7I-;wjD{fIuWwbh+}_waG7=>uSqE`(T_~5y0EFFFm}>PniQBj$XLqNfcoCiqz@RQrx1##Wih&>0p(lLyfg9Xa
6z~OC4j~{xiCdvHL#Ko1I&~<>(5~n<{N`x5*3<PW6&T(~W0PqI{Puf%GI=@mUoX%Iq?g3WUhgAQeQ$h_s1cD<^vn<CGFQd4n9m+9SbZt2K+sfw7}FQ62kfr;
#3^8}RbiET^PFbo+M`j52G`Mm*A96vw~pLzkSb5PW?0BZdKXd;W=@pQcO$nE?=Pkq&C1mTiE8lu)Hudd<ojR+G+Lm&aBKxG({>@#{%zRuD<vn2r&HR6<`~vS
73V;@v?In!IZwv{iVogJDxs~(@qTLKq9Vll2dt*Jvp31g9Z8sC3_>sooGID4w&XXT7o_-K(rMec3{q$@A0m{XgIv~@|7=p+BRtMd_iD8U733IK{Q)xZHd4vg
L3kHdgSI+6o5sF4!)@(suFenGhD(WQ4yFQuR;2d&9V(54&jiD4p0H&{UpJAqPUA}mFlQRhVjQ*aS*KY5`6j~d+j(7uj#v`4^AZj`x#0Vl(rzEX#1Q+QX|M<u
$bli_ZF6Awp<|(^Wst7Cg`-jiu~Tj=?ADlamu)%7JLa9?<J$S)8hZ%Gyg&kYeSXie`+&9&%M*|MC;z+H<S#N0NeGeapP6dN*CTBjmvhrF1y6_t5N_3{xERlF
m=I)JUpR?~>8^sP*g6=@bYs>gH@CC~Hp62)Wz=GtfD5uF&Q;wgS5&8ichW<-HLqlfe>rtNM%}XWdRCn<XMOscwTSU1SW6XhdK?0+4n>WUv0+K;kJx0M=Ia;T
yx?y!G^+5@=%>L%Yv$8Bi!<p%v8H0R9L1}i?j+PEZ?iFrxqq@ZPnZB&T*WkaLU|RnB?K>D7e~+5>-{>Rgb3f${JMap6KIeg?%;W+7C<}kZb|P%;U_f6L>R<>
@Z6cVki}pImViCreUx3Am8BJrVfgjyK~T5H5JT|TR^w7!HapUc=QR^AeQ6frVk%>rPlULcL2e-@MT*mkiG*(ygy&I{mo|BtQy9!yR2#U`>@)4*x$i2}t@N?B
QMbz$q06~L?51V=0q{NTa@4C_9H7$RtYv4qntx}Vx0cURS>B@e-8Rq}=UxhJs<_zpyc!Q}V5k=xpg4PF!8Tw-KAO&@l}N=qVn0?~D=~Zh7H59d8|H(dbBfm`
bS!H@$;^TC{>ylFz#ds2@EQ<f_oq$4Va_Jxf|$nLBeR+Its6S7%6MB^n?$u<wd8@ysuJtFI=tL=CMI)=Gvcb<j?;%+L=y${7}Yok*K(zp&8}}NKcWQ*r{`2|
m-#Ew<1b^V=q}YLIcEBV`{l8H+~}L@DQlL@51B$8Fc5^5MVmNcB?FKcIP+^>=$gSm2tLu>1F>s6i{u~f+>{a=?3lj-Fzgh5D}(nfTpda?R(D<s&>DCeGyCZ7
8HTI8`{O@}YV>27e;0AL-H%r%bcfFq?&0a%bnR3Tyfn#!sciVLp6j=a+EY`Qf9{R)h;38T$o|aSwF;y+RNTuK1MANQ(Y4xjS~V7kB?C6jXRy%Q;d&+73&_1X
eSTdm*Pl?LvIXZ)#pLTyTNzg|ddb|vqf4yinegL$MNvIIZcNp@wxaO0rnh!g`Isvn>t{$iRG-hPt@>ZV_<Pa#^R0tVuZ|A=cO?<tR6iKNO+sJ)win0EzML8u
uzKPocg!xdKwJ^C0DmrW87%C?5S=#sDD7RGfniO9Ud)6!Fx{7jd0rQuI^sqX@SrCCU`lX!O?IXCM;X9mZVm-7I^Jm-6UMCW^Wj|&XiGkf)zhyJpsL67t75-m
Y(~<2P&kUqcBDM-oY!w6qCf<)lZ=Q%+zl3oB4}kI<zpYwpTZ|^^ve4atA^%N8(Y%TWxR;K9v3cQ*u;Bk6)kf1Ite#DuIDV|AGv_hLIp)ck874N6*cbL;{H7A
moH|FISM#4gfPRHWUd{a6Xa(08gUP#aZWm8S=-&{23OPysXB(M`G6Q=1<sHZwaiB@Cx^&bPkObef2tj@%(ydLUEUM26?6u}*}mKuo{6m0D%z+!J1qO!DIeRA
iZUM>^)8p3uxRfv8VjTuI_$H-Nc^y_+{#YX*fDcBI8cxMA0;fTqn3uaV!D!YQB?mkM<de$-q$h`0D8OFC25G&EetK&Z{9-YW`HfHjOH)`s@NJT=g$OgdTdJ|
&Z|;c1}?~N93bL_r@h9qWcE42%EEAcCS}YW8ZYrKmDXpH;&P!2H03@H@L}hlaQGls3KvtAX#B20y!bu_)G-e#ht-HA$qz3HmqayZqTtZ80&Ffe5M>`=bqyI|
SsNOSl^1UJ4*~^l!>(ZZaLP7K;n?IL<2^KzGa-|huUl?zZH1vM=JSWaxY#&Xu|-@h3RnxR(o34+)8`%b#XU|vYsaJQu&8s9()A^K=&DkMR3tDr40I$JyrdAo
j>^D@{^)aTKRdmRH+Q=u(g7Gcc8+!h{raxpj<S@s1=hWIZ2B)I$!3%HICtI1<Dkf<_19`afw~Ng{~-%Y1k0v(TG9(|P`HXl#*LhAMR4MX+8j;pL1N-jj%IMl
K~N98C{cOVR-YhJLBLjxx4dTYk@w4OmiOt9J!Ib}aDLY*hIQA8A@uU;J(G;up|^P?1MLvVW@;w&yi-mJyQe<Il!1@5KI!Ic>NR-xHI{39(sg1|DqN+R14BNq
JJgm_Np7jLqA}GcdxgK<q;kUz*ZYa{h59P;X4?Q{xNi||rM$t3YWZx45v5K@x_ke)-;*HBsGG@h<4IUe2+x9WaCGgyJvfz!K%<#fBeNvvV6Ephq=WhNt#{P3
ESfAJ0IREz?7pgMg-YJ~A+AWz%W^KNim@%C)j_{)QrJcr>P-x*d{sB<frus82`JL+FzgT>P9XUi580D7l!I9PjgyNZVJQ@wIzFL&F$f8yYss?%9O6jWFMG1e
1vGzH2M{2MwEcf-bP@BdS-*e!NHm-D?HbT0?kNsDj4>`qtpP~tv5bY7D%?&o>yl{l!;9Q9Y9sBefNkXle0qhoLN?F1SBjKE>3Ng8dyqb%V1%FL9(Crq&l#NH
z<?&AJ`gc~(0)l+D(~5d&X@l1vRbntxf~0>or||TY&c+|f;%%$U*f?a`t;qHt7414dMH?|aUVf*czv=Qv@92OliuRrG%cR*8>)%x2Odv0<PZs%%MHB;0R`n5
14ZJ@(bi*m?(SQunFM={XsLie=(xX2rTnk)%>WO4T(<^IG&osat10JkBV<auEzPMTdrC~4B?^y_7H0Ye6f=M%@lIFSRn7i6g&rnb80D`ul!;JeKHm#jM4p&x
;*39O7X8#-<_wo-NZf&i>v>}ec3H64W;bDjWP0hU%L+~r@>R@+p12BIB%aukvb?j5*quLg!y`@N9!+|FKlM{hY<<~2wT2^e92HKtYF3WN&{8{Q5{!{&Y&=3}
0zHIWiA3+}q`aOuSAlR6K62};Tv=1NQtBwT3+^I?7nJUcwgl<~*c;1c7(sk<wnIKHcsvL_7UDw2P*oOP&24z3;D4pf&!S%$)vs{(syQg;s2wA$lT&k`y?zpe
H>?iAuy6)!Cnv5t2ioi4dH3<IR=8hgx94Ts*92tnB>d#IL<F%1rnAKUO6-r=8hHrZ#G5?I6~fuZxIsp3M6`v{<d<Kwz6oh8rbeZV1>SLfY5x$kUj+yt!GFK%
ofcgG_YH}`%RUc3K;i!JPNt_qTo*@7K5Wtr<WZ@g^}*h?NT3xyMUJ1_Fb^w`t4&j-J6+|WR*1y4{v}V^{cj3h&U9e98DnB{K=Hm#a`03VKUIvhUZia~y%iU+
nMIiN`Y_3~V#4{Uz{bTaU>a@3Oe4T@=P$1I*m16TRvlez3A)lQPg8AuhfayOuqA09xy&D=U$80PG~zdwJmYdItUFkJ6;6JLK$w%G^%?^Cz+1a4n#z2<nGz|i
V+Jt7m&(KooYcX3cg4@+0Y`<9tsM-)@=*F~Dg&X?i=*fYa%BmNlXEelo&5oUFQrb-@%e!3$kKM^*M2Cio1|h|ThTcs)g>INX@4o%!TL~tD~G}7`tDB^xLuwa
NWA*0oZMtM$*1CUydDbfN5!<({TUL;v(=DD5!V87J;ShLD)ogGObjlunIaWdi8LO(KrVNR^$FSBT+|_Iandwv{N<CFg=f2+!of~}#DgWo+)b-|?zL<)BXc^&
AgJJ^1!&Gu#gKr#p`SN{2$Q$>@Kwoq*&BOFw4%s@#fpwER%F#-$^}iw(CE|6Q^c=KAy06O2OB_;MNHK2sTLjyY_XwiEg&;`EL#!qy(e2C?;IiS86&nK1v<<W
pXlWiTL}uwvtW9#B9Y#c)m$_Z`i9S4$JY+0H%CvxBIma8&bhS72OP5M34m+*u{r5ra1yo!p~*3wbT22xZjU+rP+G-%!hOo{@}EY%tR=LqQ;QQ!#7BWO3sv9+
M|kWFQO|9GB59dLdtwR^rMinMQTEv&Ab78naZXSdT)E`Er_;^N<9?)&S4jp(g!<Y!k!K`ep@TQ?|2+7?*I;>CSmwP{XuIHVtn@LUK22lCdkvh?7AIoUZwI2P
hJ^-L$dC!rwcx-|_FR1t&Fs?NArcFq0*4<aH)=eYIv1LiYAG`ImX?NKQE)Dl)9<nuI9t2c0%6Q<XG7tUDkV9NPv!%7y{%`}{lPa5c0H`uV1>CG-~f8r70>)(
s*ohC8b`hVXH{Y@xezZa1COytGvAxwOHkSBZZa35J8~pQ&7I0;Ud2(u2RWBo&v5HzRRtS7crq<O`%?v8E}*;#LO7*f>H5GfVTaT2ro=Z%0X>`C<^9hO;AwwM
t~Mn`bg*Anl8_AbnJ3ZK3@iU<)_&9qS5|Qc5!IMoum+29m`rx3_5ih7N6`eGRVIfQ`@u=H&5UMN@T#oC$ZAD3NxqxX?>)8af`gvkx{sf|NRU3W=Mtp4@prLh
C)wxop|h#W3uZg4I%3XV(sM&>->e3dRtz2XY8(2i=TYVpb6rY+c(Y5pN<}>B(Y)VYnwETzh14vOCbO?%90nr;6@qr%F9!q}pndpM6l2oJ#T3Ap20;#_DK~=e
rbz|yw$5%JVs;6u#usP-a=pYw?ic@7dQqAD587R5L?q<yA^_^M29L$XL)<V;kQ<Yemnvp>;9*V;Ps(zws^To^Q=EpR`(w@)x=o^4p25MFbk{g$&8JW(z6;Ud
ds9fyi#)4t+pkpM!KtkQWLKw^j{mc4hpb3hirIBqmE0oowkva+`Y$x^!-L|GSXRYYa=4qH_^eOr_xY;mHH0D$njAm{GWFb3=UY%Ld&fLd>m;vhulMuDb|RT*
O`g+IKcF=H?Ueh+Xr~@SxuuL_aqf7eo4kHJ{=psSA!oa#)Y+JM*qq3x8!e#+v_8nokr(xudicKmCKUhxvxZwo5|}v600H}s1d!7Z>zW03vBYQl0ssI200dcD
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
                                  site=SITE, extra_args=extra, grace_s=300)


def _gl():
    res['gl'] = gl_fuse.run_gl(GL_PKG, gl_items, workdir=f'{WORK}/gl_work', device='cpu', budget_s=left,
                               site=SITE, wheels=os.path.join(ICE_PKG, 'wheels'), extra_args=extra,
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
