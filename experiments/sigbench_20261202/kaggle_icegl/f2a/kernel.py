#!/usr/bin/env python
"""sigbench_20261202: ICE+GL scores for bench candidates (shard f2a, CPU).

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
SHARD = 'f2a'
BUDGET_S = float(36000)
THREADS = int(2)
N_ROWS = int(5759)
INSTR = ['timsTOF', 'Orbitrap', 'QTOF', 'IT', 'QQQ', 'other']
WORK = '/kaggle/working'
SUMMARY = dict(shard=SHARD, budget_s=BUDGET_S, threads=THREADS, n_rows=N_ROWS)


def log(*a):
    print(f'[{time.time() - T0:8.1f}s]', *a, flush=True)


def save_summary():
    SUMMARY['seconds'] = round(time.time() - T0, 1)
    json.dump(SUMMARY, open(f'{WORK}/summary.json', 'w'), indent=1, default=str)


ROWS_B85 = '''
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;v46NXk7pTgCnK~hTM~*AmnN=D>)?Jnq8m@8}k$AE6<}l4fLHVt-L|)M6rP3FqhTTS?r{Whm#CIuz(KLe90P@lr|pC
oBbg*9%dqCDf4ueSYcGBl2>4U-Ak_Vn=|C%`ZT5GLfNVdhnbt@h6r?S%GLrC`SMUGdBiv*9vRYR2u+FFv{i<QHL#R6!X)(m&A|3sk0ceTaR&e@+sexXy1y%k
d*9v0fYG^!Zr3$T`(q!IB5Wn~lO2(zO8yR1(JYz#ZL*Bk7C!D#dF3$@Ouhg09_F^cY-z%S=ze!eCu7AfyApLHA=QvIH675Q3g}?ouM`P5{#*8bJP$j#9Qxj9
nMrv%rzN=ozSe|F<8HPY><l3`Wwd;4n@?tQ?nk6-JF6JdrshnZ6+geKQNzI4&j9M%L0*2}s|To(66tg$#Vn+;&OPsgY`bxOAtkugD@sP*H)E?9y({-C^KW}X
D;H53`Vd+PbR>;im}`XRyOR6KuvW@JP53jTh_9wL5S1?$nKYlrUZ|45Rg$>OlPv~%d^mo;Q-Fu&_%FNOQQtNLzHq3ksG{ZSaQ;Z5)?5hF3)Gj1f<Pq$_J&fO
)1+o-k;El>b0>wu4wql_+3MnDe#(sF`FcIGaoN1|R7&J$q=UjF81I;~fE~t_wEgJW42s0Z&|`R$_uDWk;)6_7&JPrTroqGyM(5Tt?y3bIOOKb^d#An?{A`X|
Q^DB1k$tfn$VK{pD%6f_>tFjDhS(8I?K{bzskZTwY;SBdV0QFwl0+h7_(PWyL6)f)wy3oU_%w<~b%?h{eEM1Y$Uit0MB$;hx!P{@suzS1rd62ff||Et&FC7u
R^kaJ-}!mr#sZKmTySo?8O9Y}Bhl>bKtt5dLZ=ou+elI}0ImH6hgSX*+f2S7JuwTsrepmzCW`nCWKwuS2AkI`+=0vj;v%W$3mCdmQ?>06J;vCp*<-t&l3>{`
7-ld3?~Oks^7hZW5jX%F!v54$nH&CM*^HRr5q3-j0x!#TGXMb-U4-+`!8-z6!yB{;QM^<YyV-XO+bHX#8*Nr<PDk91v7o}Q&x!$*${3eY{m*RZ(w2kp5vh+y
zFN`!?WXw6NoyOXQ4oVRti#Tg(@yVi{J|}HF_K+eWhj1JX2@cjFQ2Cs3+=D%ivN3=paQZ6$<l{{!~an6>O+~!cH@@(vVotgg+i5)eXAQx9+zdhipF+B*N!gX
=5zW(G%qn_s2he4nB3Ke)8mhEu4i?C3uCXGl0L8QH7n6pYd_ETE?iQBZ7p^qeSfj&o;B%O<g3d1mB#pB)zY@ni39D7@Kn3xuX)-d)zhh~1VFrtNTfj$h|r9A
=#SB_Y{26T0%m4qVkA!5az3fW$rFO8b-wMk+l3*UoG{%cLWgs5)$u2U4kFW>7h$M{CbBM@>83=tFU0z5;d}Fc+L4a6(F%GAIe7OZNXw|>Hav{2ftxC_bkl_k
OTG}Lp#6e6az$|vFrDg391!%7bGVwiR}srRQ2|qS4WhUgEa2obfTCs4uy1hYo5Y}9?up53fHDAy@hguB>VA~?%ysjZW}K5o{%rkw3#80ss5n%fn*=n!9)6Xr
jL6m`#C*{WC*)Tnm|M=D#xL#&F(iZaF@np@RxxUb52F~Mg!-Vvrqa7dWJ@vFH3hwhG<K_P2GOK&Qa-W6{J*+?bO-3<`1{N`d~WQCwbG0{K3#DK%rsw~?cGBk
blA{vhi%Is*!ddY^E@0Bye56Tn?a7cQVjvE(H|;w4nUXlITr^g0nNlWO>CN=Ws)bE+Rlo*)0me;n^24LAO4uEf>5a*twG>7o0Lef+?0eJ(=BNSDd1R?x9C{Q
kolB!&)J7eb$v&h-G0*Og^3%uTzJdz`**~~u?$o?7LW)R$aI+cjIZKCgR5L@w@X+G>o54shTcOy;P=zAxrk_h#pdL0F|f|KYu_nFX>>-gL;-{Q#>iyKb4J_s
1!sk(ntlZsKK!a1p=*ykb(l@LLnk-~8vMk&Cu88vs|H8R(N*H%{FcZffMt7K2`Vi31fwp?`e`-@@37bta+x|Kx@#!q71Kz7mOA=m11rBnl<?za#?0PsSFan?
0Q%G-lIz2)&0Ny5<%@WMHn(c+a4Ue)bl`oZekd2tion~=+ivcff%0tmp6+`K-}at9=KW4%-OjM0tB~H158<`Im_a8C(9#(??qtYa0fDf}4@Y}2B_#k(4L_5;
;6*SMQx)%TDS^Wjindp;Bbu%F6ZQ0*c8Oa`yk<`G(~4x0oGy>!Bh2nspVrq>Y%zKrDeJ}S`#obhGdCq|1pT>e^Bf|Qb@>yPSaR$Zy(ScpB%^owFfWqHYyCXt
5*-X@9Vm`eS5?-Sig{nTyW)xrGGAxk4i6}gedOA=g6w)T>_{>@*Yo=lPSjN}`xIMi<Gn`8lIAIoJk+s?*;OtW_4E6&q2{djpruABp9>cHS&h#;@Ietz2w~{}
*4b_`|6{%pk=MQzVu-QVqV>0z`gX!a3f`tC$dKGNb7f}}4isNBc+35E=2}`Z!u$0=j}mM)`D&`Fm?aP@SShdGk4Z9k{G~1Dh}poGLTk{oYYrsg1D5lZFIdJM
S5!zHTANt%0p`6C!=7*#w;XXd>805x%QRd6d3b$ET>z)>&#6grUE)A%eH0_$rXLqhMiLyF<D$Z@floVDgC|4)JloOoX+0LdsoNHIy6r1-d-aawR9Kyh(MTC8
W@7J#qKkmF`RvJ%E8^Uwa?1-{e&yu+rZ|f(iT}puG;E20>-j?XV7cy7&W)}V@OvD0z(dK9m;(&Fl06pe?O!Um$<FrNK&#5*&@0ox;r{70YHa>@6}bW-PsDJM
HUFCIum;BgwRm;i^W*k5U}z17&JbN(?pc3m@ql#vL>kzF|CahWUS1W|z=HUN)F$L0{A8lD`-yhSbjkNrjk4xyj&yIGE&4`+(`brltkqo65FL0?z$hKv8%)8E
oCr^@GPFi@`$~+)d)sB3Pc|*r{6{8JDB3RX|ClU&vH=zC%uIn%=-T3G*Mepuc08z8`^xrIVK7;I=C131Zqx{Dfs%we@x@lo^CQ~FI!$COz&-sIW`}HJ?2l=F
q6n6PNJg3Y`_q-ipV9uMv$wSyIS(h}sOVNcNvu8SZGk)CM}E~%EaG2Iq3`+zmv6&O<Ce0nhhH{VXGTQ!Lq)w{X`j5emxC#M7`+^5zFE@Cj|m?uWWC(@40?E3
w<rA$g*IK09TxW+fBpT`lPQ|>tM0)32Azot5DcR?puscZ?9AtIh((3R#Q|Wtp4La}?5Kx~X7!o};m0PE1C!$){DH|-<Ip?>0#r4g%tjx=sS|$$P;E!}@{;SM
QP}!P&vh5C(1<0gZyx*$PK?WHhIid<QeAUzOLBaT2J}LavBw+w@v5=cI`}+ru5Dy;Kp-i$qGHX;@yNu7#?bvv;iN55V%$kA2*G#sg<Z0^)nO-rzMP@V4_B%=
iIHq_Ur&qS^mqXPj=VpNd49i^in3Ccg=!qQAqTFj2{Z5ke*VnZOLAGV-RL-^M-k94({#Kv?;k=QWk@|q@j)wlzbvNMAoLGUC3++LI|%FcEIYzroHWd<nZq7l
s>Bk{lLU3I6#f=ATicd88(H3{c=SBSy9#&gwQ!ZA^E?fwT7qG-tgXQCTvhwDYY31l=r{)ccmgcAc0R)-O#IY$K3&xyK%ygnixY7vLfQIf=PUElBvu;%NV?LD
I~r;EWqU~aY`L7JOKR;A&#Lm;ka4%>35mxw?%}&YfxqzZx~S9J!<5daRous(i_ImCb`ux+UXwB+<=`4+c?JESG$bCc0(k$B+Y%`I&8ijpPt<^S2oe0CHSk&~
5WaQi%L;ylx`x)D(2HhKMFehxT=X>#bXvlCV_y;*8QL2jRv}6+;xW7tgbvKKk=Xb9S00R^$pMgAzK)%q1TEAJ1<iK$HVERwBjhGRzIff`ts^dBK)&#g|HS&H
#9kV*VYMjO4X~HUf|a&_h3mE9g(9j}Wqqx&pp!#ALlD41cC0$+oKu`)<cTnHr@laWO9PhC_D8;-j9hInTa-vvEVXKUwu${RYkv*?pKKx}D1ilg68E;)P0MQT
8gZ@*O^GMQw}EHYvieaX!3LOQpAXG1IGD=5)CVVb1_*Ss$kz3WCJ3Gs1yGm-{R}ENdhPxB;1z~h77@no#)P*AE_VQ^=46`bbTbhk^N@F;z&05O|Fp5|&xYx0
#w8<Q0@Q`76F2;sm|pDp2jGU{L!**&_q373&u|4q@bkPFTrPjGr4}V&I)i2miEj9~JI?m&2Q3G_;(HpQEY`D+=n4}M6{8_iJ!Mci07d;PA6)NmC7vQluV~kI
ijjzEq~$M+#h85;JdbKj`i{R#Ncg++_A~lqyc(lSxT&JzqnK#3RHVd$HA22Pubk(pTsDl!WTjkEl91r5oOQ=!m%VUt2XLDrZ@$mW1^{Eag<V92lC(S42165l
U>?CCay%-YWrvmu?c6{+xE6umpu;XkMR44+q584NVU6~ph1x&@rO|)L^k5(@=wW)2APl#at(2;AwqMRjI3>6gdwinR6;^k^f%Va~?k^O?D4DD`Q8hNIWun!0
(X0oc*gTrvibQ1rO>FjPT{*$jG;BV)szEgY@!U6)33gnFT^4PvuvAm~id0~K8tSVgtSm%QAyrIYzV7GQj(a!-c0N8#TlPi}P#l9XQpQnylXIgTI65A<zLksk
YE;Swn$I0NY`CCM!<4uusI2@jLw3+MAaYK(l$b~%t5&nDw!e2OGUE-LyzQ?`MGTk42^WFN`S13g^{!h|i%~48uB}x}nrxi=%dPoVuPOI9a#uI}|Djdq-e#u0
pu2a?vABAP29&QqLTy(!_Fa@}K_Ir>^TZAlDi%|@enD;+pdkD#^+mBSvHLsqkys;WRUuTFHcO+aR?k{I4SNtx;R)bc(=YVf{KQq1YN@Df*RMk^ndd~F?{12I
VWxv<cF2`EzBD??RNY5t(CvPRYM_O(=NU=zrQ5%}5$WLvT?qL~5Z?pQC$(LasOUWzf%hq7Qx(ZyE`EKS7|KI;`%dxZZ%SU|IA||vzW0pXjx5weQvT7{ij*Xd
0<*SEx|^Pf9T3Sl!w&7o3s&6o-3p|(J3XkAlqs3VE;2ScDq>E{wFAxN$a;Verep+qZW4}|`!ryZU>6O-KW~^?T?VVo&bxxNGSIyiS-#0STlwv{j^@uP+jv9&
O1kNkZr`_stg0*tAvldP$!;wkLv5ZUZCS%n7|X@6X**W`zBOjdx;|U+8xPDYZ@$WY7SN9-N=@DReln}(K20jJg(B)in#t~Eo`u=dd7bLzT;HI_z4i6ac@+-O
l#6(Uv$nnVN8IH+h8_+MOcI25ee(x*vFg(C)*g!GkoJ*HN5Dluk{n>XX$Dnswb$ka-t#x@<r2V4EflYe*OCjOz=kcO<jkn360)xZIxsSC1nHlB#`h3mT$$91
FxS(Qwgi?ZN~re$_JrQUh9|KX%@h!_wwFt%gmaC9+tPpHan_Z~U`8GPE=1O_iwPbQJPr7YvB^?50Q}?W22k9~upJ3HjOv3|dl-dn%PO>>bkWa-CcWD5Y)iL-
txYUck60?q53^#drfG?PK*sQ>4)36vOKW0D2I`%VAfLdzW5Xpab1p&=X?PJ{7;^?{<eL&cMNkVQk-eo?-Di4gWre6+Y4ul<Ew?xj)k(Zjgs>J=!x#O#XV&9s
sIxK}by_ATu4U#JN$&%W5=)i{e{sq-&F#=;FmL>~MYZQU*O<Q>5v%$}#@I-ew4JM>>_Or&a732K4+b~wnAM3|wgC=U=6)EZEI&DyiuqXhR=FTBdqK2Jss?L0
BbeFPttTxL#{nJ1Z)X6%X2`MmLSWu>?9x@5N%xihMg(@JB*8jM|JuyTUy{>I)J+KPGOZ7H4JZDO^vNnc_n{V0dTxj7W~MgC?5C+}#*#$dsw4&m_Gwj6rZ`))
=7BT>A<m`R@!+QH`YgjcRi0WRUlC^sV2kc$i;q6=g7O>O;?JQP3|pPDO@lpCC=ny*vR&Y1X5DDv$%I}}fap`C0&7ZFsd55Qu{{ekvD=j1DH*;_O5JJCya;FQ
XAWExi~Lq$kL4pw*|K#<h@6{2O~lOGR4iYiI$4(v#GoKnfea0z^97li&@R_i$3r{QRUG%d4n5#`cM{az^pYk~Jw-bPSvZnXTj2i;MA*wle+MXgk9nxSa-aBF
=8(R`0n^*PW`K+;pP55Y10K#Kop9o7<KT05zzKyP^qEnzZ@gL<^Do6CJoT=Xsi7e{-5Lez1F6NNZ#8KCML}`1f#&ff;|S>|?Y}r|A69fz{iab~q<^-r<g)#Q
2AsA>5)^j=x;bx9>sW$1kAt0Dg^dSl?NHTdC1MQe@!1=~jNc^;SO_}4))OBf*<aTInYWWkD;bab4VQ;h^LZNvq5*W8H#Kl%&?Gig{AvJDZ5ne2&Vq;Zo<H(#
cB74K9rZ>JKAvnM=LEwo>?Z5AkWj(s8&67jxxmE1?4ca4A{RV@Yt{k^e9*gSY&FC?{oDB{>D0XyK%kq;i!vSp-Hjt;zMChw;GTZzyd9L<#y>FfY|y6=3w*0Q
`xMxDKNQfKMo+BTXJps`obxO&q`+#kx>>=OLZ!}p039c3eo8Ogrp0+W!4oFP1p5n;VhvA&$H%U>YMEx<qIVW^NO_S63qII~h^xyH5cEw^Fl-;qu~Csl1-8hC
0CZVRHCyEQo|LtRhNJ8R&XoOmF5pIv2<bui_@3QBK`7Ms2YtL^a`XRG57Xyx4bEW)%rndZvSeH2B!^Jj0IKGv|DwpSJ@|E*9VU4=S)}>YqUw|81?t=5a1Y1T
Dc`UysR}o@0M$69`8w2uiTcYqZHk^_@m+KJo|l~>^@glLiwM)gy>}}3RURf2&|BE*7Tb9ASxgek4VPSVU19mtS^KpnL$k!@>*mA}m%Ogzi<GFGEis2qQTeo3
{p5XCextQcTw^A@{4g_N9|bBoekWIRojU9j8DDg_qCg0=wV+x5L}l-*tl(_t{L*7?;oq!kdpCWNh5&Z+77D-U)O(Tf+UQ`h!#?tL50k?21MQrr(EbYvc-eh|
h_}VffgUHs(rTAT!l;_7HXW-zua?n1J$gYhKl6OFyZZwNz}>OBz0zaAim9>o=ZASrJ=cse-r(2TuccUey)y-sr&2<Yz)#}IJ2S$V9h$Ytj)YRZEO>&$z@x&0
=RHAnC<P<&k}$vOHt(=38{oiE$U?6PH34V_9W+ySn3Nag&#FgQC`wwWUDe7Sx$*^C3RqYG1XU-{POzYm=$v{e`Q-eOwJ!>taV*^h(7Z~cH>ALyWWk5B!W!wc
qBW-Aj?kj?*LaU7$I-n2Hk%amlxubbu9D*fMx849lyv=M`4ersP7-Mx#k(_Uu(&bV>jJ@Zy!N*RxlJO9!kg97TnYiU=!ghAK4nELR<^BaVlNKwbvYm(>Y91_
O5dg{G*$t<J(7h$Rj@dU{_m&e5^IRc01RkgqaC5=)8hl3=!!kahIDV(rRSKen=Z?v!@tF00Dcxn0>-*hj4C!D`k1>1jlPXwBSJkmq44gdaFp{1qd}_0!Qf?g
NQ>fiBD8{4YH=1f5hdPho~*)Cp9NFTHuZQM=`Y@Wp@<5HtU4>c-UJ%tv7p|aVr<X<dj|E($P`=%Vo1zg&ts=x{Y{y2{&X;WJJnSeDxq+c2H!}(-H!A6moA6n
=#6=8#~X5B3&LQY>sXkQgVO#4Z3Bl8N}vXQ0eDcFO8q&YU~p9pc=^S6ST1y1D>x^>a^_?>jI2vdc!+x*XS1)<=O&62nYjGL@4x<5l6I$39kixn*SlJh`x-Dz
Ql}dP82^SVL1oP^8&XeJYu~^Wp=+eI0fV8;FnBa4aE?o*UT*r5F*c?QgHf*^KBPzv<Chcqv30Z$H)CxydqY_FCwvmnPs{Em<WkQk{o=q1#hZ4j=i^yj<XbSL
#v&E4Y4v`0y_F)N;{8USS2QejSX+p+>5+|<FNS~xweZw=RZz}JmQOc4Sy*)MBsMQGAgOX<qYMqg5LGVc5l-Z5mbZn!ga7$GXBiZ}$i|g!!0$8>D}Y(LAEirG
B~9NWNFxT0M-IO0>B!YBoGT0%U=VhkoY%uMb>s32OFC?}lRgSj3q!KD+|cER>;#}h!~qMcWnRwk90ia^DX8%I<>ttjQPz%kce#tpC(?*2N)pnnkc8G)5xbp5
1)(TC6M&=>h`HkbzdD9XXht)kejw=z@yCB80`kZcx=c*0X~b;>LR3mK=(al2$gW$E33W0>5=F=6M6Hu5whPy+0k@x*PSJd9TVn$^lsWBq)7R;QD&<mkPeop#
LoV~-koRFoeVr*1C+M?HG4YK%O%Mpuy$FVT{%}lX3x|Y!5s0fqXOizBI43Ih7WYDdx%bz4tpCjD_`rnMI#*539}7T1sc^(c&<vXqp5B3r#`Bjx@JIsVO)2n-
ZD1XC%^l*6B;n5geR654dHb<THDu4HVti@M>Otg=ev%XaGaAS?3nJ?x|FGkgH=eM*HZ(PtJzXCU3&=e=j#{urUnvh=8z33(qzVzgic<9m|B>A?Z^S8hHz(zw
#+YOfKa#=8x$1fZN0w-qa|S_0sLrE1uAvZ{M)nQi5exfXl9ugry+xi>|Eg7BFbfaWPf4ekl;KjLh5Y{m+}Y6&{c;^d1p8~nq>QHUSi=w2@O$XzKcR61RQkzM
XTAp4XAv!{X0dmLt(}2`0U#1)RPSIa5iA>z1{uDilD(;J-B6$`sG00#P$)@wmd~jb_ZiAhX?7CR36t^@Jf;ypA`h_Z6%I9`df2<OCE6t-qj^V)&J`~|sO$}=
YIOkB?{(TIbzz#o8p{)urx+>0NGkK^ScLJSP$umLrhzBHGbk<=2;mF0H={;4jsDK`W9<LQzg~lV`<D5lV>y90uR9tTx^%fJ;T=2d{-QyDPqg-Lms#+|Q@dgi
U`tz|mSzVhCcrEl%4~WAwr{iP%sAb=TF|s0IC4cZu4E0iZ<HX+pArZ;`IGnQ@Rs!LGWKjK+P||-$Hy=$qMBs>ju+HbJ=JifCv<WtWf_5^KRgh()~NJsq5=@p
JBAgHN=Rtr=J7K2m+IV}v4*5*nH=(}hD%8QfFa<^TKavcXvX(bl`dglYFK?J*=w|NGpK#%J%<k5De=;0O3TP?LeJ$t9_we>Ru0VG@j38Nd8Q5@u|{EKKw_8N
){d{~dQr*mJySthY1NiVx5UAl+e_R&8KI$kf-Gxf8^c`|Y@SEhvfojZPzx*pGBto1*-8z4)yv{1eC#gEo`Ng$nmHJd;#hlVMZ*}H_;q+fRBWHaH-HE$@@I%+
F*X?D#cIOwmUadru{?Q%ZTnvHvwS20`<}wz&UU*{<j7$sG6oD}=pon5b=zICrmgZ|46JldpY&iBKw<3Dp`M!NkjI;&#rjmyC`I&15_}8LF0ZEybBO=T^_1(e
2|~R}(6$r*3(IfT3rym#iQk*Wjr&Al<<6nUdY0kS2L3CN_Kuk(xUmLS5DU67k;4}66500~zc0+m?GR1Rfjqh7yOTbP&6|uZ(J=?{Ynf?l+!=8AU8j>JS2jUI
Qjo!vADugMHUwd;WTX_<s;*%E6T}Y<XRQ#ZYwqF_B@j{0*k&=$dARkC;`}Y<vl)z(>?JSlt;O`lZ8`PzGL>`lC`#x3*_jO;DOTiyFu#HapQXfS@h#BCAIxl+
%qqzZ9K70Ldi>}C6no@4wfDIiaJXYCO0nKIYGU}j`a3UZI&aIwN!=-&^bBAc?p*S@wg4Si(laxi=zS>r*A@wB@3GMq`2joRq<u;~L5B;~1CT+U?;Q84O5&a3
m&#)o){|SJG{l(AQE?P}$M7SLwcoJM@{caX^s2lsTh(q-B*&-?vxjJos<w)C5v*QW%s4%HsD+57HlAFD#*jt9@XLV|DLPw+7W^{(qKG~^-6*$*HNs<tZFjx@
z)`a8Rb+Xp3~A+a)Js-t3-RrF@kF&dddH^D04Iu#aeMe(|D0a-8=#FoB~^%jTJm>5coal6I6X!dEiEJ2cL4Xby7*~<%m1NNiz^bUw&z(MJqz)`hFz>l1W#@)
i*wFXqEZO9r`w0+Ra5OoGa~{i)DjP`<Nt_LON7j_Rhwh6K}~F&CpA@YQx;lzpPsPheuX{GePt#H37haCBzhokd9U2xlIZ^W`=0n0_XiLt4ZlfllS)WsTW38_
UC-6(@XNZhGu9>!Vp383q9BuRyGVV1Uq+zq5&n{~8;r@7DW?{#kTl%*S7)ywu#hvKd&+b@cw~=x9h2OjoGPhf(T>ODWtfc9K$}YhiHAKer5kH=15oMnv2}ol
P>cHH9tSru4BBEy$2iaj^lvYoAxVUN{2RG{zB~y`$sjtG8K~<*qbXs*WLT%3Gt&g*?GIKw9bgo4lyF-(^*ORL5wRadChiLQkEn6-H5%;&L4QZiTr=ttNx3az
foE5uPk#c>iydH;Vp+eM3IztB>Wa!mk4YF7D`OnEI{~I(vFOYXmWvS(iv`WVf-1gxp`v0Rp+!#KbYew;7)-J=zf?<|)j1Zg>aG&<b@Ph7nwABZ%P?w9{<5w4
RW{o?cIkw2{+6%-JS(PJym!OL5Ip&G9G(IA+3C7V-8oEN?dLfcMJp+jGv1T7l;Lm#w!|%L*)mK|jd3igJ?jlvl|q3AITz|hA(7pI*oh9TM;3@F@$-&9ja8Qi
c;0{oy6NMuZ>P#~Qs7|}Kh$@&`lx&u34Rza7+pZP;a-vZOCe1XRI{jHzRXHn#f(RD8T1-<&-JDjZ_FAco<9uRFx^$sd}JGz{Y<W%CQ@-p?x9qw>ovUMye3QE
QMbO^(TK?Whz}1Hr!|I~63!=bWl$^@!Ovmb&AvuI%_Ye%;lHCdKsl>w5oGR1F;w0r{^e@^W_ltXL7iJ9KdIm^>SQRGZ}3ap9QBCdW>#b1neWcKEQv>uYo(J6
O%5rALh28IA6OAq%;M=wJ&i`ftS3#Rg8TB!9-aW!7*EhvB5bs9&<2ukqR-K)e>9M9cXf2E!*oBhYO`Fns+EIq;N8yi!ITU3oSk{_n`_VK#d34m#G(Y=A$ZNZ
ecaHLJ-I?iH;W8BIOaBb(n+wqOCk6cdTf6h3<i*VHTXzy93gA}4~1WTU?sH(t3BzvhG_FDlAi{usk@G&<ucVT^be+A7e2Zs3r*=nQ8fBFL2TD<RQ-Uc->jG}
t?QE^xw_w!Ox07&(FNba`#jV<g_+o3l1*L)bsM%CTQ}1=fbkknawl~b=H>DRhOW<}ryag@b7YG%2v2zT)I=|`8B~0TLuNRgawmy=n~r=+21n+@wN&u2m4Jys
$F&Vy4S>A9G)P1$&-M_hnTsi$XqzR~HKtp!qHWF#O~P#BY$_g(nJhBarU&fLj;<uu08FGetEQN98AERvF$D-}Cj5C>O5N&8OL3$vv)d9HbBY(KKnyy=uQO+b
%oX2wCw)IcVWHpSYk<o+M{93iiGj^kTWdF5^8iwkucxMq%gS_=6#Nzah~Kn8Opq{ZPUd~@EQQ3GvI!b=$wMkEIr&eV00vzbJ*bi1`exW_G+dO9K{ej_Mv52U
0)CS8TUMSp!2^cv-;>dRFa1Ll+N2e@m<G>(ja_DG@+29t)JK!red@++N*y+1hQSVo=`Z5K{ApI}8=+oJjxNEFU~Gwx!0%?k`qu#Rdou$AF-mxgU}m3RMJ2S8
gLq!+oSp+*#g5`Oz(FrXOmm=v#B#L2@P#B6fHkF$hfOKB7cR<1!n;Qm5oxBBrI)xBF-+L}FF=~Oz^<U5SrjdmyHehr4lz%rD8w(y57stXFOmI$(}ZY2=LDHF
%yX7|k6}>dMrbMQ4=-idABj>M4}nNUv}2yq_K|ja4VTo&sYx}-d;^i&w$;_p3CT1_cGPi4A0!bOst3~w;Zfn8Hf?vnqyn^tmrrG7$)YU(6sry!t=`7>!NahV
IZYym2?$v@>zVKL$|oTi2s(5TVqRU8eHk}j<J)7=cNWM<WSM<pvqQ`zFX{i__7gz@fr&(H$;29yX&fp)4|FcR`HOeW?~>9zZ&(o+Rt{3@0lyU|-eN6IAnoV{
!g{(orwBVUcmwax+D^+}ew1g?`H}3zF1{8TiD@8l4Vu)hAGmwMV~W&epLA)o1wEo7^et54gHpJ-g}UK3gfX$W6JVt&Fbh@qQu+-JQnY+SCuv}X*vc6*X>L^t
RpvC07~FpsC7Y7Ljx_6KEI3)$P9=6z;7oV<eN=@Cc5F;LZoN_2v36ZyDi!sP*lS8LlkCD#<OPxZ?AgF^Wwz+818uE;t~C%%jm<ujsSg`cm*lzcOZY2h*I9As
regucXoqrf2j(UKopnzD3eqcrXn6Ui;ln})Q$C)SY!{h(d-R7sQR=~XDgp(TTv|*}jZ|F(vcFDrEY0Fs;Bt@dCM@%rMr}hYF2i)>OG*L86AS6{^}A>;cJ4<4
6L;N%{x22~J<kE!6d(O)oI7*&ZMQgzl@_eH?(DZSCm06p*BqQo1^6~p_yr21f<>swwf`w|43hMZeOmj5Y-geUMr%HwX(03Gi+&!jAU$pMw5>T^$Gtew#v-)6
gvH3ITa^#!yIv_ETYjJg97n-4uiPDEb<&Qk3!$9(X_F9}r1`6;?kM=HjM(mJ#wQ8_4<3nw3av|=m2qY;V>B_8vft>h;ZCZ!oc$Nlx~5pY&mq`7eWBqSYx=oz
h0XSN6cMX<P`S~m6jf_p0UF5OCqAl_6m<%4o3B1jJ&C}AcPH2gwbCmoX;FOau}3+IVHT)h)OKslEFVc&c)Ktml<@KALU@izaJ-=%uwZ+p@2BO+`^P@&jhonx
P9nrpQNvkM|6d+!Qg2Q0%4={iQ(^OI6R%SnfRjMU3tD&0x!p~2+5Hq2gWm9%h!vF<($=3QUhD-zh=KIQ(BYMr0SXm(&6V5YN~IhM@d?IWfQZ5NWVH9Vq*zf_
=P64}oT(0N?ZNJxpl_DQE*)UVh_iqyV3F8m*Ool$gXFdjajpEc`_1F=hse11g<?r+>cj}mnbPe?NK$~siQrj@*aoQaKCbpg#~?U(Jt3#b@A|o}cT<mFF1O4m
e^boWYFRAPY8Qa7+)+<ajF@rN^ou3EFGvlvU>ch}OZdE{ImoR8Hzx&XWpc52h+cBCAXn8Jst@+pW&?@G9w-xhrrLUrIMK;a4HCjN@+J}}SG1pE{Pw8l^kGXL
v#ysl7bl%T*E!@&#^R$NZeUjt%yqrQGINj`LcU64GLteLuUqJv-FyU?R|AQ;alN4MMS%|PJXZ<Z@9AjFrTta{Y8;}l`7XCSCla4vW7?o<y~R!wz3-btWJuuT
$Vce9@?*QJ(T}@76&p*6uX`3NFg=Tkv=io_73+gmwsSm!!>vN=*aoZjy3UxUih{i$1#+B9JgV2jFVFsCn@n!l2pvtIm@h!(m2!IPx4;+W$X*_Mv|LT95=p+e
LSjaa|5k<ChQq>b5%|BpB+<53e+M_NC|QDL9HqsLg)<c?dKMSd<pxpntr$k)<-z3cT@nI0aV)GtbDASv(6h@~HoEeu3(rn`5mVR3fo&Bv_Je)IGoDD-pRct5
&NRqw!3OVJlMtai?fZzVVt$M45Vwy^h7~Tkyhd>(!kgNjg?~`-uHfoU5}X%>%B^qgCV9JF%6URt2*U4JB@2lY-eR?;3(PLIlwO3V;oNv35iz286$@6C_F3wM
cHN(CzZf+fAF{T2-GAOBpHMIn81K~pO1Hgx|Dat;The@iATy4Y4&jVME;OE7Ah@s|YNraOIb%TUB!Wo1y0u0p$$S$#K@v>#IYyKnE)WBvS$wnXz)1HqpfCMi
l5IShPIdfD17$8r8Vq7?%-$%VQVO@)(H=K)hhM7=CRqG2)O`P5iz4W1vs+p@6}@3{hpoU5CnmOb<|J&saf!!}Kb=Dfs3LZnw(6`*cb_YSw2RhjZwn(AZ>YTm
j!o0}WEuE>-<{Seah#BUtr02AP;p5o$}ZUC0`ci}f#=Y>HUpm1jIiL<$kulqX)yaT+@gyn%28t+L>Db(EG1ABW!99e1$pePZWFO6u<u6FmfDKFV&rc|aH4*8
#efQbR$)b~D%&cVJ{^C(A%rwE)O@MAVaA%#b$ERFq&%7mkrYHkp8iRIwxP|hh4)C=g*r-vUG};tKi5M<G(?()M%qhr|3EwWG~KkDO62s<d+$ZhTxN6=oW?lm
F<zKKx@Dr~o-dI<0L+?R$cYsG)TH9jIuV=~<<SO5ZGK_Az-W~-?I!*P=)iFQJT@R)!;pS|5dFa@+eQU5xqZvEsIcw>TrbAL$T7#n@2~)(Xe>ex5PtT+Jgkk}
p{PP1%qEM6Aff$8PlJ^n<sL1O=(0);lo0XQLrP03cA*yPE+>>>tzr_XI_D3QdJ$3yK3sQRii!+{W^&+eB3-Eo;p<P`kgQu0O$3A~R>IhtDfa0o94^3#pGD!u
`O=VLTP`<w;SxD8rt`@1jUq;1+O<)sz+$Q<x85q32~Ap>n{~Z%WYCk+%MRf&w6<JK189-kh+Ws;_^CW!qzx=ePUkzE_b-ub1Evm)7myZHO<MMxSlKSSY-`>t
Foo``y?T+=*g3^D&URQQ3Nj4C;E>wS5CtrvFp4?F1<ztBYoV5VTF5KHoqPdQe<N!h5%3I2#RzuE@nOZZmePxQT(M74eE6(5C+VOIV$l^X8}pJ3dhy1p*C!zs
y0K@(WDb&~+O;)h7c1N$os-N|Ju`T){|Q$@F4nx&O+;ZJe5yyi`GfeTej~DJjAmFid1}#ITD;e$+>y1@mGv4&+*sjk+SxQ5VcQWabMGKtZfRc$*Yl}~Y*<y!
&jtR}i}!sH-x|1S&IFUV!r-Xg-|w`mw9B0fCR=UP)RpM%O{cr2+SWt|jP;bOn;BKWmH*a$=+KKdY#-=pWj~K%5y1eHJ&In3H*<5w4Mx*TX-*?~8S;w80%rhE
PCOytA_8GOYtf`x++uYtUp6O-ny@t7GV4?%!I-IccqXGy>ZcLo^TYy50hH;F{^vob>w!InZ~{P3CG221$@RO8iP%0R^k~#(_a!*`J=;RsrvKh<2&-;K+p`4%
D+`|Ji(<{7!_m4qXc0N$XTxuQ+7(DGsLK>1<n^_M8)K@-M<8rc0m{uu&4+fGM6E2hpm2qn12oVC)iDCq^pJWa++>#xS1$G5!%&)+W*LL7bkK}KxE{FA?O&Xa
zqnWrdB%5r;Y`q-^29gEvC=qqsbfe*?Bb$*^Oc;<Mrq#3)t{X%Du^2jq+LxWOK&8DK^i>h2tz>4Q~5lc6Y<+FDyQ!~Ei}e(z+@(;bbxp-?{}$%QQt#sq}ug7
tEFOOrp6Uu9iR%Oh;b_?HgJ-}7TxH;L3BizP~MiO#u>WgJsy?zuXJ5@{>?{02cMd|^9Ao#6cM>O(Cys#Xmlhi1eb9}0ykhA<sqQukYQk!=389J@(NDN;h;NJ
y*yLU)8gNSnEN~Gbv1`gx#gt$WS81n8OfgA9s-&_ADp%%QH`ubZDk!qk)pR*QNRk~nw-L1UB3A*gA(p3T|W+2v^2-~=6}YUccUrkEEnMKi<{?x9N^6`qARU_
pVdWBSwpXXl$jO6WfbnESb=Z!Lr@uFPBJ!b8Gw1%UH%I1eQb|P8hnJKC5@tR&A;y9&<h3b!39!T+~6Gz(Hhi5^Z+1HORI%}Lv+=qSkY~6d?f4KIcnU6TW%f?
8?ed<YaynXcy@3gS5<h(;psS*MW@eh$-*QGnvV-y1f7@;%Q%OcHZzvrqm55vrzS3%`~ROw>E#oT)tAyCuOzS>6V(x8wz-q>P`{$i0zd)$4(yiDNftwL+WO#P
#FqGm3`z*K&%tFRqDRDR8CpBlM(NGZi0LbTUYQAU;d8ZyzyxNN^S=}Xt>7njkpiFqC<q5gOp2Lvo!f2|sXXOtjNbh>q~5)j;;uz=&!;=BRB4TPmGO_n<B}2h
E|_WeEDb8%2%&Haex0n2P}X+Bbo=EIVnM0qkH5knk^`#zN9)}GWnuz*!7N;J@eRW;A38_j59U#A2TuzlAA&%V{35_LF;OLlXBC7x!YePd9V|AnSmMuIQxLV$
T^$w^B9PA33uade`-{P_=(X^EE7-)mB6nc}^`3@GJ~_^Qv01~_dKAYof15rZRp!^(0TE!o=>4HL2+(8cyT#6at|CM7eh4fv`V*h{))*|mYb=Bw&TXf3xv1uV
!gX|g`RUh|mS%P3LvNC6glZyr)vv<uWpEPZUGtVTa}L=|vX7<q+OYEhr;m=UDlYUs6pTNdWE80g1}BgbT>`7G`m$K?@FX$A$y@r0fg7YLhV4a7pTOAQ*&R;l
e3JxH<Ze)mFl{*7(p-J2-H*>QP@ZTZS8z-jjT_FN&*iX9RVzQE6O=TND6;x#Aa-}zN=s)bqAYWf1rO*8s4%1oWOzo0Ph;9$4{aMlR^EC`gbb{Ce4yqWusMM4
9MsVhVkoq23U?g{%2J?ILwhW^G~_-s(Pf2TIRY=_?x!`um%s~G6so@}>!vR`9LSeuxIKofP;r3o40NsMbf|lGg=zH~mWO4d-WLg}BMaSD6kE;|83seb_=eoG
6keDo!qF#ddxRGScdPtTfwQdgKCpBJ1~i!3a#Z`nMjrYFSM?p>1Ruc@g};8~0@3f|zgv9JxNg~K?#jZX33fADgAs`R4Aq+br%T5GMcK+_BNs$irOA$affJkJ
x=zX|Yzv*u4mYR`ZGt&5l3hA7Yo|$=tWx_30Qzo15FX2%BC@mpU^eU3UpNOYyM0irD_j?Xg?q5k$v;KawGr{ik+S!n-Ua2P6Fu?|g>Z~%x;jMB*Ec?n{JCfi
(lAqzBP>$~0tHnXYu|2K9|YC`T-m@IFm`rF<((@qrb<G<#^?~ClL9|p3UJNa(`1FUYZO9mWMk^>V|*?!%%TJ$Dgc|A0C2htUud*iyZsj>9ccs>7DF=jBNp0B
Jjk^}f67vS0Wdrz@A={H1pVnisjbDgEm4~(yr*4c@z%5tc_dr4#@3v0vzuQcY7{hff$~hwl)H_0A|9h$MH{aLuh2l<DBHrMm26lug^EBKNgmuO${1it*#YxT
05PcIlVcEH`PG|)n(!~V@vP8=VvqD~%KVBD30PdNxtqzuyW?+Ag`C$t{tT`TL_KeQTD*E|T{i50v@CLP*;Yp!e_!ztJOmom-7%6kK9b$$8j-Dd6=EM6#f1kd
`~BnFo_E5Cu+!{X&6oD34@3L^{pni7)d^*5@tvz(!Uwo7PHkmz7NK!AKh=~dujF#(RKveE*sK>$9yiaPmrjU4jHG?>w<#iDOh&xC`6R&mTh>hNO?YJh<jxTL
?b0aT9sz7GG6ktsh+XDwgr?caX4AY2Ap&;rw*6BZS|v<uqWnuySNCR6Z#7pn50myZ=$h;$4{7B*XdY*zM1#SKlp7yxO16vqwh+{olrB4=HjujpIX1ouP4tH8
hcElx*spU!)5X>~JnX{lmrkGkEXmf4(sD_+qYl}u;T)A9TT3$ealjOs$b#s>l2#iheSsB2cz*GD@U6f#JOeHW^U4)Cuc*v~AN^hE0R)WJ?;Sh2`IekH!`}!^
FBVjrV;(@>&%)|7Bx;aADfsLUvhLQ-aF{)IRW6vx!08Wl$8OH3x9yZ{<V}ksyBabGTVV&A-fzH^w2Yh$Qs%$uGClRLW1gTGlbh-n;Zi)<#0)zrAgMD9@&cQS
C*ZGj)fTSXNf4<7T1@}Chm(hKa20f|TVLF^)IIE1Z(+K58-n$hXsIm5G!Nkzc(`qw4pe3#zcrJB4iafx3Ub)&qr5?rID(rfBZKG(!5J=PGZP72(jz0--2F5V
atE&d{Jmuc@|?87*2i$HY<;J(dBHmfzy%B>;-X(Nx{LVc{8oS?{}L=YVxZ-UbU$Nz77IU9ZnQ$$n>c_dRjvZ9g@l!PvWQ?Ayf9+~^Ay=JQiE87;keMUK+Z20
d@L73c{q)T4|WU}KiQwl>MAx*;(vN)q>ZMxz23y?6LQr@&Vdw)#l8p8P12*I)sH|3P*4yIlV_AYOwu!bS3t50zP4GV!O(_TN-jx;g<Bi%kK1*$zJEg(pGvXE
Rf>sZ|9Nm-$tBADi?$MeZBa(|dApyW1>YNS*{T+kt5VLmxUPfBy^Q0t4ujqX*nV^!CPfOBfa9;N1E#iSns}W(zza?mU@e}ER<v7?g<5Zx5YZw;uQfEAu3$Yy
a>WjwI^A5L#G>WSDE&u}AK0MPhJoD+1<8niJ8Fz!`=7|ZIy>`&3aIsKH;ju*4R9B>I$*3PEv7FzDAWr(bORI@`fbFKV~nCyqE=ePyUcnT&oEJd6A#RdmSio-
>QyRRQZBapb?AZ@jt*QHRvcQaPZDgxJhyX$TA^O!TS9H(qi0iUWfuo}bG#hW>VVV}NPyk)RCAcTpUH(8ow5o|%xZ0dc%u7T@NIa`$W838-qxDGsZD^x$IZHj
&pBJl>U*sW!JGB8rYb+adpo`e+{VR00`WB7MR2XRvG-;f%eozTz=C<1&pYOMYk5u{wP8=Ea_|g`*|a;mNpf;#ujzkjH>(M6GL-I!FFISRsP3AV43xjepX)0z
%lmwzNy3dcR?#XwYzA2r8XqcPR*^F#Q`wMyZ55+4F(qYW`6VjBOtM(G3?#VdIG|w-7wLbAEd-dN#<3ac>?K-_Pk3`*ekxKu@;Bo1x5o;tXz?zpS40vE?K^^S
O&1ywby!iHNcr3iTR5en<Vkj{dq6n6kPrgv+*{Z-dP(Z;dgRMfKjKQD8%4>b`gjjyM<YGTp&?jXMYD``5&NunrCZxqkR}SdWjRdNce%xG47*>Tj0-Ir&8G3S
Wo{|oF)~7NRD95>f~+j4z^2IR)VgOe6u|YhaF#9D(R#wZ_Sb4jiTPM(vyjW=`}_n^O5{!K>)l`~@a84K`SpN0+s=Yiy&3ea0C8vvmsj$kYBa<b5gm@hgU8Vv
DD4Sz%f@Wyrr=TaJ0zw8+_{|2^)XtYEWQm8HM>8G@`Gt#V?A^L26jIgJo(R(EF@>}9bk(v9D6M_NfRL<L1V^A0}`g@jvg>NUgjSl=jskRpTXiOpML;~Kqpsv
vR9`iZ0`R6r!K2$ZKNLQFfRA4b&B4C({wpfnT2WUZl7=Bt?w>Buw|jkpX=OHdbDdgjc=D>lDfZ0znZ(i2+wY$qlcQoB@oqi6WDnqk$loOd=<uF6sd~rpyYBQ
{cmFi)DY4Uf-PUTy5x%pq(Ar&3hB*7_<Q`gxKM56wnEqd8>3Za5rp{8=8t;l8W419c!#Z({^M`Ha;s)y_Hm}dwpgVi+Vl}*8Ac3-v~K&t!Oaz7U*+tExhIy%
Ac`q!e|DsD6G%9nXWM;dy-qoeY5C&bqX*N6auJ&Q!gNCw(O^+EC`CybGDKOF29stMDQE`uae)jz8L1+W)b^HpkT|s?&=GvHsNg_-fp@f=e1q%CvOmO5Ae8+K
t~b7~k3DkBOHrXe4PZEp%m|Ew+)MV{DJdB2EYdLi)K=2kB}dmYkm5as%@hjW0B#SH=SbISX&M%ulYNhM`JnCx6=N3YaoK1~7FrJJtlL=XsDmx^ZQH7Bchh&C
10#|+dgc}@>)y^OUIHKbOU{{vgMY0lAh1t*z@f_ENcl~pNm6Rl2XbG+=5emiJx3)I`uSm55|M8JJJ;nw$?Ph1<15bO8p{F9nx2=A%$n<eZxmqV-uQgEAsAfc
K>B(cSebj4w5X(oHowgC67llSf-dH?o=r*WkKRgU1Juus@1~Mj$1jA6iL7e{R-V(B^6!H6+n3wZ2y0vT7M1DCZ#<ImTc|If;gKHh%eP2?DeVOyduU%UTggJ(
kOxebtkUjc`#9~^y6rM34@w#?_(e^Y2q7=qwW68^{Ga?8Vw7Smb>bERzob_ZVvmg3K#eXKF`^0pd%vmiY{_l}L#a9q5XdO6H@Ad?+BG9W+a^xUhbgT2idh$G
JB=FOu&}C)yS~HG8DAT5>X>zZOZ=trF$=Q~_H;!?R-SE>ayO`w5@WLP`&Rf1#T-Z*6L<RfedX2kP#t!;bo+oDy8(V8kILK=)RMCE#h?QI6$8TZ#$D=opt#B|
26w8@Lu~giwj>d(x_8eOM16O++Xl22$=D5;0{rT-Q|#;0fn(%x_E*x!o{m6=T_dZRT2T$2AVaBM;KPQ!;jV|wq^#@6f^rkr=maiJBd7P;_ln0Dlz|h~5OQvQ
M^%^5SWgqYT@`z;?xSp;EUvd-O66OMKYwHWvnSo19t=hvAJ_4P%wwgoDlue#W3f7aBHU+nq$3|yg{?P{d3%yS_rna#0n|kP1tEz?R`AYwja*IuK=^Q$LMIas
{mUYTf-Zli`JfK20S^qPq+t?_FV{`*7&|Y;lo1f>x&{khs%JHAv}|>C%V^b2xdm;M!iaw$YCekN@l_SKUjDf0^U&;{VWuK`m`R$ZU77p~jJ|uk3U>VD6<C@9
W4`nWR#YB}!}F7tf!=x`#<$+#TZqO^s&iU7CF5h_8F7*7Pr<+Z@ZW+rLr2Y%9Hdu-7arCW!$WlYWl^1hgLZQpVAu_UC|6wr)p3=UfrG}^5%j%CMy7M3r?lx!
Vl%nN9zU6QYgV%@_sg13w`i2GBwV2%<KiT!d*G(*$6hrHX!ZSxiB)zbko>6+C?1Nl|M}v<uUhC_mwt_;Cwu*L4UsJ0H?Y9Wi}*;(A&}<(Rxvo1qkN_tu-WQE
Q_}Ox130oS(MiTyTEByHv1{+o@!F4n-FS3vu)^(Pg2G`v#_+e3mJFs}=aMhi^|FMVR-0N0a17SlM44?{4baivm{~pKU@%Caa8MeC>&*h^IQ$!`mlJl~J-sb;
V`+3A<HYjQECp%x|KHu7R@0Sg>ie0$;-q+A8kz@JgJ1Ln<TGaeUU0PNRP^T#43*_6Em;Wu)1#DO1xH#txUgBnXJcUR&!O3fo|(DsISEIg3!w{uF-}EGha0eR
hs=;Zt;18}hTY+TeV020V7x7|J?<zr{WnAhq?2&J^k$addD7_haYt+DZ#ZMw4(|79K4mM?1N`OCf%reFWaN;~4Wx1Ew%1_~`8-nUHLkyo!?V%{U{qEZ&z)JI
ijax~4)Trqz3^q!0Mcs<B@6mnhej<wRdiG?dqjJ!v-B~?Pcf+0E6|80SK79Gz?RJ@nK5VX&HlauA5%`^1ebwurGBXL^pO-?G~JAh(0uG!s2rA9mw*FwtQTDH
EhZp0@!Kt$&+8zsyk09d%C$@&l`xxm-*G66cqupj8qC1yx_YG%sg{kCvJ;muCdNq-*a&ywhP9xe#gP>Wt=%hi^L)6n%&Hkb9ZGz`8BTLRlT$5$0XGzDia7C0
=}8&$Nt&c`tX0?5yuOW3N+k{Y4Rt6Q8wvW&7|%{eoXel}c$g>GR8O)?8#n#6s(;~}m6YuE-1%WXVn3NS1$vy~>wQ7`0GJ!yg;@gkYuWF5uMvYl-&jSJ$D5o-
tYb36i=ak%QC0rXh^_?Ylk#ml-oP|O_;1l^)^u4FND_$v_ndj*dqIS!iYZ~jcCig1znSY<c@{4rLc1hK1}%PJ$KX87KHYn);zXn<byUCtO_5Fxo`U5ZjoO6>
Y57shr3LnF&~?bCD=-8DY>&IrkW_-Op;yEqw7)iJGm;`ejnw<A${LkbK-;?CCe$hx<+O_3;72dvUPE!VT(MC&uDnX8xd1NB8CvMrk`~>66l#HVYtXpOwLdZ`
u=Ax?$?nNn*BmeVo-yrx1Ak$X*7d(uo~u4G=s(oCyLay!J%Qz|YzCgF{!ILYYdjxCOmEV$ah$!@VrHt~W4?20#9I3ICR;^0u{p_Hs->(0N40bFH*Z=sWRipn
o#0G~=7NrMZqh6EF`GddMX6n`%%#7Mj|;c|kaEPc_imR%Ot0rUd=ID37%|$fy0(KbE+&U;RO2IU{{O3oa2Su4O%W?@fxqc!5qnqm(BY1{2T+D8_6r}jVo=@a
0J*^cCsqi217S!SU*lI+T>lvouw0lg2+i;mzgp5eiU<S|Zee$duymW&#ep(_dMm5he6Ai2uALi*34YrPUX4)4*cu^@9eV?IdVS0AEPZ_+ZWV3CHnQAM6*&}o
W{<n!&nmNM=n*I&OERK^&vK!Z4#3{}f0qr_xDEaV!PMy|%v1(q26Ym+ip;xYlQQLh-J=66JQ<4C-f>$lOJPUy(!L?zWT<C^^G@~Oj|<p}5vSJ3%&!|x{p;S@
Y{@YZ=RYW)Me(j@m;Fyknfshz3lkN_c3Xpi>zp@XDFEnJ{;+p-y2t>p0eR28(+%{1-OCd*(;zo8TuX+}A|~#S;c=`CStQf@2DI(f)Yrl@-(ff!Z4ddSAa0WP
sCSEpS(1LR-_C{5x=b>?&Z>1-pb~`7Fr#s?Pl9R2EGQ<Ha-LmYyjx=BdJ+9;6cvgJl%EH=gwlmLiFCadq$wMBt*{Q?GWOE}=jdLKXX7sO(JTOk>G(lTU|RsI
v->BI-BjmD#C6)k8nsj3vS(v~0A~F(H(1TvN~J5=cUa2N<f&2j!{0W(<;C!gRL0wKA2X;(`6$F?<`Y&-knk2WFL^;=C4!_VGi*o%Wz?U_$iYt%*qpOHN5mSM
@gr5YJ;@^@0woUv6p=7Nl;|2nd<Lq#&&Mx~!k%qwc}5Bo1}7)9nWLz{V<rxdZAPJJNcOub7eqQfw%o$o<0^u=gCI;7Y8?0jUT52%4X03Tnsd6thJQ=oCKM(p
b@`0LgaU5>DpF?O)#qQV@!;$PbyRWBKQK{z8gWkx=T-@kN?uZ$lN4!_4(c2Yn6kdzeU=KK^SfwlqzZ9&`hWPYm*2|OuJxHHiz+*4nVB^I38%lJ1DAxaxjpZ|
2<_9e?o+|e$sE5SjrHJ={E}YTj(LRHlMKLpp@;fV2t%EyL)%e}Mt7#AQMgM8x*?`{S?EP8qs;Ba7}DmgBvpFYEj<BVUE2L0Hjh}?x)^g!V^HkFow6}F)M4}u
kU%<=UOQa{2{RyO>NvyMOd)x|2GoH#^5VA^jb)+~XU{R2U{%BP5PyVeH;2IGZiQRe7$qW~7EIk)<iFXX$1|1Ma{Z8MX-0A0(ww>LMFnw<T;zI_DOTY}M6#2#
B36=qr2a<EhDnwRvBYr?iJOl!9d5Zdag25tNFpI0fvpWxH?j!R=g^&Kf5p9tU$jw>DZZxgj`Oow`#clMUzvYitx*Ts)-7k+jtiF$B)xu1hIM<f6sWK8K6jbZ
`4u$5>$ZtC4<^virM5&X%nV^{;o|THPLR9~Q++)~iY5^%<J6*VkHVupEfu2`bvCPJIZ7rUo}nPOocT=;s?4H%`=M=hoM@QcrFMh^KS1MCIEr-Q-<hFOaz?Fx
RDws=%z1{ozvXva5tt^vADq4Hq)OlRL=`ERapxNk%14TBgXaECO{vg&>0U?Y-4G-|0na!kfjqJ9@)669>B`I5lgW+20DQAoYai<Cw#xC1tgeKiz{Es4yYui|
J0eZqPZJ*mO2q?`d@Xr7WBKky+$nkG?Z7l{`OFeq9<w7zZmnK|^WfR*6PwqhL{);FvZtIA2|B>|+%I<y{pUw#o{$3dr0GD2yYCQj1I!TrLiI5ucmUt^Hy&in
EaM@)fiN5xPsFxp;B+1ir8#{8u2<T`&lbFo_lV6(YGU|UZd(!;^LnO_NGb^(NuCOp8R_V>_>nHBeLK!^H83fTLUj$oj{bb3v@_DyVK+s^IM5)Mn~A&|xg6j6
0lYN-Rt4d|Cr$*->O54D7hZJatgh2+2U7l)WX&&uxs-0Te1O*sFBo{j@v2Z7l^n8v)(SfKTO_SR+4QIf5EQ|1s=6q3f7q3G^a|C>J{FSnCTq1rJgL5t_IKR9
yw$jf&$WZJQmyC%IAyOWO?UrqAR%}lXhELv8(=*hNT)y<1ggA`%gW)0TTg!3Vy(0(dSV9S>U5)vlJ60Gj30&83ujZJM_im6JgtZ&*fcAqTEm4WCfx9fvtECn
X7ptMvlXX?r^byMla_ir<urGV;1YXlMU^Y*rK-Qnn1)L>EYpZ@tBE*YSupW!Y+BRATyv{9u`U!?iNyCg3%9~0LP14LW_5DNT7UUJ@?;Idq3nwhS`zWrESJ9}
52v*8i+kf5w8~pKy1yG)ksBr_Zo)C-o)MR);i)c!_iSW{vnGkEEym<tYIF>0V>T@Rc-+A7@buevqU4uaPT{W?MbRJj<<u+#LA2TK<Mqk4J%hUEvcuJZ*-a$W
Mx=k`p?T|?U;NCG%K{Gn+qxJ&kZ+RSE|t6)3a?dTauu>SCa|OpHp$(69wVGBp~mkYueeVx`b&i}4wjdNUM&BQnpL8PrPYPI8?0EsZRNd<4n(H5DueOgrML_)
r4isg*ag@6>l=nOgUQEp{9lxu6f|I=dd?e!(DQ}BAGc-5jVf;chg}iC6;|AR0;tP02gUwDP%p!X#einfYq_v-s8S_$8chq8-Fpvk6uFxnSkY8(NcipI>B>eu
XNvO)xEEnx9d)U`_U?>e<R+(dH@icJ!1Cs*Ci>=}8TVq5THiv`p&gMi!SsVTV`&{u=0noe^T+9lJE_#o+u}oLp<328m}PTp<Zldru%wv!z3T%G_Y4+~uh<NC
m=gxgz;*e21Dl2t-RcUwg<v`WHb?dS%LdRbI^yA))^MWV%iwNUlDokvEMr+Wh?X-D?+`%+2Wc+VMjAeBz#C!GlZRAivuR)xcm6afhlMSpHApY=8L}EnekH<`
^^tXR1r49H+9_mSA?U#~Fw3v39AyEwD|X4w2OW^F`5z!L?<kTR{HNi8barlwjw1cEC&W8L$T-ngB4=q_SwM@8yZ}FnLx$o%^ZZ+M`{g{>KaJ&(4xj3}ivCai
dioZ}*{68R`&=2gCEITA#0VNgBH&O<*jsR##}_Rgwv1X~igdO%#GBR6@;J+GGZT-g(roy$*uXAu3-f^o4<oClRb9j}O_Y$jc9b|icV?jMfd`pNqu%zU!DQkO
Aj<ZrQ4BXvm6|@iMDALdx-|}tnlaf8%7hR-#%)v^St-NhK#fgK^Fkf<XE>MKq-hk=$xgS7Ks0!y&rf<(7ElLF=kp7So${IK@u5%$4LtMr5Ru=xj`IdJ{-~?B
IKCdvK|L~-CZ1EV!DliS#0|*H;WaatjtY5nHXkzpa5)BPXnflZFntS$h0sN-oQ^%ABKv-h^fCs7?DTg6*yB@RnLR0G>tJ)8MI)<kCJ(tmu3I-4p&^lprdS?7
T#>6gAA=t;-%!s=u^hEdEtHk43Zk&H6*S>(CU1%tC=mrC>66d;cLe6cMAo`SFL{AbVQYxx?OJV=Z@Ru&B`A8N;#jq8jXH{dd1(JO&~G|ou;@deTa@GC{Q=GH
+<ZVn+DekvmaD>&kDJTv>*>@D`%h|G16P7eW^IMG>5HQ6mB8nef)>&hG5#_%OO#&ak^5>(B_R736_PknYa*<8nVI82!Lg;66&?6{r|EmcQ{X}_#JO{2Z!^At
0(`NQy;;uC7xK)~kQ0Qf8Vd*a3VZWD&~Q@i5?DT**<|l!M@j!JAy>aH_YB-~Hut!vYG-8ctc?vG;mO57>HX1QN#p48eKbP<(c|vU43K@D=;{0av|H9pQv4C9
@nKzEYo7+B<J1oubL9yzBgxEOA2UO*jNj0|<H+8BY*nkf4}uI=Te;ZB)c56+UarjoL@KsC0AUdkWX4k8yr>_K=YV}qvL>dzNa%&Mf+{~6B$1wM1?c$qrnW@A
fZ()a@2k5#txOywraIreXgm7xtu|&Ie}Lj#liUsyAc4W^Imq2t8qSL1RR_OzHJa<?dC&JmE*BOi5a!ZXD}Ee$o)k0cVs)|!+f~l`pPd8{OD&#tei+Slbv`c*
gE23bCj+iNrm)a%HTLXy-#3X$YTGpA!fgcid@NOJ8hOyu5DlouRjcv_%PkdPZ>4rv*T4HPd4+upZiJgkQ4r?Qp%R2@#`3@bgo5W+>Dt=pd22wD0$(Fq$x5L-
T_>IJl<IS#`0V1KAmAq94jzPE{Qwtb+brjdE6z=c+aRI)b_)m9&9`;|;>Rn8gF59)e^YZKqRy}@+{{utB3)(VJ3%1mBDu`xpaUKm!X!V9F#MSj_|E&A{@Kf!
n1Nno6*3Hw<kcJl>~Jj)BcM>c!_MB0oVm*ffQ^4-Lt1nuptrb%)C9aaxA~_sZY>V<0DMrS#3Wb40=|SFeBRNK9#J4?skfN$A1limM3LKOE+hs6l9|}$wYhII
8H=Z#p*QNc;rgwcN;5yuE6zi^Xd}|WGARz(Bo*7t{~5<x_J#HmEpH%qOee6d`v-i;k=zb6&%kp$&<I%>F+w3P<dj_e<40_@3=B(aL(V;%OY$O(0}Pc<8(#V$
16+`lf}#X3AkqO=fgzyZQedq^4gy#Y#uI~D4*)>&dy6YJ<<a%@Qin*CjZc?5HcnA{EL#V?ApGfeyZ-4i1aq~>Js?OsAhA4eHKZ_OgD2T#zM!;L-iQ>8*-!H7
C(CxCIn7p`!c}Jg8i@v;FDXJg#YT)b@+%}Ag^I<#Fs<P?F}EPzMZ5;;8>%SKRr=TFaDaVai*Y}R^7J7p<5B>-W!xd=SgSFJ)+l0q#ZnT(_DlZxuu8+;zQcs#
X+E!`4p<zQU?l@K=%w{%1NgK^`u?kQfuqut7T~-~@KK*>x{%sNFGO0Njx#8Vuq=!KIns_%Jb#F%&Fc_k9bJ_EEvl&8QNyhDt|2{5Fk1F)tXm2wvAymqXnjkG
7i{-yKpB%JZcST|FFNxAe!xvZuv?LnWM2^=hDjMl)YM#+(#`a0*4zj-bP7=?dH!>3#bTehd&l+x1U$cIzROM9tJ^CIUPXTqoBI^-$LZ`Q(XALS1=y2{<@mTF
^P!@^A0b=a+Y7j7Yp}Py3Edjd!i7TX_Wxh0NnHvH!>=48QAjO&5>R_ePgBVup(*jv{)b&0j|Twd>RYjhdblDxal}Ec?NrARrlU=bye{n!mO|%|4gkjcDQWZ=
F5to&7-=z0D13OJncadZuBsM7TmmRYI-AK*x>*e*TX>aR$Q(^wEADvRMzkWpWsd7=EA4Rx{l7JyZR(QMb<x&#*)R^@&sX<ypkkgK)S{Gl1vw4RoWQ>!Z$QEv
gkkQ_xp&Ixkrx`|WC!2oVEq=9D|f?C@IPUZ5X^^qHu)Rtq|8lUIFBNK3Th=b>tWNUo3|Su^Cu)<Bjk6Ut~2Al;CdCcP9%ignrusOatZeETzscz;?1^Adnazx
pVeaNV60`kqP{!~M{&!uBoAZ`IEaKVgsG0JXMXG|w#VwbRRAdV2p*@881u$UJ|E1F#k$LVD__D9xw3BX%eMmqU4%FzgF};k{3G0NV0ce5FqGUWA`Hr=ClOYs
{N9%_TDmOc{$yX|`Al%<HRvJDG-%YfP+q<pEYfjbd)q@xWJE9ye=Ys?cSfOpj(s(oOr|99FbShFb?p?PgTh(KXBk`-Hk;>TXZ8FMUueL5Tg{4=%!BIY32>oO
7*Vie0DFn!Qk9z6!ZJym6SggO-W+`>MGtJTh&G7Rk&P4HHaNpe;;jmWg}55do%9PzyZDGXHKEF7gh2~yA5M4|9Po=Yxr&%R&V-<gmTzi3wd)^g^e*2Ot|w}Q
2CV9NH>*K4`fmpw2#Nnp?{v{P9NAXIg)6|2fVD4@t`nO^OOX?5Oxbp=UAeR7OwAbj$8T@b&oB}vY2|dqct{U7q%wy_P_Zv1bo(p9?84$`8gF=Ul){<U!f>?g
S+5wyuea>Okc!Hdi~zHk`hm|=qS8cgvW<{$Ni5S=Nfw(?;sB3gy-G`)DW6_UG@pd`k~`f@Ye?Tayy!B?ocd+H%h7SPz(HSvF+N4+vBOHk99HyKwQMu3b<GX=
>C8+K&gN1+Vl`%d?N|?YIkqE4?!{Hbqo*YkH}$L-AGAu0<h%l_*-WexuR=R&ab+wCd6lM=g{hzwoy;Po0)NQ1bP1(Lm`YjAX#riaTP|9*i;h7{w(yMdOgMQ*
T|+Gi>Z-$#D&|1Ba)Kmso2VvA&?)O@{;zXW5EA?FFm7O|3mJmqTM*@L^#hR_fsa(-q3`1`<=`1qq4CUa5c{Rj5s{-FY+mFi4K)CXJI&7I9@#v#2aBvXMcyox
Mf9)@#tGbs98Oa$->^9`{kC1aC@^<9jL-uU5Suiw5U$GtG0w(T`ES*ZVa2;47k3Y<vZqZMD&KeYbgUAYtcfm8DlYl|H@5(k2#7SOKsje-t;w*i*ZlI_A*tWA
O>L}|0xE#A{~rwY2gdEq6*`KsC?>N03s+@$+!~dfbOZ~N?1fg`W<SCDfG2@8;2+SJ=wzbHc0a5bU!^Hl-ohtfNI>O7IHm(rn>z<k$x9<yv`mI3$Ti_{s8aH#
;2wqn(}RV?TV_^SaG0g9>)Lay>r};rfCk$!n;7@=&_A6fBA&TXD=GxqL^@ZCaj7-QjYb&IUzgf5NDojCsc@s^LfTm9tV4|FlA_+NG`-Kkrrfw37tQVl4FGtd
ox}3hgJ_$WKf<LV_6m8X0cv`SIgc?!{Zp%O@H6Gi;nALqDq)wX@z<#Hg`#xq2n3=86qV`_fql+!W5d2Z;l4>l=LgF?^7~?0WOetVNsYX5nko0RCc}pv9s{$P
SC4xgcFke#yaQX8fkTbm&f%NlJJ5<PKniv$<9sB5(1sZZh|vtJMg!=eN??ttT1fdHnJc0^AS_*5$r>%B3-Hu&KBxvOJ2ijh7XwWh4>pRT<dxyBYYB3u0!yL{
NNS%}GH`RSilv^|&1=7xd3$PHsuSSfnyPBg<O@wk%}%&#ax^<0QHh`|eKPJ03WH#ru-JK&uP{AC<e-(O7!X>X(mM0+UGj{+CD1$E^VoWg9K@v^&v)!cUxp%x
Oc5VF(XjNDwpH4{Ycj?$iY4jUb?~Mib9L8etSV~mw$Ohe5Bp&Q#uD!L2~`Gv7^Cnt<VNm0E`j>%ira-i1Z}Q5tM$>Rtrr!OIzVUmNMLVV!=B}FCPgvqu3bo*
eFAr{Atc13y*@gf%&FPNW%m0yf-L;OIir32`W&Jge6i>FDsW|5CZtgg70xf#BZ%>2R#zFYfCx*DkFI;Qh&c@RtDx^S(xQClx_p_-8gXl4n*rrE#2Cuh9Vj1o
_m*27ksTQLE;?Jjp%ezQ146JK+DB1oh^v>3&iw*K8J>A)T8lAnq1S6>c9<=Xg9XY^&*mMG1R;Yt#yr+{qA*2f{4A23Uh)}9+;#k&@qmo|jdd(yMTx9lB1s3}
{>SRL5{S3NlPOz)Jfx%L4BZC;pfMIHhx2o>VCp^BwC0>}bs3O>6E2S9eB+{L#iM``oGvP7KZjCrXHr4|Z=F|(1bV#lqAXeOj=K6hPQb97EILNV(@84#!$>%a
xG`*0tRTJYMwj~%Y)MJI8$^yiCB8W%+KtjqPw2@-t$^^-R=5|<P43T0`=+FfA135^08c!-)3`)dC&%sdK2hk!(?yBZCfWoHyI>0GsT`E?<qx$x{X;<k6b>}E
*aa%K))Ef;L{KZ4$NO*^F<-hA)B~S+b?;5U{_ioo(xXpC6a(~y?cDXmV2?$`3T{O32)JZo=2#$AnYE5N<@PU*D-&93&ZD1M%d@XYH&V_t_HKNTwg=H5R$B4Y
z~Yf&Ss>uG<I=B2LPMb@QVU0Mn1uF=T|!>lzc0GE&q-wbiv#!}D$fO2I}$0ku30nM4ajAZVOstJN&o0po2j^EAvC&f-ZPgGeKeu%dMN7XrM1e_yo`hCf;wh*
cU|X%niFZhfYm9x{ZAd+*oS%4aGfM#qF>A<lZ$0Ym<`^kmDJS_#V2Z_T#KK{ZF#CW1?MmYvJ~hsQ3LgQsx=F&#<li5*oRn6-l~($wy#6+Cs+FVAP7>HGQTmv
SQ?~Kx|b8^raP`0_Qp&SBlz}LHyH6SYwl}#QlHOl)O))US5UD9lGzy>sg2N(Z9Qr4|9wIg1+Iy)$Wb={Hfp4+<b;Sl3gghB1d+BKY52Uwd<&DoX3a_k&ZAj0
c4Y(F%t&@$M6r_f8eQL8B3m*{EYLIN5JsMlA<Q^}$tQn6%u2%l%?W!rCn3^ca!!M%!A_g+D>U+o4qr|mVSMDL7O3WnvE1@IQ%O#s^{3SnV_|n7Wa!mdW(W7|
3hXxxBNmIzSpR%norokt|4@?m)d7s5D6PmpFEh(1UBby%8%LC4U$9E!f4Y1b$hk~=Jf5J`Q(wWiu=IOdqkVOR8?{W5c2OgV58K_*a&N{koyg`|cqG0Yjp(M#
r%Mr3&F1hbVe{AfO0KDn(Vw%L;~g{xkX_!;sX&cJ*cy`{gtptW6~T~cd4j-p-htNjYRKJ%25mEhomHwE%09|{!wE$L@hPD_c2$7PoOMO7sq1&%9Yc!)*}2EJ
zx03lYVQm>7D8Y-Tah(uDLZRuK&TDu^y6Q^11;xiKJ52&xg}4QtF$D1+ysz|1F5UJFFwzwPyRixyykz<TKt!9KIAWKECABAF16T0z{l1RfOw#1h*>^aU-(Z8
%l~xPoTMEI2=;C7o+fN={D@ATV$J21X~5KCIgWyAEmB&1Nv%#;SXDS0erH1^w4>P@LwzU_<C%%kPMo1*eBT{$S1$u%C-|eWMXOOyb6WQrL%=YESG^apbEgno
%Taxx4Td=eLDmZ%t=MrDzZ?XgJh>wcF_5}#q9R)yU}38u)<R1@+R!S^^4_W1=xMO3e}Y9{e(#eV>7Gg{7zh9NS4D`m?9`lQ=kUmUaX{FOEB#fZGN)|92uK5B
l+FTgLnPXL1WI+ee{fXCw=p#QP|`t?Mc~BOP7!eZsy#_3L@BDxKt;42hqH;{we{@I%3yM;7F3Uk3s;@yulb}vJ-)2{ADR)tTq^d9ST~I)`k8K;m;<8~D>T<a
b4E-sZS@^!Za<@=cY@SpI9a0aSy#9Z)sLPyQyWTM5I_)<M|Tf>_NI-2f|z3C&R+fG)a-Ky{-AuBF2nPh%~uiqS>K4Z5mpZJz>vW0i8~qBRsE&mO&UJ&R<BA8
OZn0+At^*gq5Sbx#a8Ra305a=PLvYU-7^&GR};zELJc3>W8!=_Kg~jsisp~TCGbNzt>R?r(s=|G<57#k0Z>qfOc|w4pNQ#<$FN%z(iKBgP2-It{fZ!|7Z(c+
I&7qVP^i{X0Hjur@Y;%r*wEV`8QxH+2{RIS!%lM=-4`Oexd$0qdVw);;>lGx!I{t7F(|sFrFisU4(->Is*spAs|E}}s8rOpke53EDis?I0DNb#@G|5n>5f9M
Q7U&+T8G8>L-;YYM}7MEns>4eX(k{`2aT8H5qNT$c;}^DN-*X^PTeMpdIjjsi&idykh$OlSiF3FA686}Rpi@@gY;^<gf~oQ9XwCpfkB!zy4?tR{%z7HNF2`+
*!f|eNj~11Xlj6>sN(9gPL}~K!@qN#UmDG5X2ee-`VjEcc8h8$^t-G!AE89j=1s@IV!V1UT^-Lt?y8G@a4#{03y8B2pLYVfq~<S^K6Ueesd!8sqa~{-T6@AM
ycwX$ohZkz8`xEhOWp)$lZT|}vDVj4$`k85$cbh4{`WpPz}m1WrGr?{O%<13@{%2sEvTBMuO6(|w(-2==JRC;NL!uM>N)aqW{Rcl(HzzLB@6Wa*&M3-hAT>?
Qf!r5BQ~Y+c9_Wx>f@dyLcLD-Fv~}H?}is+?K4c=FWGwCdT>|59~Y01hX3aTT74WJBYU}Xe2b6G0gOR_X=&Mu>Fe-Hk0^elkD9lWs9gT~sQ!8eQ%z7WWrI#B
<v+YV`mwVrB2#PJX&RRXINg>X$47!Nl^luv1uwnUcB2*~gQ8c_StGk5YwT}eL|w&lk?OM$yenP8A5hvN%M#kI;m=C_jF&Bpi8IofPN5mQu6%7)(s!nC#YTtn
-7RkCDuuix#N*xtsr3Dlv`SB)SVH@q4EM6=oFQn$*9)*35ayUf0L&rwgdH!1F+WkW^i&ha8d!rg!P#oihJK*BQVq*x;T(eUO^!6EY1(e$IApeyE+fxYfGIok
xG#%OO%5oG_QG|+&|>xaXyYRTZPT08!SkgwxKLqUU=2@BNK-RrK*=US?RG8oy;1|lf`go76UVK~rX&MqFHWw;z(ek}YSlqV8F+6)nh%lpX%3c<;2=7-YvP7D
C1Zc-<YrBur9fisuoP78n=+^2GFv+Al;qy#%efcF?+YjN7($XJwUwm1=H|UWg;TmwMud}yUMc7z>Hyh7#=+Yf3b|gZAsG4?vfhG(Y$B|u7huGXHtzo*H{)fE
-5aZ{$Ck+x8zW6ekjBpaa2<E=%$G&m5{<RxK016aKOt`D?##K;G8FWb77ySMDvM=*@Ki5;6GIY^fUJ`p0Y&~fWqn+oWaTOib@h3}umd7+vcUN0i-9=B=;zS9
f(@wAV1zvQcgtWFd$+aLvhBax0im8=EoEp<@9YAPH?%qvX03hSWF|;7urTNK{Xm@r)c5e(Xo}^DB0tHm%8Ywg_O{o60cUYYI8-nu+6hcc9N!|A=};QFo1|$?
RREg`52OmFD!hF2)l%6+?<9qvcl~8O5=%v~g05H{cM;w|-ItMNd`OG$+DE!`r&NH+S%ob5e=ct3?NB4SOn&7)Zt%VI<6tJbiucz8f{@b709UY2tBxnKtpp+6
F*m=*@kOvJX~;-m$+*HVTXG=SaNgrypTb>xY_ZGn>hVk6*i=4u&1flfI786^Y3Xopt*!2aSshRL(GA9Dl1cx1iJ-I9NF&m}Dgwa~#lgW5?|D-F<{u|dT&iGe
tSj)-uR13~L_#jxRTY#;t9I%mY0XM(^#+afTAzTMeSRigg0(gdj8SG*mg<bnooi-UX*tlc3L4SbJKJZEQj=~oIzg>ot0pvRm(Yl01-srsX3Ch--e3hl&XyK^
(<bbU{1=EQYpYVYN8N?l!$l`o{%kZONNe&LAyg{tBv>m$at|*ho6D^Cp++N|)8UX7p!)shjwb^RJ@5OEi3hO6{KV6?DfL?@u&H9JVW#0&1Dq+llVCqz7Em2|
XC9PZ55dAa8gY369@n@_L|sf%Tp+LFYnESTBEt@??+!7taQmJ$$5g2`^WE8k<XOaIqte^77W}v+#rlxKX=Z^g4VW|9cqRP-T(fi6!31kdR)!Cy$Q1KpNCrSX
JlcYhDlTukge%EeXIcsR_?Tm<jqR`s4Fi4rUiYRfpQYCCkQ)wnDfccCl7YH#NhJj4m1pbuFzEciZ^!CjF)!D|Fd$={r**;C6H-uSHXmJ8D?wrgUx>zNu7u2R
PxMJ~!FzE@E?vkZ$t4$|CywAPGky>a?#pk}oQpP+ZhXT~;bb~AYt~Z<*I1Ahbuar#Xi|aWQs8%RU|tHGarO8H&s%0a?m0CD5TOaVh-gou^Ga<l<QR9L@%8kG
Ignl(Zu9eDzz0S9<xow@*x$)vfbW8cyz;eR;yQ<e<wQoFS0DF`g5?$Rq*zV$j@3aiU~!Rrzl13e=9I`)fLaChs`)dlJ@r2^|N0V%_xcLPu*LNDSYK*Ylx+Bn
fzAYz#XEK<!A~>V-VF^<ZqUG;_{;e1>xo(Yucki|@Ae$sC77jNMpp;Yz>GU;Y+Ie?=v>9I&!OE+Bp^yHB|wr^8*g^S9WnL*Tia{AvP&@Htvsh*DBek#a!kWc
e?kj6X12DIR~1`?kQ-_B($k$C$j%%Y8W-qI`8Q5<PB4x|lMAoA5PwKpD7s2)%!)$b#mEv<7KHox+cnFXB14F=P4o!k?TmzCd%Yq$TOT3@oQ?N&)kI(KGUYHE
9Epa%j(ISbt*bpsNnpEGpfatzBnS;tt_s$5yLOoT4Sfke&d9;oJ-Iwn%ARxR4<W^5)>YQBw4m~KjZ0+f$v6(Gz`7rAM0eU&3Fj52)~=asR%4><NVCAnL!<0<
X(Bd`RbN=6HYG~9@G4iBEkRMC4aZck@1HJNfZ{YgHVa3yw6XYusS&$|oX*YvMA@<;O37*qh409=ZSL@_CA&5-rrAuolQLaBO8`qh&2Q54YY3~$<|k34A-Z42
RSM(*pTxJK=0N{-Jz;ZtnYF|9AE^AIm4-Hj?~8btIFt14vtl8LdbSH%GNxY{$%_luPfgh*g$m*E`?4Ik=2~JK8tys&FnGV*%#2Hx^^^&0gPkNyvvVr8h9YE!
Cts`#D{mk?$=;vx!8dy>V$Ch{k7pMdd&#ZaKbux{E6=1q1Hj<j(Fph&a;~4+9AnrFI2!nA$j0H`gK(92k7K_9B!O)9$m41Fp%(jgagyh{0;HSaX(ML>EpGr0
R|acQ@XlVK$VOu4<!qg+<MZ`_5VE;Z#lO4~mvI@6nM4C-<0}J%Zq{@(qi|Sb0U9mMx~cU?9XiwvvRy(@z(jszN)z5=PW`<ghB;Uxq|=BP_IQeL%01ofH$caR
47n>=tI+8~V_v_}Q#b}mj9tomTRh4#=Mw)oXQ)Fs)<!W`45s?ZjIxQ6Rp8#BH+JC?x*P6XN<=Myg8B6BSF|rw`6fjtXelNqMd-UK>kEXH&^GqSf%p{QS64>j
sYLa~0~Rw~Pqq1WM0}_4X~$}UvMa$`nzQrc$8!MbC-GU%12wj;QHevW*s+%$Kx4_4C-&LwQR-t(hxgM6PlZJqNa{^yd-aDCTiD}Isp!m=phpGpo0<G*){WeC
y>6$N<=_0nkQsss<uTh838B?kSqgSsoYO1ybfafRVAxigcjxv3qfGQ|?91s}*1j=5WI&+I9qa>4Oh(lrK7C8<3jxkNN|U<_$Rf|S*mI~w6YGmto&ZeBgir-_
H~t%RJfzJ)mP@hc*1ccVX%Fv39n{-F+MGE9E70Ndwj}r+0-5iNEd_Pa0Xu9dNNNNUOpYAai~4!@B}w)f&IPf-xK}E+{e9oGhn+iwk)VRGTVP;j_FMv%a|B@c
+!H(@D|S4tEjx&?)MCN)6!zaT0&ur8l53gX9GYUA1}Fv^FLsW?V(YdOM2UYD5*9&Pt9F=h5p?sZqxZ>bwwKeOBL<^xQ$Cn?_GoP1uS@J;a3n&_*A#pMBW*5S
9%e~*^;j72&WKE{b1VJ%8L$5%rkHQltyJNz_NiS8E=BVKRn}tdPxVh<Z7Ja)5USHrzbTcGvA_U1GVx^}VG!y0;TU1~FAM?bAsp}K4b;_%zbYx*Ye4xQ<%Pr1
@%@|vo2S+fhI||Ix%brI_<*bZW2_~6N<8BH4-L9Qb!!f`wt#LU8MvhT&q2M4ZEN+rdl2SE1+ryyVL)b-jjw3b&KMcMHV>5nG9sq|;^e9!Gd~XkfmgK<VKg34
a}y`NQF=+PM3j&=l#;7a@MvwDjBlzP?NxWVsca$b;|E|jE?so*z+PX!=S#Tuk|k2GD_k#T->86UoyJD%3!46tW}cz)w0?*dhzi9sb|`hu1M-+dv?IbQeM<3y
?#7BBoH??g<I;U43H&a7gk1tVWZwWYII-zC8l>3d&UHV{p~pEa;rT2nsVJXbVk@L$B8RmD?D1K7GBXGYix^o>Eep|F;Sp&aB^rE*Ax9LZP3e%$x(=&V9p<Df
PnfawGqlFds%kH6zt5?oI6_cS*hJw01xQBu6C22t8l{6<f(lH>U=}I^!h``F1?EtSmA3Hu-HC=hLn<AQu+F5eyYIiQOeqeSc91zLIOn6%E^wI<**0NOO`=Ib
Z%$X)ysEj-;Fey}db@)a?89z5e)u7)FCI^32%jiEiAG?plMAf8cXOcJniTB>y2+36^zPt%A!rXY8(yfJ4&SuW0-Nt!OLM%<Z#XVO*uo3UH%rcyN2SQiKg61e
#peflqu&w{lGLY>WIp=NO5rdg;PI^Y>eJ!)eo2z%q{MX~6L0DAdug4n=}kQ=^m#=qb4yO}{j1yKCJ=;(Q5^nllz^4ypYN3*T`iiH+8hdTT}<g_B2Ck$QRvYe
I5rPpN5Q$RUsML_Rm1Q(gKDuZBAXz>_#)E}$pc~#1v4*@!AN~aABKfpW=YrRi!VdRIX4Pbm0wQC@W*=M@B+zUEfrp^o$%~N<2V#<M2^KErB#)9)xK$e=x(Z-
L9THswPnPZz%yXsEXoxg7YN?Ix5mkeUe|#n9%GFE-m19S4+x{ffOR&j-wm{>oPWL5Z0uRVy|1p!ChJjvQRJ6UBUmLulF|(#hW-8-h}$vRwV6R36zkME+BX><
_>8PP@_L<dALHNp<Ft0H#Lth-=1lqiBmjIlEs|34peGU@Q_A%O<zSMnDhR{<Hd!^o9~GrofvGMyhGy~hj8m+Fupm`%wD#pEN=qDe&s4*pY9e9;F2%E&PT(hU
ZW2*38+enu6qZw>-f%Z9k|4}p15rxRsfZ*Y(PYIC3>sQ}V7ha^TzfvfR!`P0ZNl^+{J6w<W6_vHCKl{TY8zl_Fp(0dE?>5c_M!m0&I`?)=mA?;aA^$hY=gL$
qdhbphhpwrX!TT=`a?J?vdZG|Z?GtMu9lSJP<T@!^Byz+cIHaFpFV3!Q2ReiyA6euzu0RftLV-GfBJh}GQjWCU%}c-`Kx7lkUE(BR3f{quS`!a{Roj<i7}j^
v_CI9<}qL|(PtCuQ|!ymEv+xjyNZ5I_$odVa5Q9mw@`;85tx6Q?_1<{Lr~3ZM5mZtTnV5$#<jW|bqVUXT@qajtb(TQ844Nq<BqjXipDkK;3Vc}lG!tlmOkT6
hXuA}snJa^HvUfJ>&s%+Nm-|DN1SlFX|ND{&0cCI%D|G})jon(p@#;ns|8GIjF<~Uxt=ocQcWT{Aa@{yI7LSv9dA%#vomgO=>py1P&BGy&ZoxCe)Dmqlo|zc
t2(7`IFVYr<WdH1o=ptQBMkvyYt!D*TR@H4>-X>Qhctq|TsmP5wnX+e*H0xStxYQ91QGyvfn_o%-;N);|KtKe!CwC;sTCdcRY~rL$fF~ZEX+OEh4V**jB}D5
+w)``wVafu3N*?i?B@3XqMu#_>(%cLM;g=LGikR_l7v7<ZNGvGGiGL8ixzp&W6g1EA`Vge4*}x7LDo%m1HrcFH${LepFrR4e|&%}PcGm$Td6!b#8$a~bxAA8
d*|dBIwx;?`*)bmrVV|+yS}vD6l$BCJ`iuS<6~BO-947vW&T2CvopMJJ;)BzQIzlbS2D-3w?5vVLDqFnLjSUV*DDh4IQZHjN;|&>)j8S+GZjg2rb0i<PZYvn
0=T~T^kXHrpm4vc+Ad+vM^;9jJ$^grd?V;&Rp!=*#Pb7UT4$_s*Cav%=&#ObD{CQ;cN+af2PCYpwqRMIjE;tnk0CjX5UaSc3prW5rXbM<4#q!K)ly%Vp&HbT
%HBQpdq@hb%QRT>yMZn5dyd$uK#Qm`)C)XyAGZjYg>~W2wIF>$eC&=+NF3UEAT%}3K9h9fik*z}%r%v^kh0-F`FI8%K<1bh#Gc2C11-X0u0Af#B9}|B_;zeD
%+Xa*jbJ}OK)q#4_*lkd<cYM$5YYvki*Jlt<)FEF!5zWTh%u%<;`>}aQ(@OyUam1`7|5HbDZ*Sv#k{n@G&XYilgyGf!LuqgAqyOTPR015)=t6J<NE)G^}H!3
6QijnPY7=#+Onamf#t}Bek}s*!zZ7UB9mNJt7K3&_2k7$_)TyMv>wWm5k<oRKqp7|2UsO+?J~4XNCOY`Z+nR$E&Dbz@n)S5H+cNUptu~ZLe_duVM#lQkidr9
4$|i{GKQkO|JA_r&d0n|Tm_Anp%F|s2AX86(Lrk?w*HL3Dff=4Gl!EyWj@rz#iaG4+z@5JFR+iCVYQIk>8&LTYv4OgxG0}FcxqC9sDG;%K1oHY4~qq8rvbEs
)*!EtV=*Jk8YKWqYPbMAMSn-$BhC1J>+R7u%Vr3WoQxgg(+lpkD7@OUx$m7)%;(c8vlt)br{Y4+GA+x%eyPX&RCAxXbX8RNuyS2@{Mh-V#tRiqE6rZ39BmfW
e8@wi1~1QjQ#<8mZHbcEYCW=>M7}ZX!L`aHbF!)}!k-gj??}^bQsMxpk8*M1wg%0zd*tcfr<t2o0ecXfzyag+0o4oY4W@j8ML>oNR97FmWE(7H<=gP!{k3Lp
VEs(35$QNiaC-xWi|)WyLvmIkD~$BsXm;9ezvw;oFLp;9evfajZZhHfh<!~NZr1OvND6Zon9_~NgKgEUGs2cV$FFpPoT4E@xht{L)6y?}9udaYG9O_kG@+Fa
;$T{(RRwEPv~x)z*RmSa^3@3v9fizt^!0IG3)f{3pR8v5OUE|AnKZWRJ9kmamQXUT;&_OXZ<0S2MD;f1f+Ev4dv9)wFTQ!v%=cuB@;L`+R@*!4OqkklaR1nj
?oD2qdB;i+^!;}Sr8c}%&C+E+N_z;jz6y=p|E>>6i*t`!8(D*QKmZYfSlksH47YiulhnPI(G}s#`9)YWnVjDfCpTp|HzBY0yG{krygcWZ$T{US!7%zcFeeU<
U1=q=bp$NpkUWXVg!L}%-9qA}_GdL|a_LruSLz@%Z{rQmMCDIUH8`Drv2zPtE80ik)(n5CDR-a>(urzKWB_h{(Sl>ZqtBzv^oIkc{DD27Q&6{u=sW&%M&+gJ
1}Ue1f$F5CN-%^Tq}>gF>Lbxq@1{{&BM27m(xeoddQ75JgG~?aHki>u-S`)SW0DNfRPK{IkXKhHY~8!rSw3amro36rX@3s?l3NawFEQLZNyuOs)bw22Yk1m`
5$NxVuM7<s&CYYuL2yq>VFu}#3T~>ICuk?YvM#yQK`PuvDF<^_&2*H7gP2y+4>#-4!^2v8&lVnm7GZT~qT;DLhZ>pST`6{WDkh3DHDZq`PYS==lh;ygzT(((
O{L8z`;~5OKPSs~iiwrrMGsZ(9qEIVC=YizHbAUZbIHLS<mG?9L9@Rh84f^D;T=)8?}A?8YoT)+yzMCJ?M}=)%wfLQ`=Gybm)L_`V{{E`$$PNhU%A$jG8<gP
DtMXE=DL1K9kDrCx5U{umXtk(L($PiZQr&tmNC}%GWKJeSXADMl@|DfZbANoc}}9j>}kB>B1{$8%D8h;WrT{$xX3l2JteKR&lF^w49vkgg!%B#sxw<0)o729
xbG+YS>1NykP860gjog&+~oO2fy(Gl8-qe0dahZEfnC>NLLplN2#Pkn1=qHI`ah*|aaBLB$B6_JvrAAse)#_a{noL?J?1T;nf+YqA3P9c5XtRyee}&-Y+Gc%
YqzDipzqssM>rG4{CQD{*>JXtUNReIt*fzl<H+83aozME3-is)P>e+_eUCD$2QLWS%Df${n)-)qm06_|9#OI<14YcL=p}wf+!0Y&gRatyT>b2c9e%$pUbhy$
&cUt4VZO~Ak0#Y)){Bd`Gf&mJ61yK&Tdb?#cI9@PU<+Ss0#%9mz-I0d`5Ay>59mc#FWuAd#gO1T7CcqwTOofDal<cSihr;%=&M}f2M1bT`7(hrcJV3?%}s3_
gZOF`jw~Cwf`hybjwrU}+RjVjC}%+WqwkC8eVPAa@%%Y0(DTjY3dO+#b^?*-CrMuL=f>ZvyYvBGH^h-S7hh=}V<jgDcXtB`(FJG1ePuX`sLdJQRcSHgWUbGN
!p%&azcZmSKx~r}D_wl`Z0&&fHs5(I7z;u-nB#+`!%AXo_8<FPm}>Z$=Eb}-i;D4fXN)L+6WuLM-of;I9wyE=n@{fqH=|M+5s|?E>iG%R{{|ZQaJDO#9NkL&
&=UKvUM1FpZNM1(=&P3}*^iX}T`8#Bw@o10^>MkQOTB55PN0ae1maTYIW(f{{WKrc6WfFa@!fjLkBHZX0@vv-O4L9wD?T%Fkp9MTBC&js+{iNIi7qR!Arc3V
Xaa|g$y;E!W_yCo>MYI`sd4w(+od|xMagE^zte^Nn4Rx}fLZtsh)f{Q8#gU4_uku_u9QiIRivT#B@XUMb}ttt5MstDnJLLRxnjk&F$4(bwzBh}{J5b7XW5iY
pY+Sq-xGO3|7S9T-%USpI&RzrD(8@<K-U&GmQw1@XnCP3<R7MN8dlWfkWO~y{Q)^%fpSc#zxH!S&{lE2qxe1jGF`dv>V?iz;bZ{eC}lK_$Mx9J-7FfP-1lUH
^9s{(saH8G2AApyDfSzo(mu&WV>tQo<cNyIt642GlV;%9=m^zuEdE-1O(v1Fv=i1Aw7S}#Uwhug(H&83F{@bM$I-lILBP~}N$|zYNL{iFWybM<xF`ME9hM6I
`vJg;P8OoUF>WI3n(n_|8*Hbx@-D;N{p}Z(AX6Uh`0|FqQle@itB*_$2vBE(6ljH&QQ0Ue^fBsN$j(~tchAgh9+}<)cyfendrIV}sv3-9li*xpKv71II0)cD
9FTT(7JP`*{kW?*04ney0mIcAPE*>!E$WEbi6)6ByS3F>dJ_G!nrVt)?$pm3aiQ%N%(e&|#ATpdHyh-c0zyhSPT?$<U%?1o!zt6JTEk5;jhs3ujiNW{+9rth
tzOPbI*5J?9;A9=NKniULaQ_~7PmdwT{o`g^fVS87t*LKiK;pnkzGpVsaKEpH<>Lo>@His^>^&F%6s_HI|I-xfJsEGu8MMgetm79fVAG@qzH*Q6(D{gmjS3r
>GOoSQTWp65W)t2Iz)w@>7>f*zgm@xe<6^;Yr@(2N)9T}L48*%=v_$-&ZxGu*5M)c7@~6ukCMkui4zX9rbI!u7<5J0h%d|qudf5{!sS{}Jjv;p#TW=A2?s4o
`IvkfFH@p-X0vIPqrkB)(?JBJg3{p*f<qiVT#U)wQ%bDN5C-hqHZSJKh3y_(Q?1Gv0oCceZi0~5B;nv0Zgau>(U{m5pzhSoKf|<+11l~3F{W%=PQ%BaLagp-
m3eT*lvZ4d6kecz8i~j^)sfz;Df)7MU#8kWbJ&bMSF1tyMJ<%e&VZ1++L;FD!%D)DMf!d-MXmesO+QlrH+k}8<WYC1*jx%|Z?PF@zD70ZvGKuVXixBYdXoo=
_q<SpLT^M-e?6x-a`Na)dMGrNuBb&rs8^S0*b}BfOU0$KHXLPWhV~pEWQ=-_S|~m=113&gxK1{!6G9nPi)J+O8V%Ii=h1}3GBq-sY(hCPZQ|%Tf1&*|WmlC$
1eWQX<tMGmdwOpz2X>>@da_245jey&`b=49YO(%&pk8$n%3srnh*;iJd%U>rwo+mC9$l#Ky_1=!#Yq_u5W4sx0})N<`It`f7Mv9vV7pVHen%h=xuZdddX*f<
`ULYF3fhNCHAlJW6#wh>>2_EA^>vl&Udh)K7{}o`X)G(Aq2^*1J17@AM~MwU$8mF_!ENSq+Gr5C_k}L1VOEFvF#I$pDtznM&z!8Vcw)B}TAKw3VHyOw2cc=8
hDcH`VorF+Dm<&b(JP;JW{b+tXx_+Z>?V3GAGW`s9=KZ(eeRn|LnoBzCp67HuSm^TAao|;3VM}*`zxv*SbiwuAU9GZ!rzq*PN3{c(u{%YU*9{fwF4m38T-dn
&klCA8zJ!gh+?0z$$H740D<s;GKcmFE}IcdPqi)$QR9=YBupu~Z4v~Xp-@|-&(eg@Q4Pe3E9Iukw6V)>CD(s?LeU9#LzP}|6T`=9(tB(;5nsSK4Dt5soub^G
mS|E>S!~&P)IHG`*8i4?>3|p_bf?Omi)NC^ni2vpuN`O<Qo%!n$$o6sn7h8VW;ltZB`&F&E{4UhsK07d&9<pfx_fQ^Kj7<zSNUV1ELd#C({s|*u0{;;7D$ml
I*c1s$G6YBt$>gGPFwmy_N6<g$sNhDp-_o_0+HbuuO!H6ykDH7CON_yU@w~!3%)e;ZUSlX0<gPsw-JXf^z?dt<$(l-cj(sBPP_{7wvrb|P1q|C(f9nyghVpn
7%lv&;b0Gm?kNz$92Ag0)<qckiwLC^GXYNtM^LWGU8E}rj+P)9OS{*W0Zi05?;GB67MOthgDcDT9V^R<^=P2JG*4Pm09C;o-o)<r66~Cu@oI2m9g5DU&p;JL
OTs>>W$g~z2O0xGpncn;J~JS?No%W=j(kAllS_{ia_Y!aA{HBw0-Hd?K@_7<b_O8wsDle$ufhA{VTl=17|V+5r`>>%<xl?<ujZKuoJ+bjJP7PSb7oa?0X@)x
zc5YqCE7<+E1`s4!9LS)IT5)vq$a;ex4Y(dy(@0z>XE*UW2n^$ep%dSYPG4zbHR0wCijGc#_u^1lQ5Xt#!(g+M?h{>eg)$=Sz62o?E374pyqLFC84=liPuYa
t}AEvM%T+Im6wH~uZn%T-!5HeJ0vzZ(+<{3<s*69F6V}z_)F|>^m~pIE>*GM^ELQWpi;fFmKVWNQH>n2H|}`wF_HiO8U`zNXGBT>n6B+61O+-D9Ifg*`}wFG
H+N1~GlTIi5Ef*Ix~qJ%QZY4u!3JHng~8s|hkv397DIoK3T>F-)nlqjqWcK+Z)-&xIC^KUf3VkMgG(rjsVZ}=(<*b>&DE7Ivg^vPFC8CT#FLbW7+QEK?svkm
s-EAsC}mw|NjJroWw7_U#etU2fMF7}v1w$%eJvcza}3~O87*wZ_4<vCr|+30LYM4i!Hh4J$hK5=tp5=S>64feQ^yJW&lD%cAT3kry3Gp-q(l484pf*3=PqHL
_JRB?$qOTc{%P_yuh-KT0ZJlcJ-WeH4K3g(cT`0timk{f{9x)tr%scIr0<9UcAb0bcDDy2KMbuuAza~!bC299L%}FaX$~ucKY!%5btxPEvJ{d~5Rg&T4AY;|
TC?8ViXfp%MaH$rY4cbY#H9KuR(1y*N4X|~8&yl)hI&vN(%e7EMrLXDg9tu?z3*REP%=y}_&V9sU7CQ?<w%4zQSr-$_s+)+8?Yuje%4Gn=CRTle}KrbdE2aK
?Oi$mauxBxN&&7jRfTJ<7EfJlM{bwE&OZ)0VD>QM%Lybu8dbI&0$)3iFk$H`wt#a4f)JL7=KRC##EYzjkKzr_)OrRWJ(a3+U<o}>_+FgFHsLj92jT-)+rO}0
q6ea5G4V7}N6Tf4r{&yP>u`s+ipMO2WTb#hew-9z>%|c^L1q=d`&rU|(2b4-TF~y92)-Hq=~Pnqfn5qutn@}u6@c(*qt^5L2h(JUD=kY$fn8HqhVH95=v-DD
IJ1tZlr6Ie;O)9&MU{}dIqKyu4h0ilht#$Xy7UpBGS)mb(>xV?!I-ui@y#4bvCUwH1$k<g@BWR;7m+bL;#oL&SDRRr3DiW8jp!rpjnON3sIRcm5Y)an+1y1^
NLFQgy0Ys8Mr?7*c;^z6{j(ewOmz$yT%n-0*-k!gM0RM+pxNr5nxM#BUXI-u33eF|Zou*6a|f@EGnv3$a(QXQsB*7UR&Npy*Q32?tw;I!dAslP?=QjqnRdV#
Jn3nQN4^OL#Q0q%2Jl&bW@1;#k-<k*16zj{rhO*T0je1|88z&IY}KKf_#Y^+VL_xuc3h)?yC;qEeed&{$1l<!m@P6oUJtRJsGuCp*}WaiK+4(j@0S1v#+mRw
cOI1Ptm}XNpury471!7erY)7J-G<w<j$C==w!aWFfH?x#S48#o_mhuuvn8<m!e~N$U>G(Izc5JpqD2ei1Y2rl1SQcy0rmAxn=+K2iPlMxBDx5vW=#p<3X$Mw
57A={&||}nJjkAV<`^T4U2=3ofw9H{Rp}&~WU8`mvhRP(5F*A)X+QDsDEQ(1^9Hq{pKy&vxjo(~vi&vmisd5thF@DA+>DP!_(aRL2Qy42V6afUZPo>$)E&5t
De$y<dXfV%mFqz-Z5%+-XHKE~(2X;&C6-w$MuxM)*~F!p<k5E#*)vrtFm?smAX{T<P-2t6-ih(}4SNQBsH$Y9zbKhZ>sg&nmhSiBq$vWtUU|jY@(Q`*wXZ&k
Kj0hTWZ9SNd~)uuvDu~a*&JNpw^y2iDh|8Tc23<c5ht06;MWHU<6s<|Ez`N5RCuSLrTz*7oNBDqi{CLmHr#Czv0pLc3o`lhVOx<)z}_x$Fpobmsi<7~108*J
I)?^xTDt_!1Xj;`gxWH7_Vywvta4`iR1il~5I$|eCdQr5OJ+A<fR$01_!e>#$(5H@085S6hj?>!GYvd(P)^P$gC?1{!W}<ALc=oo={B)ukn|U)1YHyJai~h!
%>yLwC&na;YnV~LIG%rR#<9yk<y4O+iKU)|1NuP>U(4c07o4$rOqQu4j~h>0gEMRz33cltK1@y<8YCYo-E;?%bcZtD-}CypjCJIF+`GC&X2_QQ&a>?Ff`|si
8^;-&?-4QlX>Q@$=R=MN&dGV;?^_rKjy}0cC4OF~-59ZRY$sxTl@9YT?Hen=mA#v*FpLDwWo>k4{%bPEC+w;4+n+vi_Oop<K^@WREKNrgk0IA#+4n#SYjA4z
#xCRXVY<GnRx%T=?6}e_%UmjO$tg>ZTKMMA4Z}exN2`%FuuLnJc*v;Y1;iv$He3)!Qfefn0Z%zhidq^e8CTHJ7wujl%VdB<2t`*1<1q0cOaOxaTx5i4TPaAR
NsQo|-2C9bvu3qsk>5t=A-?T7_JI)$caN3oUUwp`nuW$;uAo5RwyUpFb_G-u_*FvciYllliySrOH`lR7FEMZjifa!Z>-T**SO}ZIh1YL!00FN3r__^PTY?(w
E{dRlc$%4zbP*m5HV4QGVvZ74e>YSsBS_0Z-ONCQB6t0YFqWAot-j87-X(=o-jLH5ao6M7@uBuqA^AF`VM+K}klFofYjLrv2RyUPTzae}lc<3{bJ~Ix^{ZX8
!$Q!fa?wwcWS(I&)wFty-D1e!3D4DOHxP6CUw5R<;rRSmc0afX2Q_FHY5orAs75?@f3;|Fo-~olY+jue^`<QL5i81E^<n>*?-r{QB)$F9aKw2Puw;n;70qts
J>o&EBg(N;gRgE@8=B|8U$XGrx8UJo0AjOJwnXg{_HjB&xji?a-ZrU8z`exEjj!5?c=s^op>eIo-y|-9vCTab*Fb9kD-eqKlU_9?00D%J0_e90?hmD>vBYQl
0ssI200dcD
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
