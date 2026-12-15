#!/usr/bin/env python
"""sigbench_20261202: ICE+GL scores for bench candidates (shard p, CPU).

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
SHARD = 'p'
BUDGET_S = float(36000)
THREADS = int(2)
N_ROWS = int(4052)
INSTR = ['timsTOF', 'Orbitrap', 'QTOF', 'IT', 'QQQ', 'other']
WORK = '/kaggle/working'
SUMMARY = dict(shard=SHARD, budget_s=BUDGET_S, threads=THREADS, n_rows=N_ROWS)


def log(*a):
    print(f'[{time.time() - T0:8.1f}s]', *a, flush=True)


def save_summary():
    SUMMARY['seconds'] = round(time.time() - T0, 1)
    json.dump(SUMMARY, open(f'{WORK}/summary.json', 'w'), indent=1, default=str)


ROWS_B85 = '''
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;d|d(&|Lrm05|ZR;VdDx!5xQyyS>`P>qJP2>QN#+_=t1`YHUnX$%{#K0cW4Gm-}9HAp8GzSrkcRm5DCNczA>!lY^s{
qBHASOvFI``Ep6a7N@ke2lmQaw85OK7FfTkPaOiyuy#5nMBfas6{&j52HDTHBD0cxLVziip7jJ?QfAkDKUu-^2yZzwN{}P_CU$WGWD#Au7J-oBi!v+0sF{Zr
^Th~-LLH}xADKYdb(oc;K}qF6h+lW#L0$DI)LG#m7+Jil#HK~PtGw&dPDdp1{q_3}@&clEx=>gP^6B%*+(lyp`ktZ%W^la;ctZxMDQEq6W5NHDlky*v6d~3Y
E4e6fF@8G_SCPM;cK~<Lr=V`Qe<6uwAwRb%`F-O$ct9cb$g`o=^RcK!0kLg14Lz5VsF{mX%HQ#zJl>z}BV+?^yjQ+72whiT0qj)hT>!|n+<?j=-E8q|i}GNU
e{&M)SbqyW?`6Y+!%J6pnV!CXZ%{;_z?)epy@wzxpJuh&miAtG{Eu-mQ(_uWsI0!Au7jU5M;xEc`hX?6lqR<2JQ4+(ZIcV{e;>$3hA8mLAr2gK<xE!!ZCX|@
gUDjl`#hZ^9qz>*d*>HiP#fG`L=P*NB)!biYb@~YBM>L%oFNnw2y_e@QA%*L%HC~p7lsB3;vDF&f?`iyySJF3zxQ;FT+x{8rc2P14{`5Yn1G5`HNUhpe@>U@
>p&vZ95C>-QImlu#_hfNYEa?4&NGkyxW?-){5Tz0SKYW8{7dr<FjIcN5Y`U~h*+@U^H|yO5j!)jBBY{j>@1%14MLFSx?XdBEj+s+%p4PfT9IJg&}Y+Nw%?83
y6_7<1}zT7Lxy{|7j;jyIjyGIUVu46HdGO)RsL3uNFy!Mga}ZOWL*Geaby-%l~QVeaA2ZF3Y?EP4a1{mDDka#XO<~OFTczz9HnW&Xw{NW?)SvMPFRg``crJg
a+=kUC7W2Zx=;l1oeI`C=nspM<^KfOr?v?EzY#|lZvwKSCNX7p%S}F0H~wP*<LSgwq4N*5Cr#p?{cyeM%M&ZFx~DT>WK(dG(Km2Oz_yZY%z#pSpUROLZ)8lh
S91AFEP(OM02yl>h2*)PHr?rEjDeB{#l81Yg5D_OJ}{O?j0c|)a&FLVhh6q%X#+M_vKpvPg269e{SmYRT`2O<?n@;dhOJ;ML8v`$ME5fRIF%vBz9TE3r^o|C
1B#xiaK?UY%SaZy*V)yKmUE^-w3eG$aLiP^m#XuDNbf(XQoC@!xK_>&`W*DxjLx*f!hqmHf#xJHXS^&59(!csgcA4&Z*$%6CVn8j;pq6AH;BxaE`|`+N5y-^
odWss0KZ9_lRy$Ii8QjTn0*p{%x3^3I@<mc?XClj3>I}yY`U&3g+#IW4AiWDg}~uzICj1f-cR>p8xyOxM$P!lHP`o#0WL#1@_DJO)O(uMWYoPn=F}MLOitf!
h*z}z-d<>inMEyqVbX&HxUs~>zQ243AwDnf=E^D(o^#m63*pUq+k?sWb|2uGj)rzf2fjNbsxx`_M~a!>*T`317-$YG1c1-}T@d1&%G8)u3{9eZh27z4uFr8|
kCshrXVVK$Y`Vvbdq=FkXQO!w*`JPx{lpO$j?gT%-oJXjWbMl-fCY7a;i;vkOpWUJYe+26=1%_c<zw|x0Lyc<g7XfB04a5TU2vtGd)@h6XC-GX&;yGu>YEll
6GrNzI_AhrjNhoc!UZd>;QATwFLt??Nhwe>5Ed||couS=Sw?Lin0VN9fY~fQ<~8lOEQOt$?!05JZ5D+Fm0vKSW>J{?<Nv@gj$=--ru?z`2cs)a%D2mgt6x;#
kv*;?yM%6PoVuTsf^*{3h@k<JV=>lwsQ^EECd|+8TcR}*l~9LJVlLD&pHlSx@ntB|7zFGVXb0|sap)t%=IC$oUQMy0e7Op}!w`Vl)SY4bYuOtLZNCqgd<wTF
sP-`El_a>1k?O6c2e%XlY;9RtX%}ll&g;c5B(@Ec-S7sYlR!0~?9En?--G0}cyJ%ErK+AfGb!d7Rp{!czUfoj9OrS~h2y0ub1c3=m`Z97COvN*vgjz(cZZzQ
^Us-g;FTuGE+-WaCOeA-iX3*jfkAM86x%@X>Wt$%_~MHw;Reu$^}F3B{&j+2dD{6gFkN~v#-X6bKFRUrh+#q#qQ3QLziXFRI{TwSaLZ+)@-<0x`+MNm?sS48
8N!Q2*9PP&d&qqyWiXSQDpgZ9Mq!bThY)(9C4rdzY3Le(%(oib*@kLQcM$!~KXuB4Sbx%4yok!j0xu>C!-cDRFr(dqE=v-M@4?Q_rB5f_jiSouQz+Q9)=E__
i7mJFOt!Iaw~}^&MZe`S13VJdZ99|3&DvNF$oVX7BT#$nf4lBr*K<g5p|sYwe2X!f%u0`#qxz?8B~Yy?5})RealE{HpLJ)*9BP2Nh9!&S=uS8~JW?NiONC5f
fSs_E?z<U#YoP?E0AHjB?!)|jtIqCDot>O3Y+Hj0b?=`?c$v(Qws0G0`o`vJkf@VfF8jn!0pyJvZLPCy)8h`$T9_9j#<1-Q_88M%N9?veIt%-VwVMP<SPkbZ
j13+kQ9QVFPoW12wunbamY7m{ke+0JRz4ud9nCsKgO|^h3E@ck5z&z?Mt|Jt&dPlJhY803$mt@Kw$z&NKhJFc#Pmi#NJTNGzR1!PhrQ2_sAJ<Q86hzAbfhHl
->2z^+Q|$gc<Hv0U%kQMw2~h9;u{<LG|_+Je`SEp+S70UcdhYN)8RM?j#e_yTyq*D?r{+)0*GT#A$W<^?gC)yF`UuN2&Dk|=Pd#tFdf(TFV#kyS^Auw-*?8K
!@1MpoJ%HMA!!Bvf+ke*6bK^_k9wWle)<^Y-XHdTxZO&3X@b$(8HJ;SJiub8U86$d!7BP=>bvV>j^bJMIYd*whx9h4E|>P1pvuUYo?okLQXHA3LH)mfQvo2;
cfX2RVvcnnwwsRGukPPlPPYL&q2x$~Bh`pQm9n|=F_eptJ33G6Zt)V4bSeTtB|={-2%S!*rJ+H^qk{d;{|_u0-f9|@2$Mk~@BsB_tb+qmOX$HP%D0+3yYuUq
m7;8}2bZ|$=AUX4dR)fYAp}H@1CY_eOcgxO&nKbHpmObQkVr%eiSPR7Uy|x^ns!0skXgwRyhZOrX(nz7dH=sh{Jv0Nu0r1lZGJzh)P2hQgZ(RrGnH$jV4`T%
Ki=(o7{^Ot>z9kl=w8z9YcUk1`!OkbkGz}C7TaOp3AM)2tI-7BPq`D%5|va+)9%*Oo%zZl&9cIA>EK=e+`TS&oGY4=#a{V~?-(Os0oU+C;P};(5X&I2j6(8*
cBmK-hD&I-el3)1!oiTs4-pynR7G%Hl<e38otCDGw9mdM%-DzRt6~RFlx0IAqy=+m%WSc|i;x1>VI4VUuEQ*?5Z6$fb+iS3slJl-`Izj0XF0k0wU4Y1Q_CSc
+iXBPc){E$_BHqt8Oinl*Rt2!NZ}^QRC(zf@%sRTk#CVm8!lcP2ywefy3M+x`LJ{YM6EllZ}5H<eNHyN@s{m%2l~+3nu);Y1zT~m`wEs4zR53(5+mGnYrrzW
I#aeZUqrJUJ5^yRm|gjk{$}z?mE%e;Rbwug)B>m4ZQOIAB$N~}EoOzY&YKxUS?l|&0zsP<bAmtUMEn4nNc_s5`-0m1W{{-$JWDQ4Rfta#r*h{Tx75ZYMw$OG
N`RJX*2%iFqo*c!NaT#v%IUtZ&|EPV)3PxVx+_i?i!cLMA{k=W@yW$e8TIfQs_0rJae?6R$no9t6pLlFdV79-E_DvV$;GhM!qzTp)oAK-q}mXYNki^{jXDa)
SW9u%tba^SiQjP(VgE27;1|#`LNxCt0Shio8bOhyN(f$a!!3g=7mk1ighw}vplUq0O!tuO``E^uWp;!bX%&vShv>!opiD~yYh5rN=TVZtiy>PSX2|56TFp&W
aWd8A@Pr*RSLoDFNbD=~AHn$|r9K=X1f`VN#plkK_*{@?!opzhR1NWA^e^b~#>hlQfb?Ji3d!B3Wwa1VAgr&^?#<&4Az6=21fDOXL0o=U_gy!BE=)@8laHtx
qNXnG_`<D(^j%}vTWha(;`jyBgFOn=uha?p_rxblC(%0b1JQs=xo?JbI8(qqLjqBlByB;-z<^v&kC(Abp178@dn@~tm1;*0nsujUz&!gZYPG4Pad3pVrUuQd
QK)Lp-Uvn|${!zvL}0#)@0rv&ZN-~xHhE6fngp0}7~l6cw~~(2a=*n8V1~#h|DRv+3|d|jH+!$lg<%5YHgS<Y`=X9w4qG!8v3G&}iKqO-Esz>;&AXd~vUp2O
#@i7gfY(A(KhDi~sjAFg*86Hwz(c(1<CNQ)Oui8rvVG9`T!5huq(poj{5YzCFp^%)iSz5uTYh|gkxs24QLr{I6Swy%pOCZka@H%83dXige;ysMYWEk{GoZpu
V6=_rcTblE)s%TR9d1exCW<td*Q=(u$iPgcvv7VtOgtX+JHfNs%uD5bP34o}SIQ^IxIeBFs&j7ljmx!C``y-n6?IfzDDp+<QuZ3H6hf18;AWTV#CCbLbcyDA
^gPQc$(uX1+cV+8cAvTTZf}BD0KB~i&O2ZdQe~Xxm=#d!hb)eD<t%E^63seXBm|`6Vsr3heoJxS7QE-xgk))ci2EXFU5*@l5D*PFl!kFLSSx8M`^bp;?8gD7
`&H0~Apr%RYvC{p1EhvlMYs=X11_xmI?1NWS5$z`Os7yNgtGm3AU3JqEF-=EA)_~yBAf+Up%Xz8I%)JpMy(2oYLkJa7g<DE&koTCcFPwRYu*7MZC#6={&t7K
6EFtvN9@dXNK1b951SNDqW_phbEoQdksvAuCOY<fc9~8;iuhe_x>>Ns)CrB59~+N|(B@eM-{nhD6`^yZcM%nS6z2IsPAbpOvqE!)B9mGdua%m($BXV{EL+QK
c5TBl+K@xl3#+ZFgSt_NgXvMpa?<`GVFCriT(BlqVl!*514t4ra?31gMEGQAJ9IOl{bPB<T<Hr3#~I{W_4!rLl=iI~Xn>cbDp$~(zCdQ3V(e97Rfofy;W7=n
n<;v8uWyo<J$iO;-0GBCQVDL(DdpU&ukCMTenPpZi%r^mt3yQ=%#@VU^H{g&)Ql_l!0GMe)BhwUr)mmdv-}G&7;1(Gv{1tplS%d=<}b15BUSLFNpDrc85nXR
pJK9ka_>e(jBfob7x5co=y7tvaKk!#DvXDEv{6{~;bt$C5@Dsk`L1J_a9L9y5p?V(6EdnO3>RN7%$Qb=YQDq3eWo9uwNCjJc(1V2<9BM-6@jO*#|Y(z;TF^B
>JKLH950Vgl%@ayzdZV0+3ndR1V*0+GJ3Txwa|eg(6fE1vM$n>DHjva``BqUk(@f~EAM_Kb7(zPr1<N1H>_1MjW_=Tpc_j>;RmSUf0~*-g~iJ&q~Zc?FiXy&
VS<4=Cq862L_DkzF{ycaG(7D(k2#RPt?PFQwnap}A)}l9mOuAf#m1x7U{#pU+_-{leQ$@qs_6*7|2%)I-yT;K3In?CwlEpJ4;T=4KbKX&EoiZv6K4a~^Ksro
(V_i%7KeDV8zmc5OS?(COQ=J>AOyryCS9|=dft1KbVgH;`UogWeF}!9Hvag;W24G+(mT<qUIGY+ie@Ik2bQ3#t3Kz4zk@XlsoJ)|m8Vc)J9+2eZ>p-%%6s?O
t@L+x?Jm+ZH$aU};~-U2OkB}~0Hs~*!C1k5#VcKu1Z{{w;eM|WF*hG4Bsv~x>*d8)xo{Q+(g*Q|b)3D6G{yDGlv0r~>|A8)oK7!uJM0hC-eKm3&+J=INMV_5
Z<Lepfnuc8|Hr&fiB!Mf7!Dv+<9ysb{a^hll}BD))FYmmxh3qR>;FJfJAmJL2<!15o3Hi`8Oj2|+Vh;iJ<i&Bg9!BboI`?X|2_b%O$NBU$f_7qgS6u7UeIah
yZghW(YNyW%28T=mL16Zq;y&%cU4&~Ag8p(ezCeqvs)K?D*x5QZGA}jvX$dfX?+M60-u=ylNGV&x*Fx#HrR2JJijzM#cm@_h2p&KqcQ6tgRJaM4>hc~YLZ+B
kY4aiKNi3ZG)^9W1)+2~)~RRMp9G1S8REY=weaw}PFGbV<Q*})tMN3BNHk}t^-(%W<{jp&Z{vr1Ysx$i0Q$7YYBUN$X&Qm4RTh4Oq=CJb)7vk__N$%UloGs$
xBcn#-3pub8wzawt6!32%D3rtV(8soLRt}D{szC2|Gh}69*=LCaVUfHN+9SD@M8IYpaS5EuiX|j6DtfGjf@!ygR2TmZ0*=m2BE_5zxpV`19*D_wMM)EUm?s-
+#I%H5e1kxNbSgYaUH}hxg&H&@Lf+57j7$omqQ{_)D;an2a>0<LM>Hy_8}VIDU=!smh0y6dTK`kfHBjs9F!o8he*_0nTJ(Dggh_2tF=al`jw2EA0B@O%=oH;
>&wg=%F=-q(_0z67B2Wt8;C)aAC{SJx_C1Dve3q4ZO`vE0U|{ReJakk@j{7!6`+fOOZEvRd5$qUUdK=LC?^xO1hC#T=hgX(7e7dO)Y--TzwV0shGF7led2nD
fxg6}UyxmgeBA6Nk7L<gSWOEdjRAYm5<&HZ3%g_B!dK%D86y2Gh`f`9qllH>I}dy;62N@qT*2J_Je$RCTtQURMNQ4`$SpJrZ@bvSNn|J*|9BvXv`Kq!1e1~O
%UzV{1oKsakl$Evs&Fc^ECdRQFl$VCD*UmWOE~-1?CuN^djZQFZKJLRBk1Rhu#R0U82m3rM3;#}NqzH!BHyb+(+rjBkXJBrrERp8$>}uah(||s#W)PqW*&6S
lD3733uH1K(2at5r9Qmz%`%6ro{Fkb8Xky__3DH@l9}2w>flWcItEt!Sq4|(xT7x#fOW8Q?cUuYcQ5$ZBt&o^7Fcy`XsA3Z`G*dkb4n<4&}0c*5l+KABs=8S
^I1zH?61;#V&jPp&T6`DQH7<%U7?S$Tpp6zvyHpKHjtL2IkHX<{snOZVQHkHOMCAv&UIJ6LT08q+QZjMj(R>`8&vJU-DTwr=)uQMA~akf+-5R_NpZdOhQZ!J
Dt0*3%tSq~x?UD6;KfZ}<k~}mw8Q{3*jLbN=61JLm68ba&!{xw=5oZ?`p_*n1FPnDY1MT4z#ozYie5|QJ<*$4UkDXkQ9f>$Hx|=Bat-DdlmxB-3D2dA!Ht{;
U%T2tjQgw&e#g5$zr+yPv8i&+I5k?K3<1T+4h*T&;@k{;trF<iRVor+PBEBCSFPO}xy<*xqX_mcxNIG-vX6DRDJ5jYz7mN1I&@!+x!!XpYUK_J*WsIY3m9xI
OV7qokJ5b#Sb1C}-+}T{>z(3Dl>c~Hd(u<t+(IxZ>!95dR&goV;@j*j&r?6<fXNf78J1cz-g(gLy$&7X^}UnuEUW&?+FK@l-e}(MqAo+&FL`xh1341lhbzy>
;#|G+slRk{*ohyHkHecM2HGgbmA3Ik4X=E1;{}7*WFw|UJaT~~Mw9>1gF;hBSrVN&^d~g94RX%2wY<10jpGu%TxrzH`tycqT=FAS=kFQyT#<NBy^4Sig`03l
UvkN?7}p)@a1)04{l8}olQVG-;iMfZKwAjlhre1p>J}e1c^fVr*UCFmMN)<ohm-NAC*u+(JG;&(i4uP{Sz(AM0;QtY3W|cKxrv|uSLnO2f_zQ?s7c)<cES)A
&TMxCaZ5cFlv@ZSUp*`0p(v>3Z1*7WD2h+#5r`1HEO40(d3*pmfx~63G9Pp|G*7$uPUS_ylzDm>S1s!f*VQ8VgatXH;d(Jzgf&+nDeNbuqK5Z=V6$izA*O!^
JJXcm`e-V_M{A9RfCKU_3jA&{!dNVT)}&EGC<1u)I++TzkGsi<U8dq9)I*_u5(>$_|Lu1Iq$KBz2GDhey-~+fsvx_e>mX$9OG|=F!8^K)uXN#d&ZL52jc~i`
!$JOcGN0L-h)&_1efeN*!f^9qt1vVd8U91{r!4&K8#_{@Z+fCy0rObUmK%wDJ5l3FUDc>Fo8-f4v+HGG`>sOxoyaae<t`}KxG6j*Fzf1q*F~*3NLHc0J)|Di
P<(iWRPK}D-EwNfPB5X@!?41Z4{R3ndi{f+KEE|_{^qxyziq8a87oHE(w>rqY01AVA_*)SXXcArcKM^E;NHIVh|9%3I3s{F7J!BuF^e(yvDfEwJ;P2L6zTSN
NuV9pY$2?VU$F3?Q5w#w%H2P`W~fLyTD|`6ximAJExV<587NRoUZIVJc`X~B*ZlO*VyuyNaUzWQUc5dmT`iu;57-1)FBUR|;rHe(iPwU2Lt<j4x<GFsSHdRe
rW6Bk7h5?^&nOcWGq8S!ynj7r5`<+l+W8uTl~u!DDjJIQJdG2QH?d8d-cAJ`1gr3pwT!V=K5ONnm@qP@LPegyQVmv?e!Z1?Jj_JU`Q3*v)djlLsa=ic-9+xc
=FxsDBZ<3mo6;q<62PZWel9WFw4-w&Bu0+hh+ZNG-C@llPzm@7WZ=cSApbqsS~%ZPZnc>X>P^iN<R+)x2}E4@Svs7M7QGj7A%2@?$o!0p!gA#g?2F=_t*{Mg
6Z;1F@L+y8ky<I&V%Ac-9>fSU_e!i}725R`owP2*0Zag8xHp6atyg}knq&RoF$EHCJ~0&@$2}z>%Y2+J0#uCb-z%Ajm$n?d<2w)oy6;QPEKnV*66XvCGKj?|
c<3ET&V%Scw%%Pvb%;tnrkH3v`(Ru!Ww`6cv3Nz$#VBlY9rOuvM#0ybQ@X6n$xM%=-<S2+wEX#vc(m6z0<w_1s3{O+2irR$kCK?N74OR#9n*;uJ<i;KPA{}P
OZFVoIstl+NMTZ3p@Al<_Bp2dgGvxs39eyN;y1lJCbHM%O@YJ_lzEwl8TKLI_(c8qOXS!$j|)jzbFpGpNhECN;4Ov!6;7$Lk%}XBr)2KxviWkX%kuxNAkmwP
$PgN>mBJpd>t-kL%FNa)O5kR%@!<@iA@rDI#rCDEg_V1y-Y>$(#$RKgc-7nP99LnU0L8K^uf4BAPyknGteik(FmDC}K#T*$a1(Lvuh7YquopsPsbJ)RKDTb*
`0ci&eD@?PMOUg<HZ5s{Y@}3{*C~GhrR=K#Nmj&8%~NP%q7si!^3=fwttLZ;D{p!4{~geDGE+=A|HVA#sOO>Pht)Mw!_|p}TJ^2=TYKaI8d~1Hn~|9G-dMzB
<D@WrD6{AQDV-f@g5;r4ss&~M*Sw&uJ&d`-pbHk;;n@xY$xZ}FU#&8WJH-$&gG-uTJa!2G)GA3X%shm#GTR_jv)!CWr}>LCN1?7+)D~`19%@rmtF@W6RnKc@
D!?67E-6OZ6A+X9o9XR6TnICd0ZI~rHkDe>s25d;^ro4=*7&*`4^{Y(?{YOMB<*@Ldu7zeJXpc2PP>V#9+RfT9C2o>SX<g8odc%K3+V8g>h3p(zWn#HcPvBc
JRk8zV5$NK+Xi=AlL~xhB;a;-A(ZquDAx;OI9lv6J~{%>A6wne&(;t8Zai=fWZJO!EK)u`NcW{vD=&><&NN%Iab9GlzlGtBV<}U_{}3qQF$IH>|IM0kCcP&j
xP5s?H%+rWzNSO@>65^{hUdClmlVakEO5UNSl_lRX~;k;VIz9&@V3rE^z$*xyb>IqnKJC&E%(EL4~(+np)Etf)D7Ow<jElk{x)Ppm?)kX<KHGIN%c9d*1X+i
S&HwO(rWk3rRJ^Z#o4f;g04*M30ys|$dUFY1;&HufI>pjTqJorM$-TzlqLQnGs@6xEKzxEi<1s4WA^)}ygiMsAZtOw58*9iEgYp+N4i`L<r`nV636wj-ut|+
+=>4VU?C&7*Xr3ghhF8>I|0M3`YG7PH#Wkh1N4X<Q@3bNifdwEGa*?<tYy#z#4u%lWojV06C>)Z&mBMiwMM${3_ZOd?0DlZ+Z?SdH)<Qxp?J<odB$7G7pC>w
gLwnG@EZ~xgtW?9N((y&>MHNfP|$qj+jL7xhS#gEjhyJV&ac9vthfZq3?IfC{IHZD4Z3fMnyY3VLqbV_U6Sx0rdx-Wc%ov;i?OqLIsr(DP9A|G9TYLyJ!BC~
DVK6`^1us;b)`c7p4WwVu+)hK2<vFOh+!1h-L65f8P85k>8eUQXje1FCd|Pp`wC2B{wP{4zE>Lpb49~3f`z&Bhv;Xv?)+dpz4;s&iRSo+f2`O`c-8XK!z;ml
xO^=T=1S`th_Pk1wYS{;F93&+ocfSS*CXTNhkLX=O!n+r91XN5$?j7CC3X9rb`)tTcN+9Sz3%ae#XRW$1-}w)8*!qp%#q_h7mxc>xTMER@}G>=r{;3+IY5@)
!FbFwY_S|6&i@}pPeYggn95xp_vxo-(&rHLG!dZYY4iJfp}CEv-Wdt<j(}13jEqTLY}e-bti>k^70IPiWKaLr%dzR_lLLW!Kc?3YX%8`Wq?mK#aiw9YBA55S
cdfdr#>$Xgz*0s2z0bidt;FkS#g`R1tU`xD`NW=5b(m()X0*rl*nGtbfNI^G=pZ|>JVc4vP(ghOaSe;v6xRGnLEL;@=?}$;YF1B&%gelLw#Eh<%BU1%NfhuC
c2*Qh9tDv^h+}TkTXrnb6}hVG*riW2qW#;DSPrDoN9Sen?4WGLgVP4Ga~!M#7Es{<E?6yT1W4kOjE0h!?(p*IR`UWltqkOKHKXcmF^atQ1@KTFz0kgaEDT}#
9XWaA{3_yhB<gv_(iMq!=e3c2Rdf4Oypo0`qJ}Cgnr4&ofHzh{oC3vvT$lVSYQ-j{qrqBmcq?50F#BwL?AwlmyV%!dzPTom&PGjbc6S}6;p-|F15qp>TPsRY
n;10;EeG$`G*-Lv)U}q><D%uJHzMIp_keH+J4=Kec$m=18rZ_K<j@v*ee_@szRZC)a=bkZrg92J($ag1C7EB|1qppm;efbZ?~<6_b@mWlP9{K44lfbNqla4w
T?C^}9DqPv{!#@(W5QXZy%31Ra-g{Ov^#CbrVjL*>tTH>3zx4%6_AhM)qOD|Sx$kS8CNOB3<ixlymk`7S3O`8rJwb{a#*g8!uc5i>`{<<QCuM#2d6SmOkqEC
*m)a!28AvZwwz@JS9P5N%=T5(XG(`F%J;EW1bgEX!jndCkf#MBaikT}7ydka#zB=eP^5+g@fD7rvaqeq;-}Ea391YfP_0ZQ-dIoiM@ucvDzDS#Yc?E|T`~a#
l;|jL3HCVS=224F2F13n(KxXOU9|ndE0Kc3_kctm-xw$evR#(oM#nP>o=PtD6hC!umk%cg5M!ulmqGe#hV_rwOUu=O_DG;(6`8>-n1yJ}l^+ErLEwTkpEiys
A(=E_C!wP%s=DnlE&kkt!nSQ<gsCUEFYf3YwlV_LKBZHn%+K2QZlR%I^Uao8cM-@%yMWQ40oJf@eEKI(P5G86b{-Qr4^GUW%5+STn3K24;u!p1h#q`ymt;tB
SeqBH`gVAP&Irl;vbsdjl|W&m>?Q?7RD3i))1cZ=UA@Q5J{I8#LF-1;zezS+Jj!HeZx&^RD&llvj)~>8uw~`cSQe>;Khk@R_Pj8wNha#GHmO)&Sj4QPc-y2d
j@1@+KK@xu;h|#F{+KdwN;akiQBianx)KQA+tGMILw2IwNmt4${O4_o0~R!DVO!<jRGa)gxEcZZD-&@W!i`?E3Lqz!B`xJhe=d0V;#vl{Yqp|j-Vl9h|873R
o$JH7Uh^J>if63<!z>|l|MLyYKI#mFA!s1{<MCS+e5)3Dgu=&`(+UZD43DkBuUM`^lv+FnxGO8bGkr2sAE%R4!dXVNF9lWOm{ccE{&nW(f!Bp2wA)lzw4J`4
4+J9^nBWZ*r)!OlTn)HSXI~O>(EC6bw3&utJ?^Q>G4GPxx)A(APX3dC?a=OWe4%$D4dSt!@47A^Lx7nO({UN`+IgEyH{(s*N<ZkJD(^vrDm&-U&sKnGcfWDj
dw(TZshxXLne_-g^i3ILvKO+Uc(Uyhf<kauVR>W%8fGS^bEWY!fVBk_$Hk|{HI9ENv_6hcrdhBNV+R?7c5o3{ulFXe$<=ik^tq$o3P#D$km)^H1E88JK?BAz
{0@wn#yoL8V|~KXe~{2?DgQbB5Wm>+x;@OPe#)lcup)PHXQg3bc9u?g6bspPCNw!6n&I#0IxxSZ@=(VCzCDG42zwKS>y6Ceb}l>3ELO%dW?p0MwoXj~tIXIW
0DCpHiD@YQrSN3giWWXC_GJR*&R_wlr4{AVp7DgyjnzstEX4{v6IdX@_9cZc3S>M3JruS*6>9~IS`GZxc54B~jL6`PfIl>gzf)si09C$BS$DHk6(st`gbzru
!{KaS*opK{Nfzhpus!?W&e&ZM<BJNC_|NL;k%y^I&vO%-%mL+7aL`ng(228xGre7%5Wtx5ixvn*qQ;=W<v^P;cR~X2&DAT6Oyd}zx!_^ll$F`esBg@x@lFuu
Y-PAPtU6S?Bz4<HM1Ii|-Nc8Z@wl(mFJrquXZZTnmdbcX>y8xDAz{+k1V6hs0?zz2kZiBg)jq1yi89G@ddJbn9E{tSq`?%)XgkUSo<gC&IrMhOQ?0(Mv@Z(?
9Wk+5PATwHgs0s{KL&m}T)d>k64dl9U!KC7L8rNfLt3{jD)!ys<P}_LV$i6?WfhsolP>B+C%STJ_SKXLS<^zr!2a?Ts;~lH^!*KbkGGdDJKOa9jbL;!9&qY4
$cSj#lS57gcdeaMN*n%;Er#XQlg0gqSQUa0=iO&?X)vx4q1A4af3W7#)#hhzylf8J{NcPk^Fqj(y|geZ>ma5>9OxU4z*YQruO{bo|E(J#bP<=x3byh`MIT>C
6WnKQ&bzqFwCGOZb_-~}Fm7bx3MpSMY+I1It<}&#CmR4ait$Lpni@T^$TZ5{gc95Ajo+tVc9u<#Mf8)%ZPzxyp}zV3(@qeI7ZAkO=n`&VDJ|(Udv)m5;hhHs
3q>XFD1j57vUr&QKv?h1z>ygk9{qaH`F5%-h?+ttVoMNo9&8R6!Qz6hxMsOJUAZgUIa~Uici)B7I>v8qnyDlRm8@MVcts^GCslGYr|}r#fiWATZo77%4kpt}
bRFzacgd__ZIPIOzXXwzyXD-uz%#q_U}CUrq)6_-9O?2Be<vx)!j)eviIc3H#jmBx0Vs1tW>8bg3T}iCxcIf}f5(;gpIW8L9BsY<SAO|h*N<`(0zQJXn=&m-
+TIWLyN~DsV9iv0^3ft|Rs46M(dzpOg0>@T>xKwlvCLzP=lo)<`o{v?*WWmMZqsh|p|KAedOd+j;N@^(A|P&_`1C+v<g)1ooiN3)BzsM;8=?M$!f*b;dF+N5
z{%~vXu)K4FqDhW>u4)X38)3lxHTnZtq?$~qiBvSh6D#XKaTC#_u!1KJf^LkVG@f>Y^Y^(=u<7J0mF|ERiKQ<zbmV^h3m~CFDr_7)I0;IIJyV~Rd=Z9z{JCH
CF3R$<tCl&_Y|6pwnf-2BNWi74^2Ri1AG=^S@S%%P&;0RSB$oV(j^Q5;eryTg4$VA37~gk2&Bw)%%Xp&(gj2m25qy7(_+?dN0@0VjUopv1?Rs#U(73w71<?>
8SElPjKVcz?&T~#Lt1>D%Y?PsN8c)U5ERSBOuCF*tZ>Pl-!0FmDi@f}_vqxY+D}W{ywLR)G1p3CWKo-DKYD0RfF#vxcB(aU^-T<Uw6%BM{W`H;lA3ZFpcCty
WRLKlX`dgQ)k54rT*|Y<Fuv_rU>-TD-~nRa8Y+uYe;@N$bBMz$-~A@mCtcM_z5CjAuGtFLql2hAnQ*W8Gt`58(?uCcQ*1KlwGn#KZIf6}HN9ho>8lFEJeU+x
ryIc5ih9432JPGv7xcT)cUcBYe^q6cw8_u)7F}uBC+%ols?j|w<|YeJo`EJsQg!B5PY33`-MSTdy#e?-jgT2C1?Ad|ka^EQ#iIT|+7D>RH?VddWxr#(2$sg?
&G+1+#!}iMAT>O>l3UnozBi7?0#7@TFU~xJNKZ@Pum5}~e)JsKY}!3`%h*Cw=*HXk`ICee)Sx@Z<60@Hh6VzSLDF*r3#bY;1%%i72>vQ)o!Sjt!n;KBc_ec*
kVZACH>Plge6rpG-{gUTrqnW$JP7-)Gygm`#r%I13FDv!2`>@%HSBfI_2I)M|1XO7oq-nyR*FUw;Xnqn@1?@t*zRdJczpt%XGIsZzXV$A9D*!PUD`Y2SG>tp
af%+RcFy5w9&jK$Do`8FLyo|hBF-yIT!Jy6yJ+$B5pd%kdJwFFhks2ci3Il2$-WK<;4zu#_v1ll=yize-`XV`r#T+u3se`wc`}?ff&F;2bk<btj7VML8@P#b
VktzAq}421*nIk{?~PNCB^2oV@Y_jBA-@N6j5Y7C<1n>`H0y;d!~|ffb1@FxWf97)IN(6b1Ppqbzix2|^roNLXeKpxGL#rz?e`s16nB0)a6P!axr}s*m`+nW
VSGT*6Y}4G5=@u?zexrZ>7S@Bm;FGWxNQC%$yxhE^1Oejcp6K-JF0q`$9|FUsMiZ)3a6PHR>EeRfwbf3sUHYK{vd|w=@l{@!lm}a49BWgysS#ZId_>rmhwe!
W!gQt@-{KfqGlR0gDnk|@cjAR(X6}hP(@30vVaUmm(h$z0r_XF^#*uDxheF;$N06l`JlaPcA`V)UKPy7sjEgQ`;<A3h9SO?5P4IM{;530b^G$0hNjugph!ve
E1c0vHKKE%LoLNcLU^kg6GQX+|8I}IX1eVAr3)ucoq{==bdQkz<8I_Y2-k>i;?x`a3vo0V<AE?XQH`rZrt`hxFw-Msm)Q(XlTJv=I0n)?Sd0W6TXia3^G(UB
LW&ouRO_iLc1=HJ#)Xz5eLldolvWBA*qIo>Ud#ELRB=JyQT=G4i#5G|(DOZPmbM31@jO^`$6#n`lVYR?#qxvJ)m_9C@Tr)B_Z#>Q-BCl{qu3#Wb3=LnJno_g
g6>pv4D)EKPgt-fS_(uM+7H`(paY9S-<EpBlWo1yv8s>qj(Y4u<ZseyHp(YoLkXXECJhf_<~?a*lC7y1+iNfHgvmDLTpcHnn8@@6J%<|Mn5uJvsxAK%d=F3m
UiHMN5rCDckw;u~C?n3V_~AZxtWA!pW@P|Vv|s81PVu@PMx7t=+<(Z|!XS4Q(UV<f{*z*-Z4AqvbQb}|Vs$wKDcm__@O&eF$WXQOjZ=rU_$TfeN3P+YmR0l3
KlhdCQ95|Oaj~d;iKqh;gCPr!Ly;Y?{vM%{lF;b_Ui1sAUnyf;FK!aRk)w-EBLks-+vcVN6Hd4AU!+0j1KMs|{mb!6BK;M+_~8G#53X0PQ}@wb{Kx`c8S4hT
Lf^&CkgAH#?6YI{eS7DgjOUr{VeSEB9Ae4Xh}$qagjEWk=-2Wq?z4Y2**{5|g9j!}Kh=8I^*_-{DuHi<&35dJ0z%SX<_*cX1zK3r1MinZuzhNoT}MJ0c3!GI
DOVfFaG`nFX!0*s>mqaTbYWc7w1+;&j$6viiD9rO$_qXj)~f%3b#pup<S=y`juAPa0FT$28{qQ-L->zmMui3vH{3`qM*vt>qwCn(ufK#yor)Rybw7jeL#ppr
*SB=ri!?LP0(&UMNx{><C1B7xd@^+4Y&o|^P#0!8f2wq?>N6DoDIyratCazMl07YmpPsjSpY(eEDey{$Zy7kKzEiszhj<4M$M+3Ezr`t`bUF=~)2`^2qB;T4
r-L#QwcjPHtt3Nft_%%C?Y=F`-1N17zg4YUp*m|<9tEG?j_^$tj((2WA55>R+Or~DMIi4<4Qi&rTy(6DQn>yUjIh|~stbDLw&I#Ufu_;bJxCHI{pmuIbRdn4
tQcd!t6xq#=}_F5!7iLshSAxdF4t5lkb#j(Op=i+#`G@|GKsI1h0QB#eNCqhbcANy^eBczg%mqHMD2cFnU#&fOuh?H=4@031rrbmcX*JXk)3o{Dbzc?a6M}Q
Q_ryx3j|S6Qb360*&}iW8}8%Mh1Ds{B||vDRWA46i7tH2_+K9t8-l(;urNzd&`1o8b3uj_zxgf@Py=SByrwM8{kG2bIK2dy#mvi_;xU(eWHIkaITk+yfNaR5
x{oniK4lGUs2#CzKfc?43}JWl%8T>U!#;Z_sMaH1cTgwW21c|0JRv6&4l`-!QIg6#i!Q@h1MEN#R=;ec^GnCQbBUir$`&eh55MA%fklEm9Vr6<S`C8wQ@=Sj
(3Q?n(b5L(=&@(om>Jy|8s#ekHE<3m_n~4dQ$%@4vieM`bPZj3*Adg1mr%cM&=2?c5&+|JX$1Iop{{prxX$pfPzeiHQQg#Ub4825(sE3K$w;*dg@s<)F%#sd
Z%j71@-H<7P&@4rLqG^ay42HFX4#aUMIDam*^<AF*an!7%uwt^X#XyU`2e)TS%mB5q;sTtvc+f;p#dbC@K(c~Q057w(slQ(-9G>4r_}a0Tt~#VN3tN0s^f@p
{3ok;+A-d7l@lW2hv)H5&UwzaB<|=rPs_Huvm1?Cx}En<XWElNem{U8^2~N_q<7r0yzpe#Fn%pfXa>D5uu{0lDMCo-yhV#cvdbQxJphZ^Z0;SX!}sc6{P5k7
vwg1$P773*<tD{Wq#T*?icCCfB(&S~+{LjZdQ}gq*(gS#3C|J|$`V{JDko>6;sOu5vKmX0q{7xc#L-iT`yUe?lyrLiVpqsf6S`9&r$|=y_MPGD5vUA2$O;b{
C{ooF2x~W{%H(bbt?l)U<b%M)Xtj3W9om#VvOh>^tSLR0=<KRuz9NX34{sNb>Ej-7VM)~uf>}^s6u#$*w^|l!L!T9a?JTu6!O!rX(Ka@5kAom@1~<`fTZnB=
tzdDu>tt9xtVdq>6W;;N{{P2KVooiKVuI}yTzg%k8nc`e#!Xgqkwypkso@k+Q}WBjd*l`TDBRBgyQY>fbv%Bb3S6n>b0Et6rDTqLL(2K^6o|82>&d@k$!VFj
UhU8Utir_9J)WAD+g%lnuhF`s#4U&z2)FHEUBEJ;tjl-Y3oYyt+XDXW_kO(x+nS*G6t3ZF5r9u-AZ7yoAsEaG3`Vuh27>;mx6Nb1zzTSa@G@>OG>rxPEVLX0
IA4g^XCL8!*0;lYWa8`<`W4K^p`y6>06nz?V_h~ob^wwz%(h2sWWJnU|9)j6w1>g>fyzSf<|fr?E~$+42X3@3$d3p?OSqCqPARn3+QW0>(<yi_;P^WKEdN5!
H*yp4Dx$k|wE=kF@T*^439wh9Uk}g&d*N99yEi)|<C*a!Q0SWHV>PZA>e<m$-~$#~y9#6du}f3Ue!vqX;?q1@=@t2GP&l_1fNU4j?tLmnfaoE*c<dFKF32$R
zyongqRNh{zJ?;PTne$|MYpm(FOxpE&n>|;bjC9APAFvn8Xuo2;&3xI=UCO&$(a?O2BxDkL;y*0FbQMB5s-}7hzxw+16VezvZ<!$MR>t~&KqL7aVN?`r2<yQ
lX~oS{dhf6s)c9h@$zvZ*_0E&`+-kjQh)RLjAMIrRqnD3dB<m7lO;SOZv02c<iYIPgVZF)N9+?lnBF@=inu(wIKYG`RzrRN<_ZdX2DNv#pR-pk+AT<&UiS`V
#AIwb&|M-jP3t@<Nwfj>x0|7DE_0Tw{hBM|S$?j$QzC=3%%llso*b`L%yg9_1}-?$<Ii@o^7rWh2vY9J2?c~4o6dgDtL?~Acf*ZDAE1aT?hBR*xWH`MzV5gz
m+3#Qpi4cFw_kqZ>2c7u$OwgCKeH8SEXn+aHquc3Mt1W|!tr1EWN5Kms{G{tTH@1eX0ym~-iyLQ(iu2}>9Se@vbN=$6`wq@i;Ua~me-m0S8BH?g`TpI=_ho~
eoIM)3Et)rvkH--sr9^fP>WKfy2;XU-v8mMK!cyLG~^sdYDviI0X=97GmJOTHFg$YKYFW42vb>to}zY40F8iOlXDq<e9rh>yqN!xv@|tfev|?7@|<QOC280h
Mm)Iwc~$EO>;Gh@OG;$^TZ}D1rYoT?GLR8KbLMfo_`CVR4PI4|D(#G&Fb3pV=;w)!*?ikldb>5ZjsCJcuyJ8Z(xeeSDgOnR(ueOW=F&;q{SHvzZ~@{3Y!<Co
u{k^Tt}I3f1r+byYY98!5Ym&L_>wZGPsCc|x<~3mT{*+67s%O;Sg^_J#}s6gE*T>o50A38E0VOl&!|J2B+^D&BRovT@#@|&&JLwrr@P`Tlsj6mCTy#|?DXOZ
)GJ-~^>;@Su1^r5qrjM*+)o)DS5wu@O0ZEa#`F0H;xr}u!LjBfEYxc6fkTxDLwW|RWOJ=)E5_=y3#o#nQ7rQ^Fqx7x_1ers^^I;zp5q(BC)NQGsaXkZwBYF7
O|;i3SKjO5m=_ZF8^m2<GUyutmo2lURsUXcb?c)YiInlMe59Hk%&QD6xhpcny$lX;UJQ?;`Y*l;jnxn7jfEJ+^ICvq0RRojYmS5k?viuk)~J~T-4>r<JlIJ)
JG68FfvroWxmBtXz%Pw%GueBcWJQ($SPVQy$3Mkmj8iHoRCk^{^V3Ghulr|iQu!}e2O&@N@`EZz=)MxA;3Z^hok8p4-ZN#PW+*S$IKPBZJ@RU-%QsCgY(ev1
b41bCYAnD>&+X2LM*tI)dcg^r`Jo3%^<C&CJLrfZLy~?W?l!kwrCmbbeZtru7wH3q<f(^p+V)3rwa@5yP>uGh0Zzd-$!`<Ov*Cl~HQwjj(_nJB9=ho``YJ=)
TeEUCVG<RtW?cv75Cyj?Mq(45n=hpbsjlr!?Z)jX4KzYoK{WLGt8vT@|Krgu@Mhr_+WL3I5<zY-q=mp*<0ZQ&T$`u(URTjXNyC>vH=X&uD1bqFqW~8E8LfoS
d2k)PR-^!5MC~R1NmkDB{#?;rsiKBA{I0Ze&z;Xxu<8pTAXjmFWu_Q?Me7~*L}08d{7om;TTt{z_GEHN_C0lLTq)7lr+IaaPN02BP)9`R#MSe@?gSJw1@3r%
`Cgc8bQV)(XfcQRV)A%fE81M@Dp!LL@ox)A7g4;E#gTCMLt!J&Dqx^g$TQ;<nelg&ju$2I*JC((@AXPLC9_LZ5XC8`5FtJ@RrAE%${f;$W2G0~$!<$ZuL}ME
x(ta@B=l8bUP>_qZ%PpEsPmwCoAZ<u!VoeMFLk5I4UMMwU`*tlya8@ZN|trFd7X3L>2yrndYSw$6js@_t&egdw`c+n%kYKpcj8<Fo4rC#`y!QQCc#<h3giB;
E*7f*AWye;^u-n6LL2O`^O|PL8S4bS>$(%6zbl|EZWe4g$f+o!)dTUEb|(4~3~X+Hs}+~XU5^!yVNwiv;L%4jqvcFDB#H3*CsOEo5x_#%tn*)PGT^K^Jt?a5
;!7s-`%`&q65tHsVe{U&p4i<(-O{Zz+dw}e{ZdX(tMiYnr{jl>FJdoTG5g#OIgG$%ZO1X%P4f%tIB;AjUTlJnQ*vZYE2Rv29N%@qR}+s^FE0^8vag!#js%F6
Eti{x+~-I+;O(XQTS7R!GDV1h!|Zd@9C`myh-tw136L!&=iE(*@2D_f^V@-^f*mAJ)L!Kbh-6B)hjs9zvb;;O9+_w93u7mY2<ET@pKHf2f4$KLO>fZsQlQ0h
K;}2K{YR6}_4j=04OA<6flVo!R!DCM`Z!+hHeB?PPTh0yPE^M1IZW(T&bK-I#iY)!h7!qu3tGgx9{uD7NVK!l>ah#FvXe;7c*a;g*utD=-1r)%1%V|M^w93v
r`4tyKp&vA1Kzo@<c^Eo2I2v4p~R)JkXtJLJ)N~B_pB0;5izTCE5Z|-GEreQ<@z|Md}IGZPzl(?6~i5VD6h6zXyk($*t_3_>l7E92?obFo*pQKE##;^z9r3Y
UJhC?Q#d|JKpGH8&DYXeMj-;wguh~@!WFS8tziO&Cfhv2t=5thp*I?1-xwaAC`F`igF;5-=%)AeWIg*UG;UWb%;p0|PVrV`Vt{iRlxjv?^$Z!KEZYWHvkQEE
T>IZ%%P(*5UYbE@aN)I5{ea|odREaaq(~%3YeV-+MD9shhge?&V;$!mNy+elaLZl^gU6~76Xn)BZj%u;kDUiQ8;0akN5M*-7it}^zMH@*$=qO~Z%5gw2)C6A
6%b`fxiROfyaN!8`cdJ?l<m1imO+d{;PmiaCfvoD9*V29U}0!M1YvI&QUo~Sd@?o1-<aD^S(67pivQYJ^Gm-m26p!TGrvB^m`v~Veyesu!>cbcwkB}KM8g4%
%fI8LwR6M#mXUA~3Jyq97n-LlCo{$(*VZ1QZ>GI=#MgiugoH%XB9{yU4W#8ib~BV+9Y#cn)70fXIu=A-h8!T0LJQcroU^AA%4O#%f<sd{V2V(ZiyKE7@x9M~
fD~y52`KA>*53}$;a)|hZ&#JW6v?1%LGhPGo9?}5w7PGKiah@Agaz*NA!-}5Y0`h)bupjHoUN!v#Bk1k?pb=&;F_0AAg=!uZK+%3D;`PjkO@DaU1ks?8+CG<
mC3U|uMto~f{?szS}>`N%DH5Ba1BHT{#f7JajDPl&Lp;Vha8KEAvpD*q!mbLTd;$-T^GWOYxWVP1<#wRCW>PXq5mCOB8R#x2TR2PYjmx_*z?&_;49CVXm#Ks
R#Ry5QJRR5%2OruDr-MC19Ojo1!bn#E<HZv;N+v^EC{fYiRlp2I5S2u?6VhsI2oYQPUtf(E;kcxcMz#n7g~19>%vGCzx$lP$k+rsCe;Y$U6=a?kh$v4dt}mB
G(n*YTY@lti`qCy$Y=Ed-Ltl-Q&vT+!`W*&e~4W-Z25O=eS_rgLNWp0P0or-#qq#MK`M2SEb3h-(||Eb=;3f^KYuVCBU;LMYS`0MBu|GaoQDGRvC3^A(xJt>
DbHZ68cE!zu{><~q~y&C1ib@6oTF<`SDf^j9JWaIWyT#-r-Gr;VZdQVPN&oj;F^soorc1XU1HTQGIYw1k_pxG3yB!cb-47x5xGLf+c?LkhR?A&mQh%vX94*F
dv~Ujjvp0dNb|L~5t7ofp`>@L`h(wJr*6WB)jyK(EEw3#|H0^6kyd+9VtzhS%hszF^xtkHZ*d5!r~5H0g)PsH?SvofJPAJg&jCgk!<!?WP_0b8vG-l4Z4S#1
oPE180B|DpKWx~voy2lsQD0vPIQ+dJ`+S|Du0x?a`<^S1QX!7#dW8~!9h;?7`jL@x1S5>JVH!M!7e5-zd939rwcuOTF7Bo(-OR8OtDwM|x2d-Bap&%{ae~17
_tq9L399XWT?Re)d<PcgsyO;-K1f&R$zKl0Zg?NcMfn@hum8$(+%L4~bwyhEsMnGL>4Fb%1qX^|C@%ZUvd&Iq7W!)9g#=ujg}x%ly$5}rx0MGYAcv=MH5~KV
toj$1omO^(*9v%wQe;~QLg3GmDK!TLtrvdOY(1&pHBo6p|B}=x@lg@CQk1_@DK$;(eQ!|RFmW%f<9b654n5_&wxthKx1d`ZL%WX+t<63f;Kz>74ez<w*Ki*6
Rw;3~0!24>F5L-ibGdb^R-m$qnXK5ha=yxy&NRKl*uTAQ^7ie^%}l?Qz*>s(Chk>s#2(ebIPx?c^f-ynH?L!U1$zPh2Dw{C%axAiA|K&@t<+OD3kW&z267Ne
A3=#>F1Siw8$(e$b4xU}Gk6?6w7#@w@2rq7f3co(fM}If)V8bPj&EBwtm+~u^@_2P=E3sfiRr@yW9P5KI+K>x@<QU!vBL=m*atj6ZEb*yU8)P&r-}36Oll$1
kes9kMHl2RXd?0PHlPZkcFo_>svr+8zyvBMVIc^POx|<<=APO!`BwW^MTi-P13_5{aM7Ob<xZv~NlMv*RO;~L^4=8(Rh(4F32wJK*w7KYwdI5cb&afbL*XJB
MqUPKn|$M`I}G6dW6*xH?C_Xd#2ZTnI=PSk#Vvf-@;JPpu#UXbS$&b24N*3UVQSuhh{DYxXo@36Wb}^qi1kcSf;iruMkWl)|FBMtPTU16yQ4K!DL(MkfK9Df
IlXk`&2dnx!3x4aUjOhpa`ft+S^I7&pWfXY%>iX1dLGe!=WFJK06EDRf^26O2LOtbe~AYc))V||jw}#HH`KO`Z5MWk%cd?%Yuqjk;iCvDh-3G)7~UerIY(iv
;l`J-MmKb*$h3VZV?2l?5c+vs_>3BW7}=Fw;}4t1i}hmJ`l>SoDsQ@YUSm=%vLT;Pc9po>|7oO?pbNo`MJBS2ITzWr*!Bmy!?F4X!u}?UI=m5uFifCDcIpQg
4tVl`gO09KaJ=p?Q6+QyKda3y8pGb8B>*OfOGJ9IPu#uBiM~%BiBiFlC6PCOwCz>i5Rfme)3%Awr}m|TJ%Wg-j3|6*!!&KQv1bcoPYLv@^ze-8KT4ewDShd|
BRf{1U<*0Z`{X=bZc=SHpb4zUM5w1sBI3!`YrMWROu_JfG-cq{Dh9^BbNaxn$k(HM3DZ%js=uSy=eI)2pC)@xgbgJPj~GJVHu0Hic+iT)Ctl<;Mmk}UB5@tb
31e5zDw1okxr>>t!`M=!S&#?&_teVU&AE=1c&V0>-rvf)J5jJ%(yl5f@L|lymqc?mz`H)UyNzJ!jUo-Q>5>?->c6?)^`@#!zqIL>_RN1}?eUSpCDk6UEM13c
OVe=B7ezWYb+1VJlx20f-I-XcK}mr4T|Tp)jRp*!1dI&rVwOOKF_e3!r}vy);5{bf_Q)oozlq=^op;ek*BHFvP_bl+5&>P4x|g6zC-6aMG3lsUbUn^CBjKuY
f>)Wmqynq`U8+zxh%I4LCY1E}Fn5%(uv-AP8Z>vWSU|z8i6cG7`{S1jh8fOW*SYc+=v8c%%<Nu>yf33H=c$)&T%|M6r$MoxyvLVxRJdkwQWiZHwppIi$os|3
=8~1STvS0>7qlD%ab)C|ObaEOIPz(3IS`fpX)kUD7j3n_5&$O1iH$H=O8Jv#cJ<SA@rx+3ya@!z+(i`v4K@?EVZ2PM<{-t;I%)N%9$7mbJxP?4Et|bty;G|F
fSpGuzx`JQu{3l|t1uiV$!hUKcm_r*D4k0#XbtcL=CJ-{Gi8UoEqu(^b(-e0DeZgMnkhS5z3C$rr-8ZF$6AH>BT|esrRieP<+9Zv#1>xg5vOyr!ULces4JUI
mchM1-ipWy+`MZttan6p8h#&IvQ8_BXS)^}Nq@8&25%hHd}9<$o|Hjxx@5pY0$M&~-VU_7QR~fM=dw-vSd6)!)e7+#+)<o6%WR^_HRlv)zw<DkYrb1$KpH_p
Gq9nUy7?rilC`|Dt^xCGE?jkjD9#Ras{cg0*EL;sM0&J2epjd8X^?GyH6t%N*F|pilDykO3>k^1m9YOh2cBOK-|<ouId&*q%(>YYh1vC{7bUT9GE{_a9i#L=
No~Rcm85Opiy8VMkpI7y*BYxfKtA9r`>+^ejT7XNarM7dy6YAGFrw;BdHAFzbGjbMW$JuDi0CIi-_to>{qNel4irDQA^^<%Iz8j6@fI4m24EiRDnO$+_m9bB
k_I;(QiNhsgn1()?PfmChuB%c-Jj`!5N_HH{IYuyQgLrElY`&CKxA=)FSjrZ90+g25fypkE;`?|g{m&biu@ZkhK9nv*Slj|Ryn!;v@(c5zh4!+x{JZX7pwF~
r<jI2hkxNs861;`A~!~#T0M0o!Db|1Y#G{yl;plpfEn)>l~~y}Xh{7=zo#N2F)=|o$8$mNnQKK@rfEn>7HzAC(fIe6Su5aA=7R?gtN?@3KBsyU6An~x9VQU@
#zh)YGEFOX`UHg(E(>Z#bvNE1g3EC!Q#}yRW)acHFhec#vFRA*oYi9JTVjM<z%y+eYm+?5*2Vn!{;XpUg)wf!`PsMKqz}hH6;I+WVMh-U>yP@@u;1>Ls40Bj
|M-e9YiyO2dQu8SeqE6vr+wusWS%%**+P{+qnNr*eJ+>mT?-WX)}SJH65kI(80~L>biZgmFn)d?`y?FGhypciszT&YJv!OVL^Yd50ws^KSk~<?HJw?iQn)i%
B>w@pItS+{(&p1CiU7V2w>pAdga1F`s2M|q`VHMT<hCffT-XhF`K+V`;$K}2_Xv!^;Hi4s+UH9V;EB7tM47*FhS{O3I;2Leh&E4S^X2kU-3JG3r&TTduGv{7
qb{(Qkq@k5kq3h&xnXu?i?x&53k~P;a4ll!atISUF@J?n0Zs`c&1hL?D4#)qp`X~&A~A_`TGD5mDPK53ZH9U7q#|IJrzRV@m;YWON8D-2jRfB7-&ZAAByhX-
x|S;j1nkDK_kt8_e^~NG_T=UAgkZcT3ORlZ8%WiC)QRP}{W`_KvRU<EtLE0{2r&}r*II5P=clcy5Wr{1C$n5ESIxq)R{DyUpDTs6;W(*e)y6@0Eb_TC8Ts{L
E&T@wy$@R^5AGJNRpo!}<i<*(QzHoET@PMksPc3)1{@a%M+Q;81Xcl2mxL}UQOQg#hlr)i6!sC^&Q_3#p|_F!tN3vcJ<@T1Ts^AT=q`q8LVl`7)H3<eZ7}i@
<@sEM(dI#qRy++0e{M%pJSrhbJ=|y^6gy)R2w50(T0-~KW#gc`lB>~A69~5e(`GZ}9)PAlqm#R*e+OXybQu#s>t+B+`;~>8p6Lnt&mZHVi+9bN>h}0r*^9~Z
0$IU}Pv_<cTWHc+&0*_{204`UJ*Fr~#y0v7+Etv_EQg=05=hqILJVG&;^s~q)zDy<5c<csI*D*UYAv4XCjw{4^&R9~j=bymt8pHgn^lmVabT&ORO}m~s;*rT
<@@RXrfBD<pW>emsy#sh!ZH{&j<_uWi+5KDP$pZ8KkO`N09Yc`2OKl!s5VG~VHk?Tb=%q%h+*Qbya*tG_EE2Tt-W2o$F<>tpV|9J_=`T$bV=m@nu-S=kT!xh
eyc+(mKk68jaU4ZczD1j`}UIVk$kKQnd9mwMW;$QoC4;F>gFW&&z`}VMSKDI#oM@?xeP>zjJp!gIK`)TgJ5YEf`A+BlW?JH&ky$n$cb<2bY<e)aD#sw+s?$7
nurAL(T5L}_o=Xn!aDM2YP+nOJqxpE=p~aYPAk|%Ql1Fa0#&D!KSKOYFpsFI@A#B}g|w)OhObU=oBYi;H#XvZfyHs{SQNFjB;LXI3fdHYO+ML7wyVlh>J}Wf
^LqMi^E9hD=HRqKV!U@jU1kg9t(6gwDd{GD5SzRKihUskhiTb^wrHfg%8mgwJj@qUXT3fK6L74q_nn=}Xws|&Fp*O<b>5RW9uWMXy3S{JJDS|$orU$6t=@vD
;djBg{MXp9=u0A47GRm3&z=DAD;m>0z$|kNgf5*F_EncO4|6q)1eTX@4NJw-qQ15y(S@Woj)VA6j<L5Xb_|t0YM&0Zu#|N2FBGxiOPR<eI8QF~?Vs4aDD5Gs
v&r(b-+F9$_zHXW0jV#Re_o<eqnXzo@K{k=`rv#qLr0luja0Q{UiI^4D#5KG6lhY+PB6nM>$^aipL?Rk=v^Kt#XpN4i(~I9smHj&yQ)y|sIyb`s0YniS!42+
w-6gib`Zn}(q-^v*K6NL);Q1Dceg2%ks%ck*bom%oss3R5U|*VS2lU0tv5pq7})|C&Z^TgL`%5Kst2y&dXL=RVnmN+?U9poiAezJfpatdnnikIw>*=PP6*mB
0RP{_I4l%%@&LE?!a&URE6e65hhN(e)V<MWuJj)F836rI7j*B%SIj?Df6)eeIvIbp&@FY+mSKm;>$)~&Lh$*QqAkI>o4JD^Q`tDnCbLeg`*fJBDoxzgcnZMv
k3AT-6C+i}zM0Wq>rj2;A=~6!`?(UQC5CO>&`8YBA+?VVRiM%=mj{tw{xdPtQiu!#-SKGsqJo?^5#hN$(iZbIr7(B*lD=Msw}*P`Jj9{gwNYkaT+Hdt(DilE
)w-Wjz}V3GNctW>38odX85<RIxD19!gd;xHPXk4N$T)Q`K%3`=f#PVAaF3TsV0EKynh6h4!E}GXti8KmF|y+5q_X5A)=10#cMXNR1ewX4Ha?nmb`i1r)+AcA
l;v-YFTOO@?&{f*S`J*41aIeb@;PGvspz&=l;Tx>AGCI|@#T`yuBZP^Z0-yTMCrX%4*8Q(9^s44VC&K_8qShrEd(RDU5sY=k>M-nvDOOF(w_iV`J_v=DtTZL
KvsFb-DH6i^YDl7-j>7Az7TA&b=Ti}DT=kM+81Og)meaJ#Kl8UCK1fWxExE@A}ZGh?5qfjF#j@s;+l69v~U`JvSqOJB$bc^sxG^{XK(jq)?G017`D!L?9_<!
RtTAM83SiB?UNgQF@8Yj*@W*LJ6OX8Lft_Y9k8-8N_nRAcy*C&r``Gs5N`Hm5Kd+zDR|yMUj{cowtreGvmY0)D`qsFAMZJzugFEvD;Q9g6A%wBDDN|bJllsp
JmB*ol6PTVKW!HFx4Nhg(%?gt>`iyx^z?{}Wv=RdKj5!?*cYL=3Xcg=u~d3-(L4(v8X@sWE{H=h!1m8z*q!f``q_apGrc+2?M8k?wCoG?SA@9by{SV!sRCK^
)Bs=9XuIKR+vQKhjGGXj6&unCtS#nu5ez`mUI}h-;oVrS599L%m<T{A@)FL4u}`&5%Z?KoyN0TwGRff|{i;$Sd3W>rKg^P2AxNe@RHSZgx0^Ow5<OBMKyJXd
YmzxfKJ{qMMy8rc=W!rmU$dRa&LqxpDfNaNE2<v;o~^1H9N96+MWmYJdp>60lAvWHRO(wvKsPND6cbiD8HMDs%UM7|Vjy(`Qs2NG{>T()@mrF2rS!NQH+1Qt
atf36P!9Q*-^@NRQBp;`OkBJ5S$yWMzbGF5%v5nt%v9xRVxh+WbSf5SjOav-I)T_w16V|HyCxHI<NDBe^N>RbIw1J7N`6vg+0aIyKIG$5q4Z0w^xgjc)Np0A
UQxh4hZh};?;2JXKuP4G81=)EKo_O{q%5F5PjYpt4}!NrAy%uh$dikLeX7Tpu{ohe!X?z$DC5-Ql(lqwev4$|wxCow#5eeZru*xVBEtgUi|=@Zopi>O)xe)=
3|ex@YG1m}5&x4cdjXy}{q42a!$umvrufkJTC27q27i>U2pqU>PEF5&Q~c7QQn0hjxJjE6L^Mg23^9Y>H2V~wB0}VOQh<Xx68-$J&&k~qk=)kc(&RAqU?$cu
j^8WrZ?y;S#B|24O@obZa#LL%k=Eoxw6ie=GX6)~L6l4mJZpH}_h!rYk>n(#V864a4y@7YCQAtVrcRcvdVZ{JiDQ#Nj{3AF?pVlu6}RDuEH=8N>{m+IOD-0E
pszTxYRW`KD!cTH0Vm(uN_Ux~3xsG@t0N=BpojUMuMj%}v6O2aL|Em(wceM&{jC=>k+yU|nV+(7e|^k7nM0D6A(R<u44$$0S_0<ce!2d+46r(!%U`xf{UECq
>LI@d0QJ(2rB%{SMng>imJ|>G^%(dtoDpJSuw)YjG=}V-tZrmVX%uRHW!f0cXb(<V+rf?pM!(=*XN~-A!-B@XrMDF3E=B3@RsK5y4s}qiF6Gkz0Pr7G`|arp
DbSoa*6$Plw!5%ljzC+ZSc(ZF5nKGi2$GLanYYCHVuVae-SotDP?BK`^`dQhg)RUCLO0kMyL>@?Mx_B4hox>F>5qJ*_!?b5_%aBugcc&Vd~i3la%s?%4mnWV
@8$l2XG&g`S~wEM3e@~kz%zPuZ^+OieOSq$AZ{K)pDv5x0#l-v2H<Ze_Ca8Sq<Z@46MyfS_B%Czeik`bW04@iD=)=SgtPnVQS1FGcng5zq{4*LW7b#WiY9+@
REtKg^z&}+-PcP%jSsYTB&$guDwJo6bSL+sOlS@Yg*9e&dI(JXCHi!8KI9^nFN`M*u`WHbQwkUmYp5L`7&7*N<@}wc^JAB}B-USr2!{Tem4Mz;Hao1$<+_#0
@Rvp1E3ZOEE+vm~Z^V4hQli6Jrj-0|U+&#vN=zBh$eJEj+%Xy=5UCUTY&$#8eg47nPvcqnsaY}zvHUfR3FX^J?L^5JMIq_koj_F^S;u)n!M1c2J!W&P<MOy=
@^_5!dWSPjEm1rDYeDIOHPc<TDg2fAj;($u<+kyay0VKeR1OP)q3T=Ks!hB@_A+%$M7eHZN@(^T6(E8g-N8*oUH$EQ7FIg~iQ&q>WEfal<!3Z6*EY$Z#go$(
pPJ&32@`MwxQH?&eC~VRbU^uYrII9f9;{-t_S#RTGCvgkb#Qzk7o>ktay%3B<oGbJOix~57T4czsih8dZh2@hTli?Wxn7URlg4sDZRrP6+O*idY5H^nqSa~D
w(&(f_%@|f#xt3fVtz0A;@WqPQ#83PCNNNkhkscYB&-g@{23CI^H;@2|4>DIQRj5>)9&~Q>r`h_gWZ0(4F=fpvJS*V`p~N#x($)giMG})C`tN%EvMfw-?zP(
H&J{NQioVyT0xYEXccdlc-x6t$LIj6WaoLh;3!X+H5=cvYT4L=qh-}}XR@lPNsA{K;@Lm#2znlcJ9EIwYB7$hYRuSlIp%nL{de7KuyYNSSvTWJ%uY9jUdP?+
mGIK3!fAJa?Zrl4J3MKjJ%U_a#V&gd9%_zR#BFcVf>*%Tp2+pOwto-L+|ZNKx^^2XNxV_MydHr7f46zz-HBypgyx;~LkMU1uQHg7&iD<TXo%GPzULo-ODac^
(1p8bQ(ADW+&K$T|K;=TI^?T{<qT6pr3h*mvUF8by^%Y2mkRsWH7A;&FUFRpUj9k?i)^@U)h&-9CEej+U>M@t!-Kf0VL;`!rbtIv;`L(oVnlD`SXg^sTwNKk
X<JN`7*F1QT_oYSKI&JA+7%6DnSK5k+>SjFm;Am2%eOW!YLEiR2BGy%o+Q?)u28YC2Xj6R)G*?(0$fE8Ep~o8B2GlLZ8_bgEKQd@yc=u6$$oH@3(3Z*B#|Or
sZ&ZE!T2N8OS~Sa^Y0*nVB&H|l$$nU>p(xpeB|-iRDMPIr4k<MTr!yL4p8LBy-}-Iv$kWDKgWd21F#f(7j-w=IxttJU)j@ujr0xmJtM7nT#j-8{T3o0Z3hME
Up;bQ<VXqkXx^(?0q^I1(^R*OKxx^c-C7a$o3YlLo7*FFqn+}Oc{c~)L6L;J)Sb}B7+A@>E=C?)4v5i;YDp#(m?Hy|E&|?8I{7tkl@c=7em6kHCBB;|Q}hr<
i04R)R5Y8JHx=3`2_-BT(>vABas~Tmt?(55J{Cs{^@vJAu@{-!Q$Z#S;)1KSB(#-UQMU)vimTdr<B%H2AEusW2k^3o2hsBSS2i{SS5Id>%Z~0(>p}vM4am{Z
cqrIGu7bjUGHi9grY&rNN@buK=!1U{{1IY{;c91%$$9_}OW)jB^OLGWGY>yfet@+w=*cTcE7E(7iO~89qR#$^b~|KzPn!9$$kfQ`ygpR!5*-iYP|%?>Qtwn#
)i8oC0H0Ia^A(8grHD_G$u;+o2uyX^-t&U2Fp{puXFzzPTAYB{;^c)(Q67tC@+rE8|Js}vtakFxh6Qz|iN%i$MkB4R_{b2p*{>}Q<<b<)V~8mRI7$-ioD%Tg
&vlC`?1q-NBuI2w^dZPmUZ;MF-xv#_LaM1=Au>rBV<_3=3PKKK@RyruJblj_Tl`z9ym+o%sOQB=LgSKeyZY*&4F7Ykql~2Zuhn6_8K94l<m*?k>XP*PtiBkS
9R#ij%BK7*qlNH^N=xIR)t)9K+Xs<uM05C_qK)uE;Mg9r$wZra{|q;u4v@KS;F1M;B@0?@YtD&J`r@&pV3>#H5<F^cp7}c#?}Tk^z<V#$rDm(LAE=mCz+z>C
TKvV>-MTl(jbEeAn8H+)-s3&h2Q2~_YUy(=c|=%ZEw?}8UVd-q?Hdl9LFPU<h$4FPZc5!hh%0Kqa|2l5AyVDf;K*ebXb7a;Y|(%zWRYE593Jyg&-Ac1iQM4N
t`5cDF0*4#J#u>#EJ9ozIgWQeD&yXiCy#Hs6>TA<Xi4`Nv9yOSeZ`IQ?xms<T`JRqFvVjk_r-R^edvT#(U%FS@Uw+HGPZ>cA$`QcQV_;)yPlSiu2zLi1eLUs
YU2j`CWxQ+)iCv73UvJ%UAOiybW=M}#<1QF;i(vDulnfTxw=4}RGE*L10>j?FRUFJk*p_EU51ky74ojtOK%MaY6dQMoV#xuF3ox@XLMx&Je-oNmf?kGyZW%g
ZCD<G8%WxRDRSrU29Cy!uC~}bzPz~XjE1jhobeo#WO(`nt~8m951thA&dNMhq=64X%$j)AC=&3{rujNjUD=1qOX+o?4J}zrP}}J3eL>f;4nAliegIt=vPCMg
(Pz#n6%TGfMB&P-0OrY;RAz?jPC&{e-+i1HkW+<4o;R>^qeGceuVQ2h6muKsPCW`JO=6Yvsz>G?#ZZA^@rYCB|IhTBxGXomgl7BF{~zcdtfgRd=$oP-rEqP2
K7hRW$A0`HdRBgu9o0jFuEM7nRfr0@#!u|6iXjN7@h6|v&>5GVuqm_lo#JUym}~#`uaYN<8ROxu=X!!+)`WBw>jhl=OaLnEP1(AWiS=cFmoCF{;}>{bB)Hk?
8VmB)b+WBCcDH6?9$`}q)K*@%Sws_y70hUY&i1gQBTOZsT72~RhiQ_O7nuz2Pc$j%SLS4+zV~62E7VjOtf87s86PhC&oTgBX&=fM7TXR2WRv}2tK;%cgC+vx
aBwpGR*u^4Hz9H?+o~@BFeyq#7kk-v00Hc`0pRxq5bymuvBYQl0ssI200dcD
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
