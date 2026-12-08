#!/usr/bin/env python
"""sigbench_20261202: ICE+GL scores for bench candidates (shard f1b, CPU).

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
SHARD = 'f1b'
BUDGET_S = float(36000)
THREADS = int(2)
N_ROWS = int(7903)
INSTR = ['timsTOF', 'Orbitrap', 'QTOF', 'IT', 'QQQ', 'other']
WORK = '/kaggle/working'
SUMMARY = dict(shard=SHARD, budget_s=BUDGET_S, threads=THREADS, n_rows=N_ROWS)


def log(*a):
    print(f'[{time.time() - T0:8.1f}s]', *a, flush=True)


def save_summary():
    SUMMARY['seconds'] = round(time.time() - T0, 1)
    json.dump(SUMMARY, open(f'{WORK}/summary.json', 'w'), indent=1, default=str)


ROWS_B85 = '''
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;^gPIJzW4Y0lXSuSp+}?(7uM^m=+4JP!7u9MzG{SMAWxaaTu`HteoU>jI;lA#IlNihhTVoqMx!TG@z?oZ4cHy-ZAGU
g)r&(!2V?|K9($%S&Log!=gK`FuHx}M>3?%BtUSlAdS%O0Mj8$BJS*AeWb@V8S|P<`R!F@&56;ZQMrpJ*zA9@^WX$4w$DqNK-7KPs}fM#s6@EbO~r+y7b>lD
7vC!n!=d@MwB4U(tYqFs?a@bH;O<OB#t{`ZL!W_qhSp*iWwZpGaX4>&GY8(jd+$50Bn2s5v&aStY-F<*sO~QYMgx|r$F*X>`K}_)U*79&#=DpO#BfSpYc-yn
Pef*pn^1hO8P1cv*R>cd@{QHlaJAM@AI3|6)>SP}o_1pv*!YJh(Yv}cuCED74lyXvq}O^C?lLrUCwN&pX42Na$v-FEM(XImV9Yb3tm9*28>UD+KUlovMEuH_
+;39rlFAT_w}}~Uw3Gf|Pv+WG799`e^wwoBM4h|w)mm?M2sLC?3o%!ezrA+2v(X!9zn$|`QwVGuV!_EiP99ArVeh>zYc*WVX_zn3(GGgmZZSBe(ZSU?Zan#R
?1irruYwU+LX#h|@;D{@Qi9HY$sf4({x5guQczxR6Z6RN+c%cAQmdJZUu*(D1J2B=o2JHXF@4gS9zRCvFxLydY;Ontk+C`S+Kw1v<<m8<uYH#nj<LG+_qNxM
kBJF|Me6b90<a|Z=g6k;b8tctr>%z*C>FBC01vzDAHq0(3$*ncTC|!+1b)))l2Errk>p7Q*{3>hR)Y}7C<OvC@GB259mvzpyM;sw4IQ<=eF@SCEtGpiZt@YQ
RaWG(C<-F`WT>&WJf2IQc>qUr;qdDN{a<p?;NQXI8gLH~ce}YlojUG|NV2x;vtF!}3I6bOx<<NO?{Bk~P9<?cL%fRJ*=fi-)ZCGMl|I_uwDTur1L%^qPjx%B
K7&a>7^k;LP>bjQYTLMi7I#-c6evYWdGDxMflHSFRlMN5p@7`Y$?XP#T9#AUy{<T;2eGLc)8V~a6ZJ*P8R82gb7KROr$p1O;3K#qLzGiPb%`s>p2C|C<vWT_
w@Zqg6egkEcvRpqsJJ>7F~hCx!LjOV>h0Q+cdzATUd3=<Cu7q6eMk{v3y*}aHg>k(9p)XgsuJG`Sh}V3;LY%hCXc(02}-WLaDC#7YLW~1xOy9)C9U<*ZwSC1
3+v)H*{6{DFNnjNBLCp(zYZ7zCF}*Cg6L%`35X8$)Z=k5AjM_0{<A_S8SQn|nk0qc-c&srY>Rp~AWj`FV1Q-mHIA=Svw@R43#IKs>FL?&IddWo3OEYBpa$@g
yMOkwRhj{qZSn|7%XlgT@kz?QbL_U-zaA!Q7siMUE)7nRiu$`bCBs=H6L(?yq%YrqSxHO0htV&TPC!pv3MoXwC4(BB0@W}8p;`B-Brts6HCLvZ1EO{1{SLpQ
4mYG1AN2a*#f#;9x4CF~J}!fj$;%j1{QfkV9rK}e7IZ^Xs8nd5kmlPCI^R_X-5?Y1$Td)Lw0$_XFqpI7b?1y-USW@HL2N{Zmpc$B`UcyIct#&$L{d?uS*Nsc
kp!kwDZCOA4)_81Q?Y|Hr;oasekl8f-}6cSro%LVaYOk4`FH4n0mzgPsYn~e(kgnPq2iB%Ot8*@<;{^YF%g90eZI43h}@=4OzKrDkKJ<T0ql==c(N{Mx2_qC
Su>4`6G4+j!#TtpYf&y`ss~(}XdQ;-sF;V?A#QvTIUb2MVm5rt_j)9JSkWsk4r#Tg8sElp?kZ3Y9>e{T&;Fz?L)ue$nP&3dyD2BJY?`!gH#aG}P!(gXdY@4P
J<!_rfn{}hT51Tt%yvi%RJ2hi8MtU)kd*^-iHCP;$aOAT`-?y!TQS7^fP2_qhJ8_4v9M)yPzhN+k6|){3B)ZN&C?aNBQ9)MqLB(|p((1A`bsNc{E=|%3VWW&
IM>jh+N)y`v7VB`_wIIJQ%|gQ%!m66;oinj;&sO!%yNP|cIAWEHM<DM9$(679^vjyWaCZCSLJ#MW<mhM9r9Nf5Z1}VtBZyA5YCq>1c${l6*BhUz-C=?CzirR
rX5n)8|9s&eehjaYMu!*OxSRQ5tuNvJ;w%1TQ?!?ae_D)S{#kzE{l(=w)sDRvoRhyR75BKDzUIuFk*2phT6wRCMq%NV}rd)k(4M;wi$Pt%p5K~!z*Z@Mx%Y$
f^&=|i!Dm3?eH^B6#LdZfE3}U67LByvAGRrE*?g#EpM+tm>=#drno^e_YO|S8b(qHu?*DYTRE1TOs4F>W0wm}<GG+0dyB;bt!VtMgB3EH)QSlb4~&Bralf=0
K$4e)x5r=4GfOG-ebM+R_Xba=u`@I81m!0U-q2ov0Ynu}t5(4NNXIhTiS8E=Ls-KTzQyxDuElSYNE_dkLlcO)+`^*g`0|wra>9QyNvM-APzGG5x=Z+zJZXm^
dSAADqqq@uYil8V8~oF1|3otal{uUHU9oKttO6F-Y|r+xZg#}$90D!n9c;xoiwo5=P64o<=1p9@!vA|2=MO+x!Hk_vs2B+3Uewq_GNh7;h{mBxD7%PbOWhen
y;fA!#AYN#z5utIy7!VhmQ}6&K%S(%2X>sm^U^ot##P>8>oT(GShd%_eUT+8Gth|K@YN0IL1P_JDXMGGH$H^}3vfXn<>FLtc0<t;`mT_H&J4UUIlzm#lQv;x
U9StNx){iXao#CD*JW8kE-|dnk5UT=Rg=G)Y~me-^S^z{!*xE4_x;L}uy!0b;&FT?6OK2(v|3Ud-z}tS5f_cC-)CK8NgVO+ce!cDvC5DfA@kwLwu-Oyu5mB;
9;<d4)*fICWJX02v`;gw7Ijfoo4AfwtXwdY2c{EeIV$L(tS@vt`SG&wz#mt8>u<Wv^zzeb>NV%QTY1R)K(4J`-=|yaNed11RP!B<S-LTcTp<579+#`|&9UMQ
{#mFEdo3gZpxmKhb1H6(@FOz#>J5&O>3NLbyf4F-90>%2)1sk08xCRXOd+P3v6TjQJ~?xx>H|j1`>nq{`96MJxEL8ofGcmckin(uH<Kbr>n}Kk%5JNC?=wHU
)UV}Ux6+X`1O<<rs%gh9@VV}_R&bfV-t5Lw$ajTNz-8ao+UZLD)d@qnQO{fa$Jhj?MgwTlhnU*!^4$Di(_;d1`ump$wg#_Bm;ZuyB(Pno2m7STVp!<3xnn^L
g5-^7H)WYT<`&0jk~2V~OXfvJ`?tT4Q|d0e1a*6uK2BAcn2S2Pr9%b2^h`6Ddr+4wr#4j74h9kz52M#py`L(uhAVRZOT0Vg@WlZ8e86{lXgn9?pyPPvL)s+w
Kn*vyZ*^eWoNIZ@W%ot<3??@^`}@;^IFMizF}g9=hII$?GHpkvvAWHBXGIaLLZyO#$!CuZ@L!<4>x#g+|C3YB+n1<DPXZ6AuN%|L4JSO*c|%>0kV~%MR#+QB
wa19gy$W<3hyPQC0F0xE^9J$VZZ?&+Zgz&g{$}u&`x-u7Q=6jPjLA)Y($L*Zo(a@gjY*4y?}zH;ic<h*Gq_(!{@JA7t<ASKQ)MsGiH-B+#0P3i)YR>R#sC|~
qu*Lb)xEWmB8eE+z%2AcY}{DRI(@92D3h?El`?dz1ko7e$ute{h#?S69h+jMTrNhCX=MWho#@)FI0k>;sX`c;PH>*sTBVB2U17K$5kQj@w`o=cDQ)*LcWxki
3!$j#Wga?h)WJwhaz&`Kn4VxZC7P8tk^v!j@=)rJiAiWAdeG+7|7z3_xX`1M#oJPK^K!%3!@^?wZ~MrK0?l~aDB-4c8-P9vv8H~(AH2JP^O1_A)dEE`r<6!J
J8`ifdmHOMAFv1D=ehp+T7T6s=?lSwr6FNI;#*vDQIzH<hAAqv!1szCde~&ze<AfC9Lz11K`L9mRda#TdEMcg=vIQSC|!nd($8h{B;>g_iXk@V=!7VV+O8^o
e_7%!uw>O>XrGifupZ7nL>D><W+G;FMXIrlX0qEa9u?w~tX-hG6x1%c_sd;}MU+3_aTp(s>dOu#R_5rK@^zSG*7GwiOBdWcbt}tKYcU$X`&aYDux>`2ysxg(
ehJ*pOXhN%n8#;C^}8}kc<oRF%tYAg;IM6#dkZ_+#R(R_*Q26BAQngTx`~rs5BU0-q!IYm$%L|E?AvXF!S|t98G&0)_anffn~5l+JdeOBRjhEmT=(M-%Dt(F
=;M7s9+V!RFjO(0ahVU9a*|%kNUW}yiAAYND4@-Mu*M9Sa^LDo1vE7)Qk$D!Vo#<@{&(*aX2EJ9h9H!Cqa+dktr{A?9-ia>?d=PSo>I@?*O^T@hNQv_dl{pU
g@#^S>Q)^2)gDK)zX!?aqXFyq6?I_s54wtu(qfe>tyQl}>YIJCcuY$8?Ek~Bs-C+BWkLCod9qyC+zfKcN&<dF(X$sV0w?-zNszc_Q$SuWw#eDzv)$}z65hG;
MipX=Q6i9hxdx0Vc?SK64s1TJ9c)T0XLO{J%CguC*A0cUDj0!2>V-iZ=M;mP4>V7w+DIE(n|Q#@`1@3x9b41wf-e4kO0;sm{5QlX3b!VQ>bO`|N=4jxUhg3)
`jY}$9<9dGlm)SZiSh)<m6$YHNbKG@L0N5=IKzsaFJ(b%Zd$_x)7WF)%dX&DsW~Roj<)vGv3blPK-aM<5555l`;rF7JHU2vJ#z5s7WXmE4Rk8cNK@2x)pRqU
{0gUVEb6iPG{I86Z)Q1XHOi6o>^s}#y2I+DzD<!D4uR_opXaN^n?-+^0RL}s1CM42v5#!9m*}g|*OpCna0AciWAm45wk&}w{RD@GRDeNZD1iH5Xe14Y3qs6p
_`d#L8&!x)#4CxCcWMn}^{_LS`iDKW?sLy)n7-~>Li(<SG9(OWG;_7zn(g2k&`|GW4kFOfDi@ekqxmNS3g#6JS0}uQZRqhb9y;phu<s5Ocaf=}%a4j)^u0Ol
b5aS(?8E3Q;(zb|e+~60nPg)Vzqm|F7vp}-G|akO@aPjZ7#E;L*$GW@yAlqzQj3*{x8ooL)V*48^|RT*N9q3_)v3jc6tX<{y(TI%L5$UeAf~}^z3Pl7lim*}
i-5E!%BM;R+4Z%Ji{iQx?zT<hTw$b~x$2=Y90%@_RR+9EkZ!Z|Q&U>{6m3hGvA?Lx!Fo8Tv{KPsjnN>KCmw^EKg<>se3d=+kT&oYduAq5_N^?=;c@0_3_mwE
YH`R7t2G}Z=Ma9Ykv*{@4@0E38GZQ@_Sr+R=1~m|9V~XP5aWcYb~L4MB7~u$XUF9ey5uDMOuRpCyca;wX@M2Ii<8)%wuFIj-H8yC32<)(u{U1%^a#0!&XGYv
_Mxc#$65Fqo;nG^Iw$aW2));P6qfuoq*lor<#ndzpR79{S=dA>bF3An>9PZs*g?2*-(APD6u+cVK+q(2CAy$vF{dT&RShZ#iJzA#a!r7Sxt25+2U<ay?`9dR
z%oo$J^N_Ph*5Ua|C`!@AphcUoP;&^U;kG%f1CJOc1m&7uYJEEST~9Eq%i-8*HI*$lOLkCLNrw=4A*0ax$ga=5Fnh6VmLCo6;d)leYbd>l@F+YH9Htr7!~G}
7!|!C@B^KkR%n_%kqAgCqxJ!-Ujg%S%EeSBW|T=$7lr>H23~8rc=-YV%beNZKwl*uG>TT+QjXFyKiC(3!q#?m?uXZNSdBAa?qNEj_hVU4Lbd!bM4*e1_ILTn
A^De6s)Y~MkuU-r^r&fWb-JqvKM%s)%3?sssYp)GPr!|;r;h5rZ_kmX@dlmMa4De9%YCPp|C6NrUGtXFcf)FvJ>Ff2u>Uzyz$rHz2i*~#_^M1Xd(HTjWEZ#Q
G`RaNzz{63k0dqfZY)8Nt10qa&cU*ql2Xe1I@{Jd#k-$I2M|jY^>>*&BgD*+Sy5P3m^HXex*ersebv#%hDI3tW{c?|m7qWvzO7dDwfq{b;jD{yY4yPh`%<9D
a9`_a&jjleUDKzVWY&5NAyKWxU{3>~{Tnk){;TPI!#&}+evseHhF<%Y>1VVX@@j58+$b!7EC=%LO$ZEUE?;MQ{cMjN>5Y6(siDtm{?lz=CH7HhcY<)N>0E{6
`y^e1br(MEwI}S&iY$~!Xi)vjR>I*tY>ODM<I=vWA^iw77^E?w(zy0VWUIMHQoV+%x9~^i)L`1S<1H`HsI&#95s1cG>J0b%{=Ok=_jh=9H?|wVN7+X?fQIe*
BiJvBG$mniQf2YXXH+!zT4xqUJ|C@btUR^vDZtvl-$m|xik0r}E+A8@v6s^Q7`Rjrm2$Mvd5JEhG5;71)PA(|(V@cmxcG;Hr84};ZNr~q4hl*M>p_>PQ#hmD
alQnqr(e8bR+!hyZ+*>m5oZ4-homCQh<QliFmesORNeI2&Zn{pu9<-NSXHx~_{w#;YM+}Mso^;<M<79+%Ec^sx^%c+H1yH0wXi2ve;-mB$tvSetHwZ0h-$+S
(-BZus;rHD9=IR<S!m)>oUe~z%;-dPVJ7|KqEyrKVeX8(UNj=hr>{}&34kzZnM%=gZHZEj0I=`^;(KtE6V9cZ65Pz??WA>Z^?|w9-Ydu$p%>NlDn_kv*mqui
mSz_T3&SI;L+*&?DPwGx$B=!h6>nmEb}SwlO!O%epMKNImnWImv#nMlqGwyU!T&yV@z1{E<NA1S>az%jC-`Y_)YZz`gGa3xUWrAh%noh#N#@_7q=FtO;~<3J
hv6)JL%~m@GdGWCrVfD!=egpbS-Ls-KvKMx7(TE12){=YG2W-~MAPUuZ<YJF_5_1|+fOzQ_yX)&2BFO<Z!ePfwBX(2;>Gk+{3}PPD!!O|sU6D7|5D6<=&CPM
N@D34vo)Q4g2~`o-f3a!%lhhQkVFuOl9K*=qX(=JZ{h#=13?9K`f~lKYPSa7S`Lq<h4)+TAd_2GZNsm;a+Vix6udG6+(w=bU$Vbrr|`zobVtyBD6C4{1bTmQ
9cI>nwYoF?Hxl7X)-m-yq>RUx=s4;7C$c+bnvQjDnER9RvW4Hap2?r8s;Efuyf$+Wn{i>G9q+xNh@ON`%hl41K{YUQHCL9CHl2J*8%T>-(~mk0<g`%2uF`(A
En}L@Xa{`BoYQpEwVQ?e4{e<A^80kFvCMC`!`(s|h{QS$>_JG0yW7^D^!lXcG9j&2;-pC!*<>eM>k}0m{?b$1fEYXNeQ2a5dE$N|tc|A18$`AoP(--CW8bZ(
Gjs%;wd%W(sPprIZ0m88i^DU@1l^1obM2w6C*Z1jH*h_6Y8@&bpGyDHfFjn|_~xf8S{HcpOuc(;?jsgcy(Ycs@ymZ0Vb<hnRQvYr(}LopylVf)C77pU&4IAM
E3MBYHBJ`IMJ7HNlJ7gxN+I*`gr1plORVZ@NUq-~t-O>EpjiePu@V}pgp&;4HBsi9{+VnFeQWjzk17NivWE|`&}4p)Yg?*)4=l7+t%^{z;Csh-kj-;-fVU8O
P*s3@r%4txFbBYtd_OLV%}C-is<kRjfxutR?4VC4DEmu-6ZOwAlbDSUgs`{IN$ihoDL&4sbE(`#5^@nWY}G;t?VZ-(4~%O~n!W2({l|^~S+l>-ynU>tCn^sR
wytvVTV(r^wqPBpSmcq>puQ)NM|~z~Lq|lM-b8_JCR$tw|05DxKA#dPygt|VFFRaT@+-lE9e8Z@>}%yL8g;B<RUK`21$c!1bBns1M#alQtUjPX;$3S?kJ<N3
7KajCZV7F!KD?KfQBF%!PIuVDL_A*dVU$N_Ak2-skaerWmgcBs9~&9PbUvlXD_4|O38)|!!0O#iR1d>c=W|v$x>RwSy!OT46rN%aj#Vv!X_mv?DZtsjx2!1C
dCLD_r3PCE*{<sXqV9++m@!&{@?%d>Ri2C+RA(6C@tA^p%~n8$f`d;_*}Je!=`haoP+4e>J`+PBm+Kzng2+e*08{&BH4u&vJl2319>4B!X}2Yra@{^T(aK0W
mk$arFxdqsP9_+rVnyNCGOUt(DPDl7yw;o*LKIvXE|IH$vroV!NQ6Z^6;{>b1?>n|__>UI|7aw-$sM9>x{ED=!6vor(1J4p9%@k%DR|Vq9~VnX10nm#$V-@w
$F@O>oqd@wHb_0^>UB(bS^j28cgt@?G+(pQj}AY_OhqHbdinYv@1(Jx!z_~lW)nPcQz3Km5C3!5HvcwcJn}9CN#VBFq{`&sjWDP`j%d7e0W4m(buJ2P$L&uN
eE_OeoaQ?Uw*Pzqg>@2RiKwjdvlqAObzkDnd3E#Mxccjru08PWgH&J4ZyOKvQsyw*CUP8RSZZ>lwS3f*ZW=~8{HSao_ryM2^y$mv&fU6#$&8CLrmhpj=b1`M
(mW$rz3)`QYnEKoBEm>+H$k&|E`ixa|LFCg?o$1>5tX<#!Rw*1lD5|z&4gWF!rU|0@lX|4+T<IxqBSO4go-Zu(H4jn<V{GHUmUEGWz^6PJ|UbWNe!uTo9l_R
Iav`&S7cUijYeD->JTTSq6E&<RrbqH9P6T!4EU0DR4cBL#}t?TJ#f3kn@P3eVfRO;*zjImD*;u?F~Wq1)D%1!GzkQqaE3C`h~6veaPOCIXaThtq)R*XKV2c1
=(_Ddr2;A7O<`FayLRltm~N~Y6Agm7<_3m8{{ur>D2L2mYo~y#CYFyu393?Y5*tUCfH~PDMe&x^=J3SBRr*wBP7wFr&2?R_3Y7x^z@2Iu$P5#l0urt+`k~B`
xgV&xk3{TlPE^$U#?)KP;y<8RJC0sixCa$r7(Wa_5v2Cah+=>DKkowBd-(Lo42~qly*QmhV1u{^6HS0Uqe@#s$cOPyvEDkyPrx_6zrgdW$^!Ut`(K3b)0k2t
KqBMmVyjdl5TiMW#^&9s4;UEDS9WXp<b7HhQAAk?`o5TqR)5Xi9vn7=ZrBVsUd{}Iyb1tDA{=$px^%y9a<Yte`Lwueg;h89myIQ45SbH=nZR0`0aGp}Fs}Y4
mjJ$5Y!IL)&_YGiX$=HBZNjG`xA=3$+b%4uVi8`)w}cN@R<;FmVeSrsnN_tM;7#KIW%S5c0=&8Px;qFcOvS%AUR(^xBl4v*Ayw;F`|I6++lcg;YqSs^3nFTr
K+71LWNWAeV$P-nPmQf*Mi##Yb8Qm|gn6nFMV|HWmISBovW*z$5I?F%<$J8`5gV(`3Oo_bnN7Xmn?$IV-Nw&5hehfSSRr>=)<1~#iXUa)y%$=;OCF<?_^GRu
UnQsej56pr6as*#;5#UbkhRD7Ik{<mFjocCkzefew9<$8cx@}(RoSi;ZYL6ab4jOHal7(|Gcy=MY+PQks>wA75uUUHCtzW3iX>l*c6_aoUjU+E)T4ws&H06o
=jLQ29rbadDiJY@BTEdGL=QUm%EVIdrijs8Y10NXTm`6=h!KN$uyBrbQG4gm-riMme?8MR-M~ZERmAg;ylqU@=Sqsz@GT&@irwh7E<pOV=sOQWF8V79O(`Q)
ex{f{lemQO8BkCj^7T}Qum%J`#eU+pSd<(Wf<*b%THh}SX!&3BF*f&<J!Qn)=maZ4IcTu)n5GgYNCfp541Cn!Vz>P_w^N&risR<`N?9rlAzRbdjO*a!m~tkR
;AD>oybWNsihnH$3Dd;)<m&IR|9g8o*_|!C{i$zJug6)#PrXbg$huPspaORCi|TxWw9uOuDdcEehsy9rNb2jiqR{CRR(j90d8y0SeM?WQRu9kKAtco6N<aH6
970(<I~s4+FAWeh4jnk<U*H1b)ool9JHm<O9>h)KdBV6@?O~zNnd0rV`e^P&#q!Y#1+1!h!B>Dmf<23Hb#c6>!`}P|sP462v{Ut=yFeDxSlf$sN)8&IPX71#
?K86fcF>`uDy2(Dxl&LGVs$B~4vmYmmD~hAaKrj(lM0~1n7EL?Z}Cr$ueMLL$O{i_iIFQ$tv2hCl;iv7L13mKf4Y*mz1F))Dok`WnJMtxCem5szqGr+#M(@9
ZKd~VCif?(x#@5bVd-=07Lq#J*qge-F$w(LO+i#&kd=Dzv$JEt{lTS%w20yPz>yu484|+rg|5I)smVPx39hYHKeu|AxlcntZwh9Vdm2bz^0Qr8v+)s)sFId?
L4Z!h-0P)7JF62#W2Fi0lp~`+mxy4DMvHv0&~5R+yyW*ubAFKXS|dYpL4;5)!L)=<`ek?3<B?#M00Y(0PwS{rrbe+{^}jqczeD3qbHDseHflIYg%(W19d$*3
eOVo#dZ89K3TQ_|B#qE1Exbbd3;ejQQ+P83Jqjt4Li^#7$nM%yOt3@ymBGh23xHyH=mu|1YNM@<b#Z_6{Ug0HBp<<9oUnY8LEzgUjzSH-C8xN8yH2F$*=}dg
(H!f-P(z2=Swxob$=x_z+_GbF0XCFq)0y<O!-y~7QM9I8&&HeniWZI6Z9d4m!6-Gk4~KbO1h;_j-M>p?3YxF7nrtg972f`3m?mOicx1u0!g0O^HhO5%{^pns
AYcHr%dsClQ|2^+`GYH>?61Q_NhgDrQ4lkliun%F!8btB1;qg70<DX<@>rAw+Og)1lW@+xQwuR;={@m3L=~TO<__AHgT<pDS1r^X**R%am4s0$X>#qwBD@-2
xRke>l1i;U2MC2vFwm?2tJ=kFy)hhn{Of4t)>72tm`_yXij@E=rmbO_K*tXeMn7P35Dg{o6$m|~8?mSp%}&>Hnn{Q`yk&dG<vjX|!eI2yU^jE@*vxHiosSi<
)QYQ2;mc2Or-r)-EE7_7LA!n}^}VBTH;>ViBuf21AlwJG5^1-)p0<=rNp@QJmxp7QChg&A{&r;)>lVXRtdi|v0h?Ex;pI0&AhpR-&0eC__!-;pcZxy09sQOA
_z|H~=_ZO&E*?e!jPO`qpSQI^z4SY>0-J9OzK5R**`22?kgIGDWcF27ayrGcAoc~Gi(2J_kW<Ro_rKi55$*yWQ{huUiNZ=^S12->nWDEDfwlJ^CQ~%ay=}$i
;^5#z#OhU^6@t7TW~2><#|CTIi8Q0w=HMT$=6EVY@i8yqTaUqfEm-|?2vmWm6=L;IyrX&8P;Sq%Im?FlY9Cy2zv;-=$=TI?JX-4kt|_@_$;qgAhY}yP{VkNA
8BR*vZLwzCxk)G|MqNJ<L79dF14|=H!#Rn69o%eYc$R}H1mZab{fXC+7|Gce#C;k;!CXK(!5lMJ=&Rj>Q%s=X*w)PD8~%8#l&du|hAv2BeczpQcZpWOf0Xh1
NwBU}L7#o4-MM`qUO?$bru;iDQ9uVdAJh(!)&OSCFQpskDz51cl3sU4Mx9=q%J!phm&5q;91&X6^DmQBO;Ll?7e#h^dN`D~Q#Fw)UJk00Mb-9r|NPN5SW2#g
bfS#04mQO2%QdI0^L-0vNh<tmTI|AxEZ8(cnBE%=m=K{&6b&w&Uf+8f-P5uK=LaH4X>gMA`zfJ#XNtgAt`QYJp$eQuh{#Y+P=K1oit|uwlwr2`l9G#yo7F+q
1i=&i%zB|$vm{Y{8>apZ;#^TP&X5b+WGRku^B!|zqyC17bFFeGJHF(X{PXv0+8MHGLnn;H%Ny%n0fqr`87tCe!77$!9E-TdEuniB;=gvkuGxD^-!eeuH&+r9
x4hh_xWNmIzDB=-kG~^V+k-ioHUCx64w9{G@e5IhlPw=EyhbT&te%4CaBm`738fUUbCMjeI?=~8iaLWsYzOYf_vRb|^315qRq$u#Vq)!Van(9>n8bOJ8ei~t
%lD{cGr0F_%a>jdIh%$)(sg4g=I5-5?DeJo(Ho6ZnyR59tRoQ%$~^)14@pLp62-6~G=w-l=@joXf_6S~*UpbkvQwN<{@Rl0R}3m)1Ergp$K=O<R&c(7d7#L}
inN<1Va@vP!P3{-7f^Ln9`!&W-VO5*pLrgst!Ki)2;H&N4Dx<E9kS!|w|!nJj7GJ9@*jFfB?x4d@?`ryh&#l2=R<t(a(=(uDTcj8<eTXjeA3Ca*DLHzUN%M0
?!k3XVw>779dEgv%+Pe|_Ov>sQY_cFBqNKDs01X;jR(35?kisujflyajl{jfvkBX!kbJ=k<@M$q3H50Mc^B~B(fWwEh`rNXNk#=b+-dz&5cmp`6if;~Cb%t{
rlelX#Bdp$;5*?@p>eKrecSNV`W8M!#=JBJ0MMt4iSfk*q1r3p_AR|T*z`P4rw~%Q^2V`BQU4A8hcT$$brYLM63ejK2t-`JL~wng34}LT$PJ|(8B{2%I+>t~
VEWT;xz`oU+L3nb-O?^R=-p=rp!l?}*?_^$K$^w&JtBdQ*`I`8(#7+|`vK_%G0>)yaWybLU*U<LVFf}h<JD5RYc$xyHA^Ga<6ssQvk!mY7RioCeCAH|H`n&|
YmyBT%R+QWE6mq4_1nI1OAKE|3coeG9}vNc=>G_l4U|bza97LRHHfc^5Ha-Px13E_Pg6oxnYw@u=3IqioN1>3G1D36;B~Y>RXEIxUdIL`q6?yoR+n7fQ=!y>
jWCqn69@Rgbv3{Mm`KC`<Z`c(m3GF-c8uwp-{WaR3(M&<-39|91+=}PePPk4Zt3#n`%PZR9a`Bm-VG{A#>xcMCCqsIs2WcaZ@m->zB~)RcfIe$SM%6eZ3fUO
8i3zN8=VwYu|TCoOT&K@a$m=msUm~^g^5Z#h4>hj>M(nuei43{5FoTu+b%&ExTjwBj)Un17)Mhtb-RDM63-n0_3^5Lze<j;#NQ40QB}SSenm0t6JnT2+==S8
zPG@EGGwu^^^N5Xc_nlgCpukd3T+qlq49I$m9d3grLB-Sz4lk*=m5|xJ>A3W9c4*`UzW4QRV6WiwKe*R3lO-J#+@rF<Ux!>i<8`Oztp;&?El{>k$ZK(8WKi|
HcEFZnMR!q<8nF$EzKPN5{s3SW<2W&knSgDUCcw|mXl5h=Euft6FY?d5<%AKM`}`tG9YYt^6JhERtTVkEwb*}*<%tBNu^_ijny%D>cD**#GN86d*M54zzW^j
K~{S}O*L<x&70=o&=`W>FB>-=h_ruvnFfqGr$M}j#z-G1!w4%%ict=eIV3F*h%@I{JG=!|Da`RCy{4nCk+QEnT@mSZRuL$&S;iNf?b&&1A`xL*uLv&X)Kw!h
_8&A9wk(;)8sq!dE4+2#Zt)hp<|BrBgI&9%Q-&p}1iFHeUK?z2b_RB9mD6;xD0YBr4b=!-Nr*997_&^NRx|@gC9^GPE&2+`NE<X0g*jjjwuRJgq35};*T^(@
MX_0&Fr3b;A=fc5QHC?a9O6XY(R>*1A)l$6l8MY3K0)#&-WT^YS*G}>qrQbyqoiE3zWzgr2tcv?a<z62aGljfG35>;G!$vML3V6*nghe<vi@X(uqaas8NA6|
^-YEZ+(exW@A{(I=zq7K`=1<WD(tAxM!5vUIaw`$VY<<_k{O_`(08)k%>Drli*>{hgXPzb7MeB^U9rXW`*O@57O~zW#L=YszjA-y&7?h54ML`y{ZyHQe+OG-
K19B@TQLI40EnXuAS}!%jS|hEg)ux{UjY-g7fI<3k1MDS=M3}_>T~t$4K9-$kVZFBsAK2c^n>;#H}*$kCeVwkO1mFl6A1V#CS_T3McrIXtyY##Yj8ad5($p9
xY<M{xbDx|BJvOfy%w%Tq|!!e><4i5${Ap)L8d9YD<x1&Y^EC>RZ_&ue>@QzckVy_{-6uy4tzBQ!sQnFn#?(z$uop+VX^!;ldB-TimZ1MVp7W&D5irSl&5!t
UiQ~D4hsWRklU5m$G@^|sw$ozRQR0lexar3x}=;}w~Q5>$7^m*?;t>YSw3p?TCn)#i;qWzlSyDy!0vXD+`;s>-}<K8sNWdjbioPVlqdHRA(%Pbt8#h+;Py0P
ZiYhtW@A3E`m0jORE8eW0`FzD$ZTBL&~Wx%Ff<Y-XuMV`MR7ebj3kdU7h=eBd&~;i?G1_DbzbKAw;Hx)cvM>t@9~EreDE&6YsGF(*UPEp)YeZ6c9SoAHxWKM
cW-)?1=BhtQj}iAX$y_0Og)d>>$r&&HZVVC-p<80d8wdV15MN&Xe>ux4bTwHUl`dSTV~+PqP97>0*j{#t}o0tQ8eT4*+nBsk_#-8{Fm1zE^SB!<(4b4GOYJy
7YhbeS0oP_!nW+>8I<VVt=Y#p2>7+$MXUiLM`M>$%-0hf+$PQzF%=P2cAW8jI=KCqTV>#^?#Q&Ss5f!OvDE-S@0Xqgc$8-v<~@?r$hHU-W*%p`0t-1WvqSCm
hjmu$o-ZPuLp5`A5)e^g`fkRTh9~KdK=+If3Os;?<PR+-@<FNE=(BBQG)S=~9Q_qB$DMoz9KE@@w$L3kM*ePXj>HOhOhI4{=%eW@CX#1wHR&Y7FrNE;Q9jp5
6eR`J=>W@A<~j9QL4ZW*k_Spn(st0#HCz@r=o>&;ol$svT%lXO+NdCrJ){Qm1Lx*$O3<vDaeU*s!rG6g+EU%e3fUyxfjNG-V7GyXgAM-6uj@NNhD#P-tOiDZ
(3osC0+x-ucLh6mUYQp)F#g46ZUEMM9$cyz^A<hBH^|w>E|puJw=hwk0(36#D;~5&5as%k?b{aXKp>25*9n%46rfUJuhVN_zkP+xQ4fdf*J7||0U&>$ydRpa
ksD?#Id&e#uk@%JofK(rR^90-W<oV_%~?DsH)Q7W{`?pYu>V`(7$O7TEn(&s51_S)7!~p^%fW$~$v6^_EERQF&U;V)-7R-W$PRq+j543`CCSsvA3VjK{GX7y
zZ5&hm(^dvBVP@2q;jbb6TU-<H>Rw)A1)>PP~@oH(XkMZ$6XYJA*83cm2eMLk+X*fFh=JCB3>r0$EqCLN8Yh880OKIRL2Mu4vK3IeK#Bsne1Tjoa<U^#|1f}
@qVX44=RLK+FRETg*QM|;%rYzGA`Oq8Uq)I{IVK1x+T8~<RaFx=|DjkHvumLuP~#`b7Q}Oin&B?N@yrrH0OC?Lkn#DROYx8^D?5BSTdP%nO|Uu)?8ifEO@}>
M5j0$rt#r{TX@cIZ#r)}Cb)Kwkbnrc!<bqYvM~nYd&Cr=Om_*Pk)3d2Icc2AAe*n0wsp=>(SKZHD^eeLpVrqCh**~{d5~y0=gYX%+I`-&-aV0f3DP`Y9{|N(
<7Mh5Y<hW&OLRdkqEn6TGK|=HN|9hY3X9pLaPu#5(M?(#?Z$&M@yZ6#b7u?O8|hizS}QGN|H=%CBUGK&u+)C2m1&HfTvtzjfl5xB^&x$7YT7pM_4k#^(Cd!~
<s9bVlapDRspry%2_yMW!$DUU93dt6=<{8i)GwHMqv9R24-yYf&y}#?^H?@qId#lJejYw2T#4x$d#C1lV+<=B^-cVNFJmyFhv&*|oL2MWH_Sw1p1n}EFm$IF
RM%NyAW8wkaZ%k?r%Yu`w~L}RF^wHEz^viNg(-8L$m?a6n{eijfsW)vvaQW*CZvgymuaZR2RYptv3f@nK22ls)=`#+Sw)3zBq*KtZ!g<X3ZgWdeuYU(k2)jP
N8Yvc;sF}rURcbn`l3|wF&RZk29FS*Hh^^^%ID+P<z<{Dnp$vBvs($;Pk$lJHdC7Po+g~q_rm&s!;cUmy>8=62@n<^uFW{!3sEmSL2D%iKV(}74Ck(6_}gyC
m~3gcHFO>G6x$0`nM@f1K~<|R(?2i7>+{_^3T}m%C+E51y$@tw+{Z6&L1G5g{XdQ4@JPMuHx(Id<DHKL`6Dou$shASu!#rWDvk8yL04s)8Yl>9P_y25jmoKm
Mfh8RGKjS*gO2hr=f2Z=X{TH*+pLOfa7L3VkoDPdWvdajmV|L%1g|}-qmRSr3H3*3_`d#$q-yj4Y%z&Vh=@E|SJj0^`qufbfdxRXwMUpa3$KN_d^86dGfR|i
21cHthw%NLcwY25v-|5MxY)@3^Gp)}(F=VmFBs~k@Z|W$c=h?j<wObDccC7lHqK*XP<x$h(lt9iw-~p4jQ|+TL|=O#TgbZ%%0bkyj5`ZzT)Yi7aB#W^=xZpm
=3vCL6!Ld?KelM|q_JWm9eUCtQY82h?nf<<^{0isL&}isr9BS9H+L^m(nNCVCKx`gM)FRze}FoK5BIa<E*FUdgH1THtoQOoEq)zHx4T>f*bf5F&T^WKsqGF)
4>Q8_$vG$6HK*<l0~<!PNo$XVUFJQ1(%==;&I{L~y^t+SO9JPLqJ92b5O^D<C7=?omMJwL+XWzxzVQ6QPpH1Uu^C5*x^G3nnUWk&8&A8~&6N<1G*FxM>5s!%
o78ed!7}nj`YdSMuh2>vT`9=Gjp*a3r!%2T-!wKWQ-?uQ){md_*DEc5pmjRh@Vbhqn9qjS8ABNGGL9m?J(<AhlX}-^SQU$CoP!#?L8sPs>vl{k_LN&|J$dL~
%>04sVU8Te>@I~6I6jDgYNGyTmkEdRSsT1^lUZX%P2waC8&gUjQN&iVCRL0I=URrS$$Y_5p-1LTdUY=Pm)ptYiJ~kub&>#IOD|m>dzWh!Hrsx^r7~}@4#NBz
u366x;J5kkUNM~D%iwFk89;xmQKdey!hHHx!QD-^u)Hwa##+*zY#Hy*2x6vtXb*z`stGz0CUe6R{V)^gr~tMJ!SSXlTFW2;Ua36os<`WQd(?_m!A(>;C?Kmc
q}uV@tWM`Y{SsLM<@4X5kd<Q$A~VQ>O>_8qK9C0)2V<MFMnb-~_ZIIY)1-rNc9Q!$tL}c!dq4XD3u{>LRkjL89;>cK9#HORSuk8ESg9^CKxxNZw_0@maDcw7
samvg%wARteW<W`lQdVS+L|0&pX@<KXs!S_aIQUMPe33o*;4z?Vd-*+OKsWLwLOoBWKCCp51qo&v40eUVWu0s@Wh~P>C2qMI*o6EsHVkXFkF8;MU#=@EwO^z
J%^h=Hq3{`D;lf>vPDlB3vyzF*&7FD&)k*6vQ=ui567`2K+L(|QpyZgo<^dC`me+Ex?OBpWy0`*zhQJ?0mZ(1cQgI7Ed4#jBO4fntH~=`$AgBIEe1?&2)5ZT
-|4c_eLWRN(wO3_@uY2_#49}29jLzj=gR7*TF$icY<3bGZxs11%913J%_#!NT;mmaIY9F0=F6}r)9<o#(82TD&&;m2VM)wsTUd->l7p0G0*4aNz`|!3d4sJ;
Z&w6SO=$!RO-lAt&3uVXu|FVE`G=sGp0!CGs4wo*khtk)M`ih|YPp{!!*hXUUKHQ{@_}$>PNh;WLpGNtLB=o{P4IHLpR^R)SvKAp;7JMmg(<i}eFr9tCUz=N
G47u*Tf<zqK~FnTkq(}O1hvWk?}l-yP?Ydgr$)ZDR^fulUg&Axz^NA#$v<bTE&Fw(Ml68p3sg5^(3O>aP-O^{$#<b3J^um2z89}Vj39qV^`)NA`ae16)(R4`
H3Pct_^~(Zcb_@8c_Gc)`<5@(sC6pEt3|@%eXZ2WMRTM_Rd|B!;sg@KsT8+koZ$O%;{BwCqxbmZ8RMR-qOy&b>V6t!oV`D~8}^^Ql#j)}Jc0b#cZzQx<Q`&1
c7uSBC)#1HwV4#xy+MOnL^7jsuPuqI=jDRHDg`fF;Q%|HawA85`N)XG{?O+J0bL}>PsKqqw^V;dk~;UjPba*Ji2o5m)?Y>&`;^Y`iL`euZ~0f=06@7IJzTZ~
F1UHV2%y>!)#{35JLq#vdycze^pedOb`MO}s(&D2PPNK;;=1Wib12}ooNASnJfPmj@X1WTr%ujCsm)_p%JuQ0IUUKp)h|>(kjgiusQ8X{1L`q?3|d_XU>s}*
r~GJAo*swQ^yn_`ov1G1_U9J>`>j1Hxmy{L>!%9gbH}r@<<1;L)qS{Ty~+=pi}YmcXK4oMtyWWBpw4*pOH;n0=qBTU0M{=|TsUjMIE%7B<Ei#mwjOArrROu*
Z<uWdn|lxeVvWq-0j2L1Tukm^eyq>{F;xVVmZJHOFZ%Vyu41$_D@3buS{k~Fxp*c<WhHwWMWqy>ql7u4UI85S<8>d|2zbN4u4$IyHljK<Ej5Wq`nPiA9-i$D
>c~H(<(JeGyU*y`iuE~i&&uuvmGnp@Xoj6Mo?>Z%w$r}}F2UdRvKEZsf+q9E5a_q?w4xK^)C?$F-gL@brFi<AV(;C}Hjmu!w@=KWEblA(+xtY-x4xCQ_8jB`
=``5WUDIz;kAkBt`MD4xGM1l?z{q@h_{jSqUxU<Pk#M+>bZSA#NXLEpoE}VLPWEItQHRvudt537UN%)i*l<;lGhp9eK6-a&e6i<ibo2h-l72v)se15t!{P<q
baM&6*R%KgUmTC%=zpEPzKe?tPu73HX&?^^7IDW~vzusOpU}EjZ46~&IbXWNYfs20Zp!CSzqR4kE1-{zMd{I5)#W1${4WN^S6_xI3K7N`60fw-?3SVFZ{5SX
^>M20&Ld?mi>X$tjq*rpz++!Z`Bs5lgI3Gt@hMnQ09sFAZ<R)pKPY9Km)E_Hmu`D$jk)|V0UujR^3q0;LwA~|RyuUKU^g4?BznpG;j!}R{76N1)-C_H_#_vR
6~?|{`2BXfldedSS|66XfQ-pSwS4)IK^v=+;`|ZCZBS2?tG<cB=0G@RwYeB>tOi0q_Ju&LSbf`y2CIQ~Pb-H+HbvmDHNTceCYiZIG6OfVUALKTQ7i8j<fnIH
nq^8vgo9nmAzN)U!0aeGc4fD4o1iQtv+GY;b{lE0bE?8%ThTGbir#}gHJRoi1Z8yii12W|aCbcIeFrt&Cr=Qw*6K6$BGqDVrKZk{yYV)KS%;Erfg)AsJ3=4A
PKo&bDH<=fY`l#_=?Ie3Ph!_)kIh?A9*>@Y5sR*uw#fe*%lIhMEs3!^ygg7tDYfdiGgwaL!#|sgl`!C5$6e^~<7O82V^x0(&KdVwJ)3(zcF(sl2L(&_<jSv<
xVO8inej1Wom~+1^G|7|eE}W+wm_AeWm0plX<U#Av1t`r?I{ohE-15@SbC-YL6g((_s;}S7bE5npzuR0a>wVg;FrY<tsa~NPEw)^=11#J?b@w96+b5?Ht(g0
A6+ifFZ^Mn0atxSV(Q%9B3I*4(lrBxb$&?|*@#%UZ_E-S+RjWAg1I4=c^4e`nmdq9HcT0xDkb@u8V~xp3WD!~`A4J93xp*k-hRRgXWW-x|NSr53atv^>Nb7o
Ha?KjC{d~xprENGx6Yr|QlWk44HQOyenloI5CitgSHIh`O!@NOP<j+}AUn3Cua-19E#n4yB_J&37^6_9yO>P!1+}Jt*o6mQ2C*OcC%aYuXM&#xGTu?1`R_gx
z^aXJl?Jsa^O)1?wilOU|69PgpO+GBCi++W93^nhIc7d5VA<($;6T|)86S~mn{LlQBRh`n7^c!O)=UYkXn1&T-6az7jLkcLjE5=^hdh`q<$ab2>6jHGQZ)Dj
K#teL4YX@J*@s%yFjK<iQyx#YSEVpoDevua|6A}Ij)N*^D~7pGlDqg;s?`U-_bO6uOWK!6Sz!Bz{35rDfB}Zr)6J-~CyzDT@vo1Wnbeul2>50Q!Xdi;TGE6-
2_7&M?M|7)U*rxi%ho#s(u4j5T(emBHKRstJU>81He*z3e!A8iW6%IA45NyBoHPxxgK1QAMe!|Fi4|=L^e6vkPx{#l=Rp0C0e|JJq?3p`*_R=Cdv9qdS|2xt
P{6y|@8wQ9V_PtFYnYp_@G@RV8=TM%_kVPdZY}nGvl_JUfcF}g;HL9S>?yhIn2$U4!w&100qO;~4Q{w_o2_vL8QXtN@AY0~h^Sh?GTaOU6C6}1B#L?5!D26`
g5#FG#OSj4R8R%@1gKXN+T-l;G?#LYssv)VI^^~Z%>NFi*!zaw+?b!5B&@JQw5^IlK_`rocEpSaGNVA3y#~v}ILU+tF)-Xg7%ptKU#u*Gt^s`cKn*>~;CzDb
dGP(t7sNLv-D*F0FApu5#iSPQM46foP%S@9<6-~zC%n&O7Xo+WT;qriJqLW+-&FB9K7b)x)(>q-%Src&bup{Rd3F&h%J0g9u*Iq^@1Kh^wD0YcpWlRxUo|#&
a17-`h?A47djqEkMl2KJNyiU3ejTc|!>08gUb_sGVYgimfG-(;MtBh2M3J&#5n`#UM>$?^&4xw&{=d<jC*Llsa9IaDI;OoXQYYNrUFa>MnV+!CB|=wEEdn{L
Bhcv>uIS|DDohH22AtBkxIh@<@aDW`X3(ictB=9sF=kW3fI_)wwCId^b`Ajk5Gmz+1`br-{K3pcoWNzdHK$f~fc+Ex!b-O5BYo13QNrA{xK-}Jt<uPP<Ku`f
mF0`)h_Z&E64pQtogJU5OGeQP&E-$?v>Ha749D%bm9BWq3#3P7mECAe*9qDipn>TPUg*Bm)bFy5RMdRF{)7Tn;+2q1N7?;S7D0lu-Ksherf{5}DxhYTjCFp}
!o{4O4m#y4ZurgjgM(3L=YrJJH)ZpRT(NWNmuTfGJH9XdCc&EW`R`*4`qA4lYmX)5zyJux;sx*JO&%Po9p}XTuoo(ue3cS|k9TOt2D_dXwGLB%Oo^dY@l`pa
L`-2BbuQ(%>#Ag>zuKENiDY|+H`mYI?vV_fJ-hk)Z9Z$EW3`UbWf5^yf)re?7Q(lgtR}s(bM>SI+MqDoiaebhb+IK7vZTmo_3z_m0^x#Oe$;m&kTq&Bqt{~V
zY$X-u$@Fr!_S|rsyvv<B#YwFz|y)Pm=}*2@w<6Ot@m^~RD}Wz?^ExUoGbJ%`cq+4nS-a{8ZnX=;)$K!gWy`A7)FrQ7hN0r?~IC@|Dk4(c$osht}m|!Qc3}B
)pNv+v^euNFZUGPe;t(>JzVpjAG#1&FzV@#`|mW_JkA_rZ5BJP&k0CS&S)=Ih*a=KO%N+kns?L`RkdOj;4(e|=O69sUWt1k;m)BM<*vWK__?2x!9Z2c0{jnQ
?gs*nj(Ss@YA)0p2380mIeapZ1N0jTaAK9C?Wrv7eWbU@Bu||)oWpXWm8_b5sKrrEA>QY)JU;FxB}K<%9mBopvT^CMiX(_wX&;a2+^*(T`^-+m0p99Ga&pHv
8?XSTl=Tya_XuWFw6*olbP};7kt9z!LMFUGZcLLShs9b9($nK_mUYS(E}Zdgj8ta9e+zmQ1RPB*BK4{zP=Pkk5>UdW7yCZiSsT-Q2zQs-OvqT}w3n8qEq%5f
-Zpz?&?SZwJZ!a+@>(IDITuh@*dg4l?4fpRx9A>!Dj<0oB1rPdeu+zkhehY0#kqx}X-dQ`NA=}%*oO&a>pakf5<{m$tx?NdX|t2016N^m^5S*kbe&SnPKr@j
1o=!}1<yoU(<NwuYhVnG#G2}1uLcA<qmCf!j2Y^<xklQZjp7^nJkqDc-lzn}4r8hCeHot)vdEfrIsP6=(Kr${)hoo0%-{CkS;^x)ed;Ebs-9Yx);I46r<KWo
tqzLWwF5Bn{FZPSk9Nq&kMqcy-@{9r*@sGdSs~LCeK}#Xc8O`IlKiY^1TV6xw8Z84=P*88Hlf-O`^`qHi&>C~lfLj{p-t~NOw94)->vb?%@f3Wj#~VbE^!fQ
)=PlApfV*-`YrTvA82Y1l|)`cKGSd8%X+@BE+X3|b5s!kx=XjKu3+Z_nkw`;Fzrv&wHOer&bF1v7yX2=%~de&=44=1NG~zs!nlo^g17#(29mG<i)}-5Kxx@~
&b(ggaboV0LwXy9?|G8}ZlDhU-C=lijzD_!agAZ?uO=WTyrb`m$#4M8+oFh?Sk(WBJWFZdbS7V{2#u4T#wvtU^;$?Q9G;D-y>kGkvt1OXkJ+M-@pn?!@`|<{
4{VRU^dtN2f2pc()S7?d6(W%<&Pt!}&zgu4=5BDiNaIE<6@KEMv+ieAwnp_t%64;G{o-uPx<X~cQ-M%!?S&_v_Yu@<Nb5F4gzfGEyd14om_T7zisuU#&#kf{
ZTT6E$7gJ$JFXcASUoLSF_?0j;-Zfg6%`N;7w6~!fUk5(3$r`eWiqyg;r+=3w}Cu@o6VP7(vXV%uIkIk&fVy$c<^nAQ(T-!GEmOd7v^1KAi6p;@(v+(H398;
oQzJZ>@vgSWoH$(Lqf0ZcN0R&sMmdgOdXA5Vl+zms<aE){t%Uh$}$Wb+@L3K?Ct01^Ega0T;@JfKD7=*DnLbzl{+}|L;`$QYC~A33oXNM=Z{FKI!V0A*|Psl
n_usRE&sz&i|iuTcugOEQ0EQ1z5PR`8NGrkuhpr;;N7>tYFB;2Lzdi}yYhNsRRe~WP6f4|2LS8yr~coq(43|!LJ#z=ETITUZH1FRISGqqoBXJpL$&e8)m(sM
$@iIIqt^6C$sv>QI-X7yUqWKQRrGPV$u$6{p8X#S0--K79z`N(un+FlT8?FU1+}@aeihWNJWJ&=?vexypx-z_7_W&{0ArYX5NgOlO23?San_`L+`lh@@&B-X
cDUUY2J+uE@?|Ibqq}|n20>0a=O-ve*wXu+8_HOKWOfIZ@p-f+Nzj)g$P@fC&AQPx)#p_NbzRKJO<eqwY_ObC?4bJu#(v%g@hq^s^-_R1F~L_;(Tzg`(te|&
W<nIfP6eQvN24B*@((pg&mTRSCS5jsiPq<{gPd1<pA9@!4J`_CSgZAV7=+3+&!|{D<$G#&j-gcqrTSFolsE2F_2d?D?b5&o5{=4T#_%y@4rc{m8niy%pcb0|
C;N!(zDQ6@dqC{!`r+@?QG~hR=9IG3%(baOkwwi*bj>23bliq_fox9JAWjWul~<fC5Rz`XOk^GM=d!zU>x6osvf28gxHMy`3$y6Fu+u|(KkZg!<{OD_qe-dL
u6S<QT6vOA%QRFQ`JdEgl51^0@c!QeMa|`^Rgox&s1a4>0GGxyDUd`&m!QO#KOPN5s2qVpKdsWWH2qmF$0VlPk?U?P8eAN0u1N@rqLL;&hgeu+qXTufNbb{A
Q-XLS1-7+1Gh_e|@$g+Q*(K&OMGP_AT5lR`R*Sb@FM=NV>bFW2qD{HyDzLRH7K<jZYOWJ<1cUOfzO2VE)2#$Y5@gVJ4Z%Ewkcs1Tt&uC0UD|j2c9<t-Dfd!H
$xxqk`aLPwfezXqWiV9kz(3n8+Ay%#`)mpz8SNL9AN9U_q#c&Jr?W|{`~J95Z1S1K7w~R{h(=EJj)CYtFR8}K&qOMae|APiw6;8KARDJhcMK*l7aHECQK$+q
m7SHoXs$M#ph2ceD<CW2hIX0lZ15(hVqh@p0l1eet1Wj+O~3v?kK^eHVXqmv;pIr(g;f8-50vyfSGKzolz}U(o;9JWAaF3SfIR3;MXx!)_S1y&F8e`ODHE%1
<TpnHPDrGZI_luvq$cj0jYI7B)a!2LjYbYCP8ZghKLLbWuym($e}{29^L-dnu9dyYC{~~c(uUw!)8SCH<8}32go<DZM^8JPVi9J1Xeig<;rQN(+cG2oMS#an
d~|kjx*hc+klDKtJ_nk!ygg3>aH?H+${00(kGitvrw7e1d6lii&|^)Fe;EmtQT#I4v`kRXH#v%hW+t2%(q*C~*7yu03tAi#HSSWXoZiBC!xkbnl^><vB#*v=
7kItO$3;ZQG{k^{c+S&1Suo8f6Dkwmg4b47sl(=rMSmc09Fe3<KZI&F=`LJ&ku(j1#%(4PLNReCTw#IbxddM8lrh7t!>2m8sL0-T$i{(IpW9sRsrWT)U{46=
B-vNwso((f36g!iVpnTudWuCy(?>o5x{r(_dP4b~4}-0!PHQSVX9R)tEYm0&EO5iqwV{_|d=jgXXiBs+V?)f{Z3<4(rjf81g0w2rr<CX0+#*2>KK0~oh6f-j
(4Hnz<Io8gsk!|k@*_2ePogQXmtfT|3Tp*oT|D8_SL!N8Q{2{}W=|t%D4VT3u`bvNk0KpTgU=dkWwsIYu&}y*{h$M5lc%^(Fq`^-g*I9O8Kz?Po5+`(I@3uK
aBmU;sj;Tl$%{P6y+a%^<i%cKb~kL7KyTxgLO4sqGRo?sx-cl)TGr=cgkx<a^sn@&e)Qid0#+*ufhy-V1J8aae9(R;hkM{JE6&K?CUOGo&PsS`<O^2?zC9R~
UK#~?pQ2%V+Jj6ujPOU}FrB_NP1X&%6Rg6vCA|WLfvnZ~)bWXBM#*Tmo`F%iwP@Wm;Igr6v^!RNX4-`Byr>k_(@vSw58m~k79r`pPwqjZFjfh@wmLQ29!ZH6
$S<GD$kA%>ta2$a^bwT^#A8ZnnTN>8s0Jo|rX^rq(xA8^`MZnsSe=UcCqJ_dl8!dfl6IEkhv=!bH2vv;ttNd6>H@a|LZQq9-Rc1QmzJs+vgL0_kG$IRXZRiA
SZ@LP8|^72_AV$k)_LT2AIl5C9{^K6+-#d4<{0%I06<aOVF`x?lk?Pvkdf9*_Kf<7P~Jhe$z;ApaG-JLKX*Lre*u@GQAx?!Lfao8!0d3esII*3Z`{%sZf6|`
f#J3*HTfov@m_jLdE?5R?&wU!A4@M>3NkaEToXSxerf;0S<x_$B;^IzH{G#-@|Kg%cT4@f+hQRejI2XOiU1H4bRzK;xe&I*=-&{*J+{J(f6E;lt3E3N4ZF5Q
ej=$Jy|tAY=*cr$7t8r+l(P!5)`zcbe5}qE9Y*+j!o!P6a$bRSb8vYv?3qg#mMO~T{!u0AERjy%GK@LHNP7E%Jdo}VYY3Si3IY*MN_CHXmK;*cN<xFB0SPO~
6W4=GrBDR|ujQ9TO<t*kA4~!ABwZ5p9{C7^*17jGOk#Jf1;L#cL4)Qa!hqqCr@cKfkWCR86mQd9$_!2b(tW{9huICU8nhW;EmW`d=UZ_$99&fs*9|VFCF5U}
zlEBEp!r{w&W6rzSdmX`bR+b)OvoI?Odi>Y0`z-Y!LTZLau3mI^Gs&l#Nb5F)E<?J4wUE<ccx{zR7t+gxuw${W(K<8(&lqwQm3uW9Q@kzs)u*T$kitl9Zm6$
vB0TTQD2~(|5Bh?+V+%kyrXHN{}8_e=k!;k?<<G&hMPAj^IDjuJMfiJiPRjUZVo!%Yah^W$Qw$n^#YxskBIGa#+0Gf_kW|<t(hlhXeWT-^J>Lz2|n!nw@QS}
5tY~uI>>_xuGEuL@`(iuIeW>F0?wzLVEDn@y#K8|oho>+)C=aTPed}6moPsmhVLq1_nqp(I1j$$b`Q5QJ>kOn0t)+q`^$6LPfeqcwu9Q(;`P?Pe&f%-$?pI0
7Y>AK6+Nd=Hl}JIunkbM@iDYd(HRrt#x+q@j8x!~Chxvmbuq%cJD<k_uqtMXQuRp&0j~T3*fqwnvO(;M|J9}Kxp=<#JQ<aOEKcE3p>>t`o)P0D&jBb)#%YJo
+EJZSH$t&XlIwGqi@S3l&5^a}Wk{4H^WpPBLTJP+C2K5@3c7&(!qOwcL2UJuv$q{d=gUcjn(?rx!=TM<0TZy*a?YV(MLOIc?^UZ>S8G7SNsf&nL+iCRsK7i2
TAd{xL{BqP$(p5;H9$0f{L^BJymBs5><A3tbY6Dc=aFd)a?-F&aPGiE{WB8&@Oj@I6w94>?&`V>pG!w$+Ih!c^pm<4{SS_PNMy+gFK_n}@VEe$w;JcBUQb!D
*N3D26^e+W04OR+D1<6IZp+y*f<3W^*PZnOFJ_mn4rG<dSLfeEs5b2sf0a(zhsy@3mvN+4y9~=w2@DOvu=nL#We(+c_lOqJ4YODvw2f@%0c0ZcCi3k6G3i{o
wu?0@GHOvS{drx0E^$ctVpdA)6nui_6%a*63={^71)M$o&rJCNbDJ&e!oYchxr;6w8EuXLx^!}}xW?b-V^>;C+<Z0iylE(lCb<i%%YNHpu*Ya9MaH1Fb-|n{
M7ql!-|n!HRH3zEIbx?4v@FG?h#&ZGS3%R85wm=&S%+#!McO<K&Bx0Ay1H~I4WSWnuGKY9N-Q?`5r$~^BQtM%D5;SgD|w6=*cFdUAM?V7)R!tyU1pim94T1D
vu&J_X8`Cp<yQVfV>!w?Rs%~c6&0TfKUmMVvY&Z$oiMsn)(H=}{W2bJlL}%G$4QV}R|rE<1=y7O-s_YU1vMl=>~2uFpIhOElI=1r0K^X9OG6zdgx;v~7wwtE
<8R<(PkkTvK-T6uAt+YV;CGZR&8nf2W)!v5(-zf;;R=QYP0iw?U$0OhX3bNA*Rf-gci^O>(R^@dB3HL|JFMov4jGxODcs?Me<#$eI>N@*U5s3ArT*h0l^VO+
WE(|H-Ztm7T0A{dEfjl>&2%j<f=|j^8}6YTfzfe*bfWJj-zHgSkWH6w{tFtTY2j}`%Ee|EhkZzgdx{bPuya@iAl3XjI=)G)LrjXT#uGe(w*r}Fa&ak-V2+77
Y=YjwmfjZw&$5PSBGPGew%F8QxybNmPdPj^IA<|`*HAZGfj|~ch-e=J1LhDC1O2W75#}K_1SwHh!Z0R7htGiB-WjT&yEUunf==3Yh(<bJHb!9F8tTdi>4=!h
tNaKJ4TFiu`U)NcN+(ny)>e49N(M?BK3J(NIVm}4{%F~I2GyO+vFoU!<(0adHt^XqL1zw~#6+JHajb-@V=s8VTwB73McaL#Kh`d@Fz3j%+H#2cOk_UqT$Wdf
F79M&rBig*v$0bw#&8ZHg4&=_R9;puT6*J->2+%MH2U(+J}mN5H%xwInv(QURbEJ!1o`2~h35VI#lK(KUSBVzWQu`EG-TX2-F_w&`RMtI_G=0|s@cyBn+%P4
Yu$p1Gb}vw{TTFn$^~99-M~+krjCBGoWN>JoxSYG&$JtQl`a^fVuo|z@wy7xabXBgkQw@lf<M$)7M;O5Ut;bf>xHP;nNTOgX3WYq=AsXPNLmaq@4Z2<r}!^f
0>+&qNXFajv3OU$)B=M=n^IMkf<0}D?T-%KH`ibO%HF!av9j0QZ4I@8&etvd!D!OL^rMEwCgkSF7g6qeiLH(aGBM-w&fzHN1B71;wc-ETia-szm-4qFMC_bp
C<o8n%V93ux;A8pk_S2y<P0l!62?gqAyJ=3>EgjAWEw449Y`B*tIMxfGtt05+?daIE8pfWfg9>|9=)5tPrYEGqW5rEB*N<DV&(efHPmUvgrpYOGhrjQT6dF_
EHRE^M+NtOU{V{feGQRnmmS!wZs)QBv)ST))1Rpp`Z2nocGw=`Fz4smR5=9&Ph^y(Y*1Wz=R3t-jFXUE1@&(D0jIO-<%a_Rg(V({qZ<n7uF>}vs@<E=$n}D+
@jb%c1iNrrT6lA|CbBV`_+72hv(X>=WfzC)0{11S2}yPp(dP~${mp2bTOPkhZiAz-)87heLJQ%42Lk4148<6>0f!P8im%DGSmmezfg+B-Tf8J;eZw*5px(7R
MmG*>1fy{qW;FztSHD$IIphgNedmDv!s$JEV$T4)(5Jy%$~01TUB#^fEhHwS4w4Ai^bmQz3JZ~+*d+UZeX+NVvL$bB4k|aFoB(ph9?o@Q{lje+&!%N)6|C|~
KN=~Rk$c|bOi|I)F5)5x<9ZCcp><x;QwwPw9)pCGxHFegQhOoAOR|~=)xV4Z<bI4{^IW%{rx46Mb|XHVwJX8=xnAhqMIhDrQvOb-HTo6!u+W50xmOgjGR6+}
Hh@2XZN4A{7xpR<LKC-~V6uFTz8hVxY%OdSV3<aOnXp0fkG56;R#=dKc19Clnm2>PDDBLH9wohHtkP_Ho+TokEZe6H*WkRGk7?ER$08HUES$9>rF4j8==xAE
)GNqp=b$8(b5%rZjg-zHv={Udk5&DH94Cr}GWTt_^_3aKi|w#rk@?T@2UE?(0HP_mC<15(3e9&$8u(3G)``f?V<ltS@xIb*I#=lHiK&?>MU2O|Q&b4<1`1R<
H5uG_g7~q07T#ASDFcyZrD9%c>@$q8<QHDj8u&c;GaSCMk%FOY9lI@97d`HBz5jUOkdMmIFb=$W`+|&Ym9Q<dUdgaIt-#Datik>L!NL&<yJ_G4ThXjPRss8U
EGDB|yiQHVV~H_yg*3epzE#G-IN^qQX8#D7w88{jys(AKF}GCPtzS!*F+YU9*8~IMPIZ4iuP|e1DtaKI+^47VB6L<rd9<Pb?E_`Ag*g~lM^(HCrj0p12lTa?
89u#Y+v|We2t1baeGV7aYfHpggd$Sh767Z)rsz55d;H6Gf=WiIoUkL-*G>@qLhzFST4#hiq@2kN4*CjJ;gg3x6d8F@Fl_YTqF3q4WOtn`qAj2fbIS`fh>QCg
`LDl#FvVz8Ebm`e2pj%{Qpqc57c&pA<>IK9d!JtK{q|dqpP89<n)M+}+@U-1Aj`<Z$gjp6mtx)d%Ob)q$_jjnafQYoV(}q+W;NB4!8&+2ZRKNOXLm7$+fWIN
VG}U(m{JM}?PsYeAqB~H*i@F-MT2SoszO8xMeLSy9&bZd#SFMz%N<elDP30$p*mSrs6$;VO}_Q;gNTcdnEYsE&E$XQD8%L`yJO3Z-ysY<$8omo=^(z}&@z@w
>%s+7iMGa`>jjT=;SQ$)ElV9*#rCa2uYsu+vi42`vmQM@lMDqunkDWQ7*THytEAP_$)(}N2Rm%jvDoEO!8WDsC0=*gGA)J1IOm>0XcY@cudBZMBD1Nr?ed@8
4wbNm>bflC$;lT=dAv=QC%L{&6U8x}oW*uBHP2s}1NRl1TA$Y)h`rmA{sd+`xntPI%@r?|_7Y6?IBYVk<`ba}sdXlN!+LiB>kK)N3UX<}R3w`Bz=YiBQKXRh
>1Y*g+iT@XA9E8i)0aOE>Kef-Oa31?&C;rBX?DC_+nuvALM=2cuiC&^<8b!3jGC#x7Sf(uo?`^zfW-yK%6Au#$ie%<g-=U&)C&m~Z7aKevapZKXtcYzRhflS
L5f*}3!9TO^y&C@j}zgwRYBNdynG5rf7eAtqRDsh`f~M36)zn36-cS@GzzSz(f2s2Eln?h)qhobukfL9D%~bi7&L-)0oRaRLF*W|Nia`48z62jQdWCgT^oUq
YT2Iv^@7*`0=eQ;7LcBgKc_f$O3O!09#K`IISR71lkJ4=Dj?kIb~5kuGM=|?jGWdX*-i($SHR(}eSS?E1uZSe#KR^<If)lGBF=V`K((!#`h|#d(EIu#S1TQW
hc--C2v9B6AFqkz63Qic-+4cUf4nSDqPMJ$jCWKGy-1wcnMnESOC&7JV|8p;lkk$2f=b#Pb5)`AO41+B8x~Bj4i@0-1DsTF;j%&H0sj?nIJ-mdc&RB_KkUvT
4hnBo+OGPm(Z!by)%;A;m3PIHm$~#fD)#A5z?5Zsj=*})TXg?(h6rjq4w_Ty*6rv=bQ|qV?W+vDnTh-;bNyg=ezzTJ$%i1?&QFedZ{f757ZmQGK<jmeW_vNG
{_pL{2pgUiQe9|3|M65;wEg}Hf1AB?=qZL+LC9l&zn7eibh4iX#gpX1LJ4B8oj?c;z0zJ|s(zex%=+8yt%!ta&7Gu`uteybUN^GP4F?!!PWoiQ1Z{+%1eBz|
YAr$~q+Ed>)Ad?iuqs7eD@}B{DLiMXy%=uW@9q6u$~}dk^BPTX)L6<CA(80HSc-2meaB*{NKqKo;rT|C(ljDWzU~~EcC#?Rwyw=|YF);oM~8o*4<h*^D&Yp1
@5%%GoCehysU*&~p8~I&N7czVsI_4e&j2KD#kt@KK${seAo%YFyMy|{B;G>)BJN(hHcSf>|4OnnHZO~NtTMZGzhy|cBj?a=YrCFfq^q*@N-g}+me5JI@!1^M
n<!}m9Myev9@yJ-nJy5DLUi2y8}L^sWrlme?x6sVPZIU7_pA#5{q$qB&vS}defFxP6ysK=PteaioQ4*JJiPAeDvtA(D&ta}<Qqx76)==0zDF{NB-m)PR4PDy
uFPhN@u?`|9Mz`#63MsK$XE)|Zo`h<W5j!@uwCKNK|Y3dCYP*$L9;FA^&9;Bvt{E_1c#O~9Z`q+u(YlG-r6EGX&FIyadg-fP;|C6rgqIYpk|uT%O|y#G4K#8
Rswx_8|QL?7^$LAc7}ohY4%seVhux~InqoqEEgy$0seLrmKu3iq-iZ~(?wB(RgqM`xCjFGwm?QYH0yGA?x>a_9xo9r*_k_8EN7iUK~@zw2oHtMt5-zWEib=6
cZ-|lvtATa!3f=rXjl6klonl#LtUxez4dnpMB_?aF61F><(L0S8?FVQu=hZb6O6)bChfs?Z_aq*Pn<`nL{sItY5nxYHIh$mN#O6rJ-^TFVQ0w>>Lgc&){A;B
(@-7JqK+XeSroyt7sgn5-H*?48>P5kkO$D+xZkc~pMKfhYjMA4N|`gBd5o-xG$e8)d1)>ECp$}ZtZPi5d+iij;ZoQE&~v%&mGaepiGZg>k^AH!P{E*^pm0CN
8RQ114Ggg^?c(M^hbYQpvv>1$tZtne?$oG=2ox%lU`0g~LVQAi^>r7R42eSByTC6ocdfFfUnkK?UU(K9OT$L46pe1<M&MB;|IFljIO%fCP5^pyS&WF2B;@KE
+pq_8-#y3ZaVLD<+xm3hl{W4{ZTV+vkWsF2#_b%c2Je0nRYAenxYSwm_D*Lc_-T{Qh;7?d<|eOOci1Jc4*hD?uA9vofTSs7v6hU6VHqltE8-BfUqAl!M^B+i
vuHk!*J#<8_r>@&_*0%Y3k*wvuBz3P7;vc*m9*T&ZX+W#8E)2Dy}3H5&(7gyo);U?YXO*YAql|hN17_6DXMX=`6Bn$0VXzDGH8}2(CI77mm{{`85H^vwS_u&
?Gj|*(fNI(nX1WPu*~PeJ$YtS1n%39>8+~@Rf?7ync3=$AcQce%~5drn{y_Qc|$pignMgY7B)Y`1Jz*qc%?{tWgX~WCVB)v(+tP}K9n;-7&uU(&Bi?6m23zG
n9-l16g^wH^D2dNaIRCv?TiGG#%9{~Q-y)z?SGm?e}NjLB;yGJkhEdp5vqQAFxsGgX_EnrqLDFhPVTrSO;5?;>XRFOX}PCFXHWms(_I5&lli#Mtls8N#Y<Y8
(y^#h8%-K_>;yxR@A82CXal)`8y}p#K|vlm6bH}Z&8SN!F3qXY8$%`8o4cFoPQ00hCq!EK*`%_+RqZA%wp4M&=2jO_I1ai_6Sci_ABz#@t3NA((exten26)K
mP)YgB5?A(=HxD7Q=3&j+;%YP`ktGv!+)sVk*!6Yg(Fbmn{gR~u2NI#&J|x=9{n_ktf(MRtvfY8)W5{*UfcO;zxe@<ZE}fQ=#B(lTSp5_*cG$-9e)JjmOLAQ
?9wL9$&|S`JZii?X;N8KQoiP<(2ehskuyVm7K<xyt_ZL|b<UTcpe^$xn^k51=b3h90~CjxOjbfgwi~LEha&)FRs6&Alf?9(T^z+Jg(4Q(cyF2Za4KKQV1@v)
zQg98kfM*Y)|CBi=`})<=`Y>CZtu+yeoE^VjEvwr3OC{#Km`V+#FOATQ7R@!p%3B*uLl%n5B7%iSNT$r=NEy#`x|9~LC5ZHzsiZ33+_7UN43IK%x|*Q3R%C3
-9cTL?nx|uU;fR|frJV8Clv&3`i|Cz5?7-|;Y9MK*4l|`p!DtBOV?T?jat3TBlPxMBojld9Tw!d@h;~AxIoCs+uu(neh6%svQ?!V4>5Z@qK4kcg_UCW{pV|j
f9|UiGo?>xJyvGlJ4*5EJ2LJn<t+ajZMKY}r@<>wHagPKGWOhd71x6k0ydf>ZXjsh;MRZO_`2n}pCujn$5jP2veEd;s71s_|Hg@Ouwgsz!qp#4VtuOaoyN@p
L?m+0*t4^0Z%;vRZ1&DHbw*_2|K}W50D4Pi!ISBdh6wh#SnGgopRoowOz@51SD+cVR_Hg)DL5Sm^@u_f`H<eybG_cH7IQiR(3(U+%dgt)?*xkXd}c_I=m$@m
^@R;Fi4CTJ7%!Qpvc@s#74NlbChj5vY*+S%D1xZ`tfxb9`(?NFa#c4>vO)*9{zztp)!o<%sj1~&U7F`Z@paC^e|<s4A%$vC!|!cCeeOU;lWzvAP>=5++pjvU
uDp1przX;yuOV~jeqr@Eqz?8M9c*f;Pp_}UE{ck5=8`?`$!=(0867J6G7W}UHBZ9;q2JBj99Hrr;m;d8W$z5YROVDtL!LQf9D)X+=4YGG(*0p5=cTRFpART;
lxGH*vH>Y8OgmJ_AI>O*B}9EBaoBCK#<@fo4<>z8vndU^c7!EX1W4OEm8kBInSB%GjnO=MNwM!ptUQtcub1;40vyqBkI-Z9^!$LlfA$2M^+?7$AuDp!x~4Bw
#Mamfw1=F&J>QJ4$_m~5wH7=_995|HYsyh3%Bl|KP9Z&EuJn7wM0v1S@^aAND9n7q=6J9)@RbcFgsH=qoeul@o4*Kug{ou~)soHX6(@KAxVM8dp2CV@v67wF
$3)^}*uVlW5dQbbdTq{6;vc19yyE^toS#L477aT(8r6hMuB8>84B6?u0S;dK1yn74W9meSh^Ppk%}%C_Bj{m@7PFx7ft3rvtyXk%m5owv+42KNhWlOLdt{B#
h%0lR$2M+OUNy4tsw%7w^wsHIy+!P|ye)iMUBWnrahfcRV$QV?W)mbOsUhJ3l03s!jG~QF##f&r?;5~m<g+j<TLsK>LXoCXs2{#siid&cdCy#YFh$I7+vP_8
xS%1cl&qoCBr-?@5e<HkOZB(UabYA4Ym-dTQz7<>5<Hl?_|*_$RJ7D>u$Wmn=l{obe>l1xct&4jy%qIZf6B(r(P_Xrx#APbtRMz|vy<c1$I&xNv$L#hKYQ0V
u7=kM2B+!yRhLI~=eho;dlFXo@;D~v*eg|$z{U22!wzzX;yn>F@jw!6{w7q`3>!*W{(lbkKZ0%)QpT7+1j<D$^+M#GrsJcUC>5R5%QHIEZW~s{5lRa)DvBQS
sTv;52fZUbEno)wN-s(!iq*eD3v~g_wArCV0uDG`SeUI$C~!t%)i4b2emA!DoIu!<jdZhI?g&}89#HPoUEz14d1w{MDst(@jt=RGWC}OE)+w?}@aUDcKR5_q
<b=Gw4DfBh#er~?oQ?eaK1vFg<F!f$_{V+*x~|oJ51LtIJ)*}Q>nxUxL8lVm6F2Y7wEVAzmvQ!oOJwAIzf%QO@8I3eoNz?MV^$6NZ{a*(7KTdZRY$DI#MpiU
*fbj?%u^A=#94$OcS$Mi$z`b~1zz<t$teXpZHVI6%M!719+Jfl4txm+z-rT-Al_IvxLZpaqzSfHwhA^k@YTFYf&F5S)amgL=k>xQ-jlbOzW@5$KO8SMl38{Z
_=SjyAt%C5Hgc@{DW(t<6I6xl)!|TUl9~rCW8+$(vRs3agM}qIOdOr&esbq#bu1I@udbbb1S_}fdAdEmyas#iB+fwKLX)=FzG?X5NdSHi{5pm7JZynH4yfE=
3YvsXz)haIg8BESow5hdjqNT6p8!~XLK=Rka1cAD+f{HX4PFaDz2&E2*GJ_Y#&j9|u+(sSDiyf(=>aS$c8cz55qIE*GY(}I*cEAK#+hNta9&aPFU~3jYZe%Q
Iz<MYIa|%RznH4<M607xU~}o}*MUm9I?JSpnLJJ%Zphz+gt=xwg|X3k9F4vdTDH`h(k4pjBWs7y>&4a?1yK^mxzA+sm#KbN)(8e5{_7FIXArn|y|ZRD-6Fk!
oy~9QvEUR*-?nG{4ES%1@JYV(BQbU@RSu6p@;Yk2`lEl~eY1Q04yO+TXS?-q=A&Y4=^3r#mtJ?W`>T*;tYlq$_<QN4N@c7^mfmkbq^QN?t`2^=wmK9;gq{7+
eE~Ce2T~jvjNi1uzmgViGHIOeE+pQ?pK;tFyoFl+B<u}X1L<KyPFGxMF%ULWPmmyru#iEo+(3Ex(f6psy)M?lfcQHV+r8}zjgU8*KMLf0w{|^m@^*Er-<!W%
)XO1<j#=+K1Nh6P7fA)GM%#-moOgL5%%(Hp&PJXYg)s_aZlqSu)vX>{mz?VVmaFqfE0rwS)&`sHc3^*^s6ODkPTOnEu&D79e{<nYIcu18TFD(r5hCH-hWm`j
wyy%I(Y)RC{Vy!Kv~t{5vi~mDm3}xO9<MLf8WSc}(HXQzonPkMESJERW~Ne;Q4x4qo6!f$!OjAbaLY2IcBw;s?)F{rrtU+o$`?)Jl{>L=4!LiURwnVigp1R7
>#9vTcWIT(j_W-2eF0gI&HFtqh%+=<M&U!T{6%;#iRpsv#`2|ZO5kddxzd<F;L17`S_eWTl@&nzw7kmCHQdAd^cWt5xy=Xhjfeqiujhu>_4`|#<X)pcAv>>7
<_J*-*K-xB$;Q|_RhtWN-vPFk;(PkAB#Qel73M?McU(Ww=b|(M`B+QwE>t*ivs@$C5d2)?8Rj9%#kPOanFc5*BqHmjBf$mQ0GOfqmXGQzF{XJ58Q52M%HxDf
?Q$hM(;IsvyItj5m_@P`ci(^b43(ThULJuINP+z?UY%p-Vk&x+c6f(!Y9}&6XQYLoDyee6X*oIVC8!b#qjfj1fk!&jhCLD|$1w!4kssgfG>r($pD}zkI4M8a
(dQ7p))cLz`4PGU%pL#<b0yRMjt@|oe_@zFH;R|(`htp>>J5tM%{G$^%e9;Q{ZM6R76)1JEJHj{bw`lp;|)EaQ9ii@4??5@3&g17r<F?UX!aPa{>;7(G6}w^
RJ{bq)L+)r_~?nore+A^AV><0^ran0(p@$hi7v*S#lg4^(jVxh%f~q*m4hkqafVkgg^-aasJC+C-BA{B$8N0MW~!V^;rZnIzdn0EqT-!02V3JLkf}5*MkFFk
kd~WyW|^`=t<o6*voe2xtJQMqi>PZjIz(DB@1}NqrZ2@<cM)|s?>H?}9zPyf*i-cu4auWQNpJqNU(<b$HZxktYdiDQ0##SN_{l<;#QXH~D1(Y8mir#7SiOza
p(4jMCyo3mO@)V=5If(sMaFpJhWK>ImQP}q&ZO*qESYbRo1#mnsqCGR7}!%wY}(tNfJNt3E5b4uhZYQU*h$wa2|@}%9z(!hrp8#ia$_2Y$#*`BFB(+RR(Ex)
EisIFoZqDnM~%3fp(svUJzNomqi>K^8gD8*Vh$@w<RggcaVYyMC|q|cTl&SqV27O)E`4S5@yfuIo6Crpw@=4B(9W=g-vu9*bg-PaZh))r+odS(UNk4~9UZXd
a7PrwWe^tC-}pze#7O5HGxs_kWNUzau*)s<zJEyKTkD`G;T-Sx>?xTy-;k9rmiu8ql9%z_C_H^}H=rwE>%P(`5hpO3k1&3#eIY!aiqC6b;2joe`s>&eH%m1g
Tq%0pIi3{4MNI8q|F6ScKR?n0G^C7LNp*Xvmz7z{y&U$9Q+8lCiCbvy>_Q)?j{332Qvi`3W}0avs2nTpR!ruA2Xd%8K&-v%965r#SSp&T>j3k0s6seVtWY)v
@9Wd#`Sn$IZjA9JykEiP*OM#(R^^CS%)taj$tks}>>nA`82rC?DeMf!e}u8q@ty(B?%P?ntFtvw2n-~4gTKdVhaqk}v_H+E<ELdSrjN5ZEs>;pIOUY-TWf=;
OPC`Xi~Wv=b`}#pSOVTBqzFi@d)#+yb3N!h&iPyQB|Cb}zhtiVQ|tul&yX?|z>AU_rk?{7`ErhdEIz}hMZRI4xyM+2cxfrepGJ>mkip$Ts(TgpEk885SU3@=
UJy#*<fO1s=INkt2-Y-}Wh*<VOA^?fm{QS?ET1(+p?r3N_H}*tZJux$lbs2=%Oa)rHM%vd+2=w^jehpz+Ry%X)pnyl4Mk3`O~K)ij;@Z<pv+lZ1FGhfK+tSc
tEV?NrkwkTN)*iAQO$%}r?o0sUP;%Hr2+u3V*`F^e0p^>wR{zY%Rt}7&xN;4iDA2J=r=>!@%olrx_@*u;zoi5ZFCln>Y%d*c9L%$o8WN<e#$*sKdQvLDF*UW
y>l#<wWsC9ceP=ePkN0Ln=ou-mnB%X_8wQ8=$dy?z2g>faT2>v#xRN8J<^7%skU_JG97};c{RfqIepyaaN#IHnBtCjmpuy$U4&S-_{=VW)V$7qIp<!FNc2wM
;Z-emqUb4@R2yEXPdVHVn0G*Pp^R1!kvNbN_f$F3TAo4OnjyD|w!1}+gM{)UX_tR7(-F;4zJnYZ--y%5QGF0T^nwNXPN^LIjuAHw_oPj=6CP#&epDZ0mgB!`
1lNIqe4K*P!auV(WlZ+|(X;xYnS9jcLy2Aa+N?z1P2^c-u`!*a9+)S0D+B3n$wfkm2qGuixiEpkD-H;+ATgSWzX1iLa&SaCZOdQB?+kA5LpxT<)S6BRhL#2^
@Si{pOJi9d+8`b4_q3<r&r|t`aj=GPC9RrEJqpdC*t9ST=CccuWY`^=LzC(Bcc9%6NI8kIxaWy6jDeOaw?T-#Q-bW_Zlw>%dfLC;-&elA=MMG1+!jPq1poC!
Xjrj?Cc??}o@AEaKz;3k20?k4;HZ`xFryh*mCe~iyTnz`#Ax+MnAnbuQObS~bf|;}Vc`2tkt3l1nd{RMLxob;iUYZ+fz~56Vy`0UJH4SY%?}nDs=}!22Ti49
%|w%2VW@K)HjCW#I@cWXe96ZSj1Cnh_mdEKE^F!*m$UioSl37J8Aj8Nc+zee*-%83G+a3Jt>;DF1Z++-$=Ti2ZKwA=?+Z`(nnJj`=n1tWnz?NM6F(;{rB(kp
IKx_LW|Pv^qD}n18iN<2ZwYWJipqIF#!Q&7>yM>n8<FRQD;~{4bHas*6kcf3w3J=V99CI+*O-YR2F^@8^SZ+gK1Kwct1$3{+v<*G0f{4YledYPDSOZ3q$3Qq
zJ39=m^$x74qIYf9YE!dE2*Sp77y4BtI?&rFwy+m!BG-7_vJJ<T^Kj#;@9`{JXM_39SW>ib>GyZlx~)Qqwd?CaAdFdlp(-VUv^RNyNun-W`+Y>80D^Vv|e|D
qHU$@l}>V%0HLnyXsCy>pq!iD+c|r5Tqd9ge37DjF8D-JuXlqDg9pvx-F!vm%B;XE$z;1pk-HfuykVf>0@BT;xh~%UivG;Kl5M5&4kiIks%J@t@FAKWQ@=ge
X><Mnd)mWX7YTcHkAweAk0$N(^2zu*cx5fw{bk~k`zUSw2Fl`5Ck4L-3Ga^y`8YFmef)u~>ttR&9}5ho651OKTV8zp2#b&13k<l(FRWwT=LLxY`cyP&6|z=F
pkOCS1_sC}^EhTBBAgsR&pZ25`0+Tq@mphL0KRRBD~cqQZ#vFUE~vU854wcX3O?9h3Ms^Op~_K!-84Xh>-k(R4sn*q4&y~_g9C>&Fz(hq6FW4RXxiz;@ePTQ
?8B6aQ{ukA5BHKB9xzPamvTO?r~hz*RjSyX+n~D)Wi&1o(5+Yz^4i_MXo;fcwk~Q;Agq>3WLtSu+-gwHd4$>Nd0a$UrsM()xBjT1*n!KKU0MZNp#;5afCSQc
vIR{RT@9g;>m|JgV$QvAqioo|0QLH7!2f=V4d-!lA7e}8Ftc8e*ybBe8N~Wj7^4Ld6}_{yyF_-K)B-<nZQ1~5sMYr}TGBguL;&sXA1z+H@fy=2Dmpo5dEB^9
ZsBZNSaqw#I_q^O1;y4!vfA3GBUs6eqkW9?Pd75MGSr%>WnSc=N9_&|{@1@ivO9snIytU7mi~KKSoRax;EOR6TzzZiwULvSm{@{0$909L6!G90hN2m*t0znc
gcRL5mUEXs<G1rIXFkcnfD8XH9-;vEvAtv-zb3%iF8BR#efRF#<j%-i<5t45DNM7_^S~|3O*3du;Kb$@XDtNhZjl^!K)c_>bdE<?iWDWxF~B#U4Vy7!mBSC!
e!VD4cCjAg#%|RV4ocw<ZxS&WP=rGG3Cz5f9CkF6_LUu3++&^Mh)fej8`Wh%TyM}cctzFFF57SA;lvCN<k($e-xy9zth|{+&xrdBnQL3oOSfcOKQ7MHn+*hl
lkdY><*+uc>Rp1?>pKnxozC}L;@+ZLf_Bd%bq3_xR$kgq7+-@BxzF|Lu>2S3oct1v*GjPj4!vZjQRfH>G?x;N`%3Rr3aNepWiOx8KwoQ62KRGNxi=u2U&4*8
3OQqh*RQA5kE!+5TRd&~50N8sT%x^bX}Rz8)KWrB5oHI5r2&0NmUcwe6NTeV(whGa_L}v6szpRtil82Y)GX-``6|tb5J(9a%fzFGusOBKm3u(m_JIN}M8V1%
-xL)st5q2dgM(<8sZYD`AFwi4n}QqJu~@4(=Rd+iWNtPS(AjXv*9?x)5<rvp_jNx?`!8TBPy*jh1&IPA0D=9X3D{nJ6qw)mZV?J;jumHkNnS@%O0Mb!DQ11r
v^c!qY;FB(zTADa+|RTxVdG92r3JkW{$8A5VqS`si9c}~;UlvYXM$JPXYeNXgtbbNJqu{iWimkMIkjM}hUJwrtxrgv_9^WBp%MF4z#zLLF8sVlW{QE5eidX>
FfEE0w^syh&gRXOW!E0n<XOR46YyfS>@UaMPutDL**6O;F;-_a|9Ih=hfpuYKX1Ie+2V<(2jni25qlLh>!#K{_D~A&<qdccV&rJ5%9U=y2ZgmZf@@$7{$5{h
SDWqTt#qfpI4a(vX8e0MSB2~%M6z9aZB%kSm?*WIGLCO!B8R3NnVw<Y4g})=V9!)6CglfO3$A9wEwt0uV!=k9BTrDF7L0WYXrWLPtH!-^tI)Y8x<XNvFnP)$
a@#HBjhByzbuzR}ks5EMU`H#}E3<SJ9NF~H|0VLuy^}P`mE~dh!ezD$MIswZJ=-;2Z+jc0%ksOx2<bg^xce9<s+QP;@FpE?kS8vNkG>>US13On9Mn6VL#OTq
q&fwie5=khuhq0GnQGBGSDB9(Q5->$P0>G}1n*b#n)!N+nIb3D$wBdCDz-%6VDtX<j<GdEDQ)Dq!u;?cs=uN2wA)$J-=4H|wQ+#yy=<HL_}PNP;Bh57*`@+_
*vhQhHK$o1w7<|9m-me)hhEp(hZGj{8(P}Boi-5he@yxS8{Y{wcRGQItN19bAsQl+AYl9N$y{SNlCR<g_qy`G3WibdMf8{tIm)#10%7S4Dp_TazyE2diu3Xq
?>R7(Y1G@468_w>Pp|zDc(cNqNr4Sd|5S}~E?-5=k(>eq*j(6L->#8-mrM{mZw$d_qMe_QcD=tdpZIi{I!W)EhMe6wLH1CH&p6T$uzZD}T0-{jC5YXPRY|aM
hej2bHlm$GYrI_tq)8z}@7|;1<4Iu2?b0Cb#i1DL0J*#GXD5Q0GE9kTqZA-qOo1xRimFJ-ZM#SkGx7fCrbF>Ltnk6`Y!O)CbtaW*sQ>Htf*iVl*z}SjtrnEw
nJR%tovp(`bn+#j^%{8SX-i?T_)@l8zE1nFEtQ>|zYOI=0oj|?NF=kV#VPpwU$>_fO6Q6P6;dUwj9&ZR17qI76+%w(7xb~r+N?{Osd#-9D^~!Fu4Cpo`5-*-
ZB$FZ?0jMpwfjVg>9e#=Gl-kF#oIOnx4fkr!946k_I;o4<~Ugg_CjPV>Q=~_Su}pJg^3}%knEX81!v7UX>07^M=g(5G2v!`Vc7yT+8!E>f|*Dyx&6GGUX6j1
;vzNH$MA+HR`AsphFANPdXt%hMx<d&j;8mvB6WF;oZX4)AUp3~=^UyC149I_`Y*@J>;zX7nGoMZu&BDU#6p#^jk`+H_AAfB$<kM;)@1R$2z3W+yQRqFKep_R
!^rP2H@x(EE_Oja%!KHKeKhg`w!LuzGT(*{S0MT{JQHcUdqg9>78gtF4$fD#g$RFYL3>XzTHF8~UW&`?b6@sB7}~6^rvQEG#S@zS678r*`9T-=HB}Lw-0hrr
3_bsN0B{1W|8lSxYNh5up@VQ5#{!k#%<RW@qTh30pqq|?piA;QWf@HEpD;UPE(Ns+%|Y(Y27;ce`<!1R>samYt)*H=%fZvKTTWaw=9ne6gcrto@x;KmuV^za
KjD0aHvSrP2o8}O2cO1b7I5`CKhR$LF2fN1OVpX<1i=#8c^)cx<Rh(q_({$VL|DH)hb)V;f%J^oHY*pWyGbCBMfgfra~znz`f0~UB))~m#wThz;P#Ko-uQ3i
$IMp7>tiC+NKV^86#uXNlzt$lO1jOQ1)wjozM72TWkU4~DsIIA1exaB0J?#t;mH$@O_AC8Iv&#&_W8(RMeuI`59fTh#AjM{azo(#`Tit=6+IWi)PUL|9J?vm
emsL?pbXxe2TthAC`T(IY9&{nM!2SJ7r>+3DkiZD#&KuHP7!VdTXR4iUJIeM`&6Xc6=4NA*u((9*L0NI{0QM#4qCp8%hToyaLBok!%tIdmSL1gD!mpcF2U^F
^9XbSWebotROe1(qdUI3B^y+WX;7t{4Ql_+U#beiH6en?q!xMgj)cQ$|8>^A8rczFdwZB&e-NaL47;d5$i!J>O^W{S`;Nz{do@$aHeZG7{rw!^x}M-J7ODMD
QBq?T)t%|=_G-_N|4X5)oiPqJgo&OMZx$ca-RH`r&c=#Do$)4)I})K9Y^sfz1P!Q3!B;o!pBLFHr-Of%-fW8rlAP&*7Ewo*mv_$zf*VXfznWemQMqU~BwFEV
OcC<eq+M`al>}`FBRTTWy>9b1Z`lt9WMD`QXCSrs?2|yqm2%-^b=t2yFW>q|3tnn%ctyYKuRbuV_3Z(pX^RfYn9OW<_f?+3<PFSBrpTISZ8Ax0<icg>t;{8D
kA7;zfKZm9&|GHaNpJK&>_x80(_U~Ckq+0j&hAx_so*EPWtRpV&Xz(d(*lY|rKMUSLWKXBNSqHxzZzw{HnHkqhL@1@1`ZYZq$kSxl5wao>Wt<us|@X|)Pv}Z
T%oHSNj$JMa=QPyf50x)Ra#TR7BZOCb$2m`cHtndP0Y9F?b=9RF{Jy)oS%-54VxvT@Bgm4kxW+r4qhTm4BxYvZ$pYu@GI5Zz`%?@MRr<msC~5!g5`QF7_3Bt
4ZWZESmFJ?_7+rV(O`oL1KQ5`o9W{~S(a|A;cc(Im^t!3>DyL;01IES;If>2;5x+q?&%bg{=-dc6`I=Dh!uJvL_m6{g~*C9>$@#myGpzPTxYOkg)LczG^m52
bBXCDNtrH*adzI6#OQTyb%K#)gKefNM$^k^8^&%P-k(x)WR}S%C*d#J7IfW<GFJ{&f74WT$^BzW&*iqXhh0plYG|W?`9R3`rypN9alZ)M$}lh=TdkSK7%xe?
m&eUS6^iyM&Uvn{6+?dN7)Gi7bBNOTzz!*X|ESEL{i+v&pEYdNtchC(Y~*JsHgk5BFaAtiqQYw4;E?06HfoKww9STZl%OEOD2dVJwY<~kRf=UBI=ZTQ&P~mB
lQc7(t<Wx|3>}WisJ)50wRN}AiSiuz`@P1(cC2Ih2E0=;ve)@*Qg3Tzl}-xxeK5HQ+dZ(>n0Le!r&z07OOqAPKfBW#Ny-pms*=WmWI@~0b7}C-YY?Fq7AV>M
^cIv-({TUF;KO9Mg<@{6&JUek?&hnDcr8t82$jW+Ip4Md#D|1n-8>TnX#FjdQ>TPSPo5A>L|kDPas6`FevzsCK=u>$n2MjXNqZ!=vR4+@z`+~hiE5#`ei3A1
%&a|8h)U}sC6%iYp@4^Wa0$*7y-N-?Z2G0WEt!+{P(R~~I0%~vY?n7vasInG6>}y72aTw*PYr@p4A=*z0qpsvvPJbleTuJlKz5Z&oz$x0`<Y0%X)SadnnP3M
FIZ`$^Z&~#jq^eC+dOi&9TImrmrDo5Iyc`*D>Oe!$g;bOqs3~3Gmy@}C=zoI4W4}acq?*RF^iw&U|XXY6z4*$qkssW&Bth-B*2_u9#=1m==z_3j&c2pZxELU
OcnG-<RzOVPs$RYFlh_2(99=o0#|__@=1Ig4@1%j3y;bez0WF+zax2c^0a++nO{*x9u#@GN-MSq`Vcwe?^-Nuh7uYKu^g2|Jj?^tE6vx9lUZh_cbSH;#t`V;
q%f45%bDpSM9Egct44XlbP61;-SV&)sMdzC9RO6(xj{V1d+GiK_OqffRXnrk*=?9JgN;i3(WVUA)ZUW(&Z=-BQEkBHtAnmfJIW5hX(<Jm3^jSlv%r71s0^Y{
bBq=rzoMzD)uoT$Yf=auMti;-yh$p*xT}3ASQFCdB1SOU5l5K=R#jL-Z%qDsh$@$*gCylq|H<1&L916}6y1Nh06v+2Y+R!fhmWuH!0wIq3T}0Lut3H)U&ar8
nX);(hfTZQ#N=<#<Y*Kalo;3bVL6Yxu-vWfcv$snF9W@5v#tUJ=@W!4d{rSRS_P%ta(tXadDDSD$X1tjeT(JoEkS8r$KET8bA#WmSxPS<<AG{7*P8VB{2$|I
F80)WRK^?QvT_;8BDrM6qG|K>J%g))+T~*7mM{q+TxNmkIG9g+5F@;jc)oq01D^zmFn&864+tsJ+E2H*=RaBf{aR+a<1=hVZCIgu@m5?KJ6~q(nifX^r00}=
^j5)dty<L*B9$_36l#4aKdQpoHC6s+ga|LmM|+|M)p$P(39J6y#l^fOb)^EOWsedmr`yHtuv&LWJ5JeGz3yTopQbotq~LJhhT%N88X}0hQVYGo2C~FdW`)}-
VfYqwr06LPAV}Vu(B7Q`a+$#ghMM)!As@zQ9rQr3NvVC6Wig!z7qWK&K~NC~a(A_oou0v#$?GCb8s~&?z4rf@|M~G%14lk(PB|)+U!P&)#Z!{dX}8k&{Li3_
cbMsPqdtxT;Q@*YHgfW%MGyv>m?6P#DuqEooUTQrc3tRbVPm!Wd_>E)-@F6cutmf1k*w$NZ+5iq0XOvLoI8PH0L%=Z#linuyKO6rM`tY`Ft53Vj+ssHp(rtz
$l#Zt6)r$-W%AXo@>}^kY@Y#tv>#=$jUPDDSjlq=sjxS4&b+B8JYea);-f}l|L*p!+atB;b@SyaYN^tS0g=GN2nsMI(Q9`ng78(%?mQeCB->rYHe@aKOM&Dr
eDn_x+$VM{BIyVLtqva(6xPiAgnE<<^Ik#GIIy<|P~$lUt)SE~tb!|c3Jlbe?CxuA#czlnCblT|Uj;;uCa&-skwFhWjSt0fh$isKcuUu}*>+UjQLN&V9h=k5
aHC2R)!rV3{_K1&9nl_Z9&kYn?SOZF$J|(+f6g411~1xD7SoEX5F0(qb9*XpegAic(pa5`72F(?$vK!@Pfj|y?+@rddj}ys)iFkxW|SkCl16%g+YdvYLc$%7
l!ubv03+Bsdc0Ob@r3TXnwzn(8>NgfGvj|%F>uUz@aKSXhm0urOI9xM#exZql`1I*G@9sI`PGy#t9K;6txBH=7Z_yAT=3lHfl;q|UH8gQDh6(pBoJqkgpDQc
*C08N6bp*=@nw!(Q*e8W#AM`F$y>>3jue_M_qd@;@T(?i8dF2OFyiufE%S5)5Ouc8(`5}T8>zu&t#+YBf&u0Dj>!qw#hvj`BE6T&++~=L(g|n6F+Tc4asC~g
d$+Hs<`NK!vC|lZOHrw)>^eCrqvp(!*^p}K3+mLx?IB%mVdluQnn!+%J=8@2Z%TT}JC7Jol#2HQ*3X5;`+cJQ_PcmeXA|+ivBwxLO^FY}E%$*%{JvMF)SGQh
)b%!LLcmVVEL!roVRYX=mF+hb!dFX9n>WfBt*AGOr*bGlk|2@KMKH28z`6we60vTggZG`rxzJV_q-sVxk9zs`AJ@E6j#T<FPS44wu%%n3xTFK-l@y69FxB9Q
XnAD?6@e4|kA0=c9Ub|!LfyY{w0RN_5Qv{gM`kq^`j`pph2E+GY#VjA9eS>sCC4(&p_8>q%a-~GAv(~kJBJ3`N)vIE;=Okd4P__&u0i~|^fns-ewqH-u_h79
!7`-+$i|g4ITeo`#+Vw2O>M$xV2L7Kd^q%d2YM8$-rm%9T+SIs40nT{-4*!rxF!UCo7H9>eOuDqJa;T0x@w3POzC`^J2`!eAs4uY;w!Qm(HUH9@S~1!V@du(
w?Um;yHK;+M6v}4o&<p<N>P7L%w?Sszm_grgbk9ESI>il4D>+pDIc)nRxxzPCj&-{-TBPd!ZMHWf_7`PAZ`KHi$TQx2oRjD?%a@#?gPUnHrH^;Q@9=oHHkQO
!_Z30U|NtTTAlB^mWq|ot946uQL{&9n%gIe#Jo;TfdDc2<M_L0<#lr4=j!QUhuGOq>t}`@d;^dP!RYIz4LN4P@|d?F#1u0-LG+9hVhkSb+oYG1PEEvUbvr{<
OSIxR0sfS9n8?b{x-|I|_obvK!JZ9|K!Le?#=H917}l^NKQ;uSS;95}T9dYM7+wm{J1hNzl(}?H0;0(D+VF<mr{@+Rh(TI&9G4wEX)?!c>L}2~Zy$_6F98jS
j<g`H@pe+ii5n1lADC}(TqLO$cmqG4-)lsUwDRO9`6Z!0{)r#g_c|b3Tt<XSp<BfUeMXm*5w&$wvQ~ONNC;BC;*KHbuSf+E3?1O;$xY%FyO=)edy;9}_RE`R
8fG^oV)HW_LBUqnX1|SHc4d%lBjo_$ogH$gjw3iZR%m!G7!=prM5Az5YeFLcA=Q_1uhcYO^G)yUuwW9NQfZW@w8Vp{d#N4}#$@V?8Y$t0F+;O~>|_<BdWO7U
M`u&hAR1M^HKhW=0&z+P&{hxT`*~wRVRZk<85av~jbW-AN5bUOQvqxH6WxEPTR5$=5|UFeC{sr=tGR#}KoaQi3LbreYZ#|VAvR{Q81!VcIU-59raY%ycz_&J
IN}Xz(S;#bMwkiIx>0G-l5!uB5J#j%Nek00%K>zhcQYbox#QwIosXpDh@FP6KpoxvF}gHdi|YJH56CPJCx)VmD6{RuYtxKxmV*xU!4rWdY!*ZzkH?HyCLs<j
J4xCm0hRVlKyESgZ*AlO){eW-ZyOssB3TfY#i36!{j*#kD3Fj};EBe!r06_7^oa_6(rvdW!r*6u;ImTx3oZ-Mx9s0U;KX;bl-uIGZ_IVYdk<6RaA@V5HO3&+
^LTIA#!}i6Sr6hp7tFoL`imPF3p4zaVm12a>w||~N!<XXG*%hY#K0nU4N5-yl3Bp<4_(rPf5iV4f*W%tl5E44C{r@snMbLYHAaD~C$oW@GfSD<09d|=fCUsP
82fm}3@B#IlLQW!0o;EAG`1W?`{1eLjyEOsIe|!upYO|>92AtvL`d+se6lDOw@>aSA^4pLAVX|+K#Rs;^4;r7IB6!#&1kStUaCkusw5Q{pT&GWsA!6CM4rk(
xr9qYM*1m_jUb=UM`?fjh#H#w$pupp1ylSCW5S+ui|-D={8pHlupidfryl)El5T8$zFi>#)E?PPi%@6@ae=-1O|@AsG(j_{`#Jn5AU6Z1T5C=+5!NKe_{m+&
d|GYuM8sOmputMru4JQtJ#0Uy8u}dd!^}rXH~f9htBQy=JTH7Bh144R*>XiSg!6|95vM?6k#0SyoMOsbGD9#BFI3toY5ed_R)y$@T_x=kyX!X$-${)4vcZ>n
iXwvQ)Rp!v;qP|_?>C51wq(j+1wi=1C3&)r1#8z|5_rJ&Tkzj=IF&#r55qBQogrE6>BSo@NP@$ekmsk>?le#po;?)>TEdHI{i0(5bf9$}BG5g<b#MddcIClX
MSaCu<Nuo}%nzZKs9@un6QB#qG+i;M3Jgg~E&t0<HxBWe;}$y2ceRSLxcF~4oDUKKtNX+F_qVUMq<)mx^w2T;O>C(*1aFzWE7Hj=lG|T7^IL*_ylm&&zmah{
WGZCvOZKgX!iAPZB{81-Z&-mth?Qxw!+Q~HmRQ;8#mYKFfru}@%)>CuCvT?G0tlpy3qc}Hthzi~SG~NrIUj_NLUL7hBQp8y-WDdtxoR7Q2iF{bA6KN9A;2bB
I|9DF1Rqad3_hef^)(^1&w(OzSp@Q}s)#+MdU#VlEwl<-VUpgws=_kcO)|wPBVS}Xm4oY&G_EcqgO;h{4Zxdsg=yVI^4ja8+lQH?qhw}q=yfzHs;;(cHzA{p
%*Jt8*@D7Rqns?+=SvvGz1DM12VP874CS4{0wCIV3uS}OY!UnRB;q7uYTnN6F2{BU`Qz{z$oLOibvV`QD$S8De_f{?bGmNp79&#lvcV+WvdozW#Y1B-!h84E
ik&fDO3mJI!w2$ksblMlaNt$mtaS<K`nttr2A@-`cJh}O5UegK72v>ExzaAyT)0u@#m2SZrj~IP>KZ674_u7b3qhaSVqCp+%3o)EC4P}Kt+|$jD_9KmsVBX2
S&A2ijN)tUn+ra}?31;YMbtD$EIj~)${xrv)pJPCoRvaOZOS!@kjaI5?qxcN>fqQ`0>;Ag70c#7%ji0f=F58yDtnqX$J9JcRbsrfG%F8mZ{Hm2Jy4hd)SVHK
DSS$G*$Ns{V^5B@<BTeTItro$rxduoz_yuVX$uR1d}!nyiJ%au0A9up{L)v<L^JM$l2u0L8XLH-`gU9{H!fgV9iK#pJiq()Vqs?D$4Rd5`WQ3tqCGrtZruxb
hNLcm`IyQ9jchk$zqRl678XV9)vy`8a0YyZ+=QFMD`6_W5;W5UScpO>f<xPclOW5I9-Eh9o3>1skEHOjfyWy^?*o3U&h@yY&+|Y6h-hAu+lb(?@m;tpJS-lQ
%3qGVmqch~ArijFVOLDK-G{ooxZc<K0yo)1mky<FCH{s;o9*)Px`*y;Kq=anR+)#Z0yfpLNGZ`g*zl29wuyB2{e>_&0harE4bsane--+;UIxcg?0lFOjjW`x
xxHQ1j_?vHuw~D@EmDVaC^oAlKP?Y+xe4<7=!X<1x@TeZ_hU02IM*X-kK}&3kYrE3NkX$1Lm6f{bZA|yoGh!3T&ZLNGE_LukPNTuHDesJZCAM3Myw4u{o-|N
bFST$RwMFBAbpazw*@ugr5eeGxmD>Urt!Y(1t8huqj%p~O%0?bZ&rTmHM)p2{lhzkDBsad^J>7e%7fMiho}87fO;G`Ww<Rj%#(3(fQgDl_z%-gI06qmJAJLb
br<)=ON~b+l&U@jL$|n1m8gpz`03Km`~29m<YJxCkjM`}FsTP#?LDY)1h84C+9lKJK&<jp|3f{+n|q3JRMfceO?(F}b~(JjB#^nkR}<U)K7{xH6lLoR$_$qE
6dL`cKcv^D__tC8q;e)H5u?RgKCqgK9n(6@-ko^*`grVlk<J$MoNNJudFk!jXVe|Daz??=Sy!kP>F-Khy+TYT-_3?ci}>8H2@!S3DwFx1_yaQxEo1tm?wTL9
`Q-kzZ<mHjod;6yYh98y(O2%WFfHreL7@%UZQQQYMn~(517q)Z0+?gD_v|~;OxjO0Fp!uABuAh&q!>M#SYTU<T;40+x%jY*C6UP~hHWO$O00vy@^B>NS`K>F
<~24HXxSHxhrTfG>KOwy&jWoPXhX<Z;bP~!m}0enW5;D*xwLnKxHF4e%Cus|>~%lMS>|=BlxPP{q*ByCD7yJwDAZ#1a@AH^VSVa;SspNI-0LcVmjd?WW_Bw|
zm%BN&gi=^N{9xd<Ote5e}}98T@#qX|6yz)zcZ-O#OG@S&Cm0IJiNf3Da16iiffg`!DGnawf#TH+su(Zs1~z41%sKOWi1mfpSjigd5HoOkIU3oj7I<ks?5-M
9}t>;)0Nm1%fno%vMFPc>0_A;8K~wG@zKe-hdq`(|4m|LA1EELJUa5&OE1@V_F&HWa%iFm^fFWdi8t3N8L54kF9^Ziib$Gd<Jyi17dV?ps8F?e(k#hXeQ!5l
vQb8{{9pJu!y&kKBv#ZJ7B<Ic&bX3buQ8c%O!{`8c7R&i*x`bDCxmfaqs~PQ=w&Y}rm;sJvULfG2@J_ZmFFx~q$yxH8KWcj;OlUChrG8xf$OJ2@x1<x@T>0?
F75Xw8{uEfcygF(M$M3@vjnU~0e4mJD?qV{1(F+W=GX!8N0qxCGD`c+5{Pp1I%XVeQ-gq0%HCvSL%7wW05$9$h&J%B>IWR0@10UZxOb&QI-Jmrs7!Z?IDo^s
AAi8C#5*ky9OT4kgFQ?(NW?hxo68}U)Q5evztW0pBM#muLhIM*AD<a)r-_f{nu8n77eNm|NiqD~#gA2|L^K1`bOM<NyFh^$`nk_B5AfFaG>=#MgY+ICfflbl
q1!bNrIJA15~c^K-y?iWsBfs4UHbDHAv+rkYP=4ymi?$Qi7UusuMUIRHugP$w`)n43d!|Erj#}l$OIA*ZBEqzGC~O~Tf@1=zibkH-k9YYH+ouP2@Eex`lQYP
wcsf%FO|mN>(AU<D`*~do1LA*-burR616i}Wwg^C;5ZGf>K?7R+=XR9x{W>Xc{xHHx)YwGt^)Nnkrh&loMu6hWj~CF2SG7z(>EhW9&O(=CNgHUp0JE5uvqZ&
1H!J-`OTm*CKq+m#}UJy2-L31c&SIhI9{Mr<k1`jNEU?Xp1uO$(l-I?%as$8?d+`PgP;cpkdoyYZc9MJ>=DLhYBP*K?nkicJlt4Y_x*+euMiTm2K1_4d^4Y3
il$ECnUt>1z4syiizW2gbXp^`jK=Hdl?W{EddBZf<G?0~lAIk)VtV!SoGvREIbr2zpWiJS5iiu-(O!er?nP^iC>*Da^Hl_x2f0R5pTa9PFgr%qWsv^A3reP~
-Pe9k+fs$SZw5>$mo%~wm4Kks4yK$9B9xCHSn)rLr@~5_wRZ<>#0GRbycXr5m02HIg>uNG^{<vUdo99%Y(q(K0pC8$z0kn%S?a-NoO(0(y;kx^D%hPl*j}-$
Rrt`3d<BJr9Reg9aRClnz&#@AkHd>E`fa&%ctB>8Z77J5t$&Srf9+SLaL+ySkuHsGnx8003N~p0dROOR#}+`2zwPt3Z!!SQ{^s10pzhcYG;$Mo-e>hL+2M+Z
{#l)XOh}Ulhj!MtwS)mYx}6O9o|)gZJAoOsm||nSFU(94f1%HnWRxx@I9`>>?`LuYkw{lZgIbd?qzcQTs(OCtD!Ip%PM|WvN~(zO?e2)Np#t<Bv;ebN?1agT
yb^eqmv^_UFH_RtKsdz~yy^70#a2#mX$2mtC$}f@L>@uXcemh*k|k1S<%2T6uO8S|9^>%C*r)=bASjg8)^t?Pw-&(+fiCTORY%WiHS?PzfgH9~LGP$~Jjj=|
th6?vWLF;yd~5>JOX~k(<Rt(#$m^b6M(zBuxTDnZV3)*6+IgJ>#alhz3WzYmg)_m!OnpF4Y{75|fT$>2^gksE6FpC_&+L?uX!FDAsW8B%evzXT!shIL8OJhL
iwsDhAu`?YU=xkKeOYO;3-Jj1Fh<#Y*mRl-TW2N&5kkuXxDBw7D6SG)riU>ccZX2lSVy*P9*xKi$X(KL;PTsS=dQ4bntuVy@j;{tUvi7Nd1CnW8%{AS*)Olj
AA?|Xrc_0Kil@ZGrk@Y5cMv*TE1!GT$yvTho1)1=aYUT^Zz~>;Z`>7|0*62#0N4SUhsm-`c^b=5LNu_&<b}s%NOQ<6Zn{e*Tin)1j4CZd_|UBXZuL*J+sg-b
W-WM0k(zX{AvOZpjIdqn7wP0mmjSdn&ETY>dxGcBdxo7`3Nw0NRoU1^BNLQob7(8)HX`6Fb;unIJZ3_#K(_~d-);dz4@kNgww3;aC0TsY?o-*Q?^hlx7x7#n
SKZLs&!EL0>e$eO+3dBC#dad3x`rl<NAX3Xs_t?H=5r$3hSi$w{=bG$f2ycCe==iQw?(ghWj6(0-;M=Fv<nWa3+T8ovx%&g!cbed{wDFBgi+oK>bqYj6~3<>
-^hR*Q#WokrSFKiIi%79j%LS@noxzCEtI<6|LdhtTXER4R@S+ze*>K^rU9)B-l4;^31eghjq<3uQ)`UMs4^BSGBsL_R3J+^;4kR#eiRMc1rbEB^H9nZVSlCZ
F}ga(&xt9l%!vKNk$c8AzUvN(9~Dr<En&<ibcPXc`fUgQNhOZq!J_*BxG99JwQG-u=e%9=a1mq;jvWsz;yV2iNiQPp{xLDAj4bME*WVVfPCc8>_5bf2rQi(2
%&pb`zCwo8Hhlzp!8gKO>b9Gbk6q+W6uClWekS%QRCRikj3;;^uRuYO?|ZK2x*1jSSIFwp%40D15<87W;l?`m&l^{iR0QLwZD}UgdKDYQHQEb%Arm|_M@*f~
KL_ao1#gpM92?M~`u_nfCV(AOAml>#SH|yOCdMwRpkIAKC!bhENYk3Mt>2E_N3b5>(B3g|9G6VzX?fbcqC!k>0!wm$2G#eLVPHl0am{4t2OWy#p68g(tv?Fq
s6>a!y6gvkINf{%-L9Fd^VPSNF_H>)`Uq6px@c=F@;b)_6Ek`ryI|o}D=(~YNjdPn%UTZ|X<h?wCUV3nc(CtkU;EnUqzl^aiAi3Hi=J}S1+a(SU4-Osg8R?*
iG)zK>gNR=FCa>TC(OQEk&r5!9S(fbzUL!2tx?m#%^3VQq(nQkmDQnl&|rX9&u<{p1=x}7&ry<Q<6pg|fI)2Yr`vN!i@`JT16)sS5;fr-w@v^EdC;Ub-9%9a
ojxOnnp(T|Fvz7rBmdVRI@X)@Sxaw3+vDdz%T%>K6t34}qq1Wu{ruu9+AHqXMS#u~O|-htDcNtbi5~Co&BfQVy)FO{`Gw*97B?ouTaRUam7EYyBG;u@&3RU;
216+*d*lL&{6627e%#OKkgaA0^}!BgDrt@)j;~bGKOM7PUNU>kl_L?vtKTFO>vj)_1Z<g^C92n*lpwHc!K^S>JqOy~jbb1$$D=lio?3641q-?1oCJ34Yvl?(
*?S@q0mYAqJyzO+RH`vKgN3^kM{dp6sh>wrIC=h*SGN=*Q2*2xr|>hFwS*q>?m)KA%N=n~YF(nB{j4eDQneK0Dsw5C6lrB1v{PozyHgaH-qgOp{CIm<U@~UM
v$hGV7bWd73Y_hFRZSqu$R4S66++p12;1}+{_9hvYkIG`5E1up%Yb3$C^oZ#Iv0W74(`}%&G^VVz8Y7T4g_V*nsi_}^~-`Ev|_+#u}jw7&)H~d;NI!rNRhgJ
(jX`&1yi~RBg(TO;qn42J-MY|p0gX|Mp+@7oJs4Oddim~&-5EqY4~%;m!y4+v`d}-d4=u<u->NnXl{AZ9b3#&{%N4M-m@0{@%`s#B9ct!285ES*S<Xsx`cyS
EK6MeRVMqia#Qb|wgu_I&1+b^70*!k4F8rCutd@DTY7Df5Q4jKCwiC+WX9@<%lIumE6FiJN<cIaE?%<M>n{_~Sq)qJGLz1uj3ywjJqS2c{VXbcymTfo3>l10
FkJxaZeGvNS1k$}W`0&#Z<oq3m+b+d(nD=-vpX(&(?5B6P-80AgLqs`4mwb#g9lDNLTY+$glk3@bgc-RIUXzBFQ6kseM_M3E9CJz^?pxGt5SC!tJ5N=Zgs$x
N*4J_b|jX@VgXlAS4J{U*V?!t#+nhnF!wpQP}xqjQKE3VXqw;HHEzzobOLL`tJ@<L#h?yIo`ya!O;0$r>wEuza~(=+1VuoN>`1K#-DWGQCpf(<S3ZOmo#>-y
;2psbeXD_QaJIw+oJ<F;_4u*Vx}$`f5mI+trPtsh#{{S>J6s9I&S>Nz^&@*8?<A}BD2E8yMB8pp3op$TgpYA`Uyh;n6yk29;9mnJL6=S50})Cz4yQAHMNIYr
jhKiYm=5KM_GLTU*}Jc<P43W-S>4>Z?c&(q$FSjh*mf+aVQw(5Z0<Q5Y1m>!7i0%iV)EGuS+Pr6soX((>u^ePw0?q=R&ChgI4l^pPOO6G*c+St`#OS`wml*-
M?B9qc*+eN$C~2NTJxI)DVsZ8pSYDI<AQdZC=nT1P<db_4xk2_(?nTbEo2-o(7^6@3lLWdWG`T4S!N<{^5{Bje4C|E8nvOD3;@I<+FIeyGUXf-_hbqHfsu(e
ru#Gv;d4>ls?|-ZK#&DkeN8p^mk#CL0EZ_rc@p<dYfweK$rR2Q4=XRtwRKEvYKY9ft{zLcH*m6%swc`J$P*!}o9}G{D#%=@##t%=s^pWH-OT7>DZVFcTaayn
V28HDlNzc5eOu<8h>NfBL&D&{@yxHDjSNp)JOH$n@_KQon^K(UUYx3P=A5zVIvys2&Rv6Q2p?Rmn3;9Ia^Q5MT>%}_C?6b})FEC<11iES3xQP!=c+>p!$Xn<
Ygo1l7agf?&oaM4TF?KBo{vhl2$A00;G_uFdooJbI=m=cun2~D6h&5_4+!8g?*sPEXZjjxH)Lhp?<zEhuT9|Gullg$)^yP?%I0eb5tuzFUXGYXA2~c**tEMB
TWn^1fL}fln{3V$hb?)KD{_nB4dIcqUNxoIZMHk>&^>_;MBaTUsGKg}Vo=u@{f>-&gr!{qa0l&dMFw^9!WLG8j1>0WDT^DG01f10NIc_Emrpe3Wuf1RIuCal
(<A0{CXp6CE13td7=V22Eurf3)g#>VGorsEh58385!1v1p3XpPWOVp3-?y!~E%I;`L^(-(FGXHyxL|%T8x|TRDViwzwMWb`+zG5cnJaB~Dq7N6d5xwuH7v8K
r^xr9fV<hSJW@#SNI7|j@u0UY3Z;I^JI=SGVxBr&$(osR&V-7eA{Kkn+=bT;M1Y045g|*Bm>OqCTFeD(aJU3oFaHG%uo0X4dnnQ2km6)ku|#PJjKR>PtkOK-
M6OU1dv`dW`FlX9Phe?H7qYgO3M&nW5s7jNpox<Va2po9sVlA>S$X(v=m#0e#IBk4^@YOow*!`4Ja_%LmRGK+#R5f(th2CT5jrPVnJZ%KkzLW=HZv34qIj&X
Vf*$Fx}?=1Wv14w0`H<{5gxu1!k>{1Uizpra&ptwrg!N^D{C8rEZH|IH^U|d_Cr;c7)>6?S5oZ7sp4@H`LA_zvZIE!Zy!$=kXVQG97Vbj7o|>PAc$*)Tao_c
EIU+{hZO4uk;qPgZztJ8<hIN^FO35T1E|sFq1s(So@sawae6(xU9n(N=9ew+f-`6HPu2W5G2^);>3j+?CT<jLP|of@H(nVDJSWpQ3T#pi&0uhh;>q)px(-JU
)f*i;{FC)#-N4+zmO!H7(<PMkZiLgsPy!LC1hrIux{)N_F1(yn)}IW~2<CBLem-mkFAp=-sbky4SOswSAT;j+MbNlul&gtfV~ZDJ{jwnZU1#R=Qn1+KJs{Gn
bY9D~NeC|I!ZzW=9P*HNY7){AxH7&c{P>M#CYvlDgJ8y!F_(+tyr8*%d3y{?S~w@n>V;Hn1360s264etAdObT7N3sc<#xeIS;6Z9>!j>-YvFQU5I#ZtN*&Z=
F17!k^nk1j&CaSpGJF1puVTFNr8}V&$H8ZSIo6uJ0%Q)O)j#2r+SawO!%9Q5_$A-ASHeEoRW7oDmSWk4N>Mb)`JGlcQ98_8dQXcxlZc+L7E=3CI@84~R`9Ud
fHO4lcXWSo9~4~a39LJy&w}L0^oFy9sS9Z)3>p;eV!NJ)lSFR=u_&C0BbU;=Bv?Q3cBiTB>kiQ}M@>7t_!Jj_p?*6$mv@MzrN~iP!NP;j7mhORuky+p>}9_9
R*OR3UE0$D;1U`T=ImZ|P_C&Z9#@U%E4~5*W-~+<Ji3r$)*0BM<(NkwGrx(vDvPG^o)m17nE<?TfAvWu%g~5PLsJ9BopSeFqck{vUA?|x(ahf^#Y-t)Pq#~c
dCnzHg=i_POA$T13Vh}2tS43V-6F<E*l!36B*z(E;Z+b&J0Zo=S#Owi#Q&aR{!JT*Go7j{dLq@`NR0I@*ekaQVk9jKHenE}cR&c7*gLUZ16?D<TCwkz%~6>F
7=X3EFu*-4SNHOL%OxWoWbg`S?DBu0w7SWko)QIKtGp<(oT{=bqxOj6)aHRU><<FG=leaKm!D+xAT{Hp^xlnr6=gW9@yUwIXBJf9F{_1@It>xdo3W6=&g>t2
&!tG1kR$?bKH4+AFEDIfHH3b_NbS8|L}seffvk<Q>c8v9J$a+zU+d;I7#Jlda+-NBK#MmOzuPCH6@-74Fg5;8VDsT`&k?{vIcU0N&)B*0hQIPnYQiA;AV<)}
a-b-T7H(-@e|O(KHr8p-*OEoenqOMKN%X7?{BYbOEkAU0`RIurj3~kT2o!SB#|f490g2+>2gM>bYcVP0o3>fX@*~};1Dh;O3U|bamOOBR3<Aj}JYf7L*vDD9
WKjF*uU`7L9aX5QY@3iBdZm#zIT6W4+EO!rOWL)Y1u>lX3GY&vT@7IX?X+c<5?@)0VX2?i-|6Md>WY@pJ2>v7rWBLb1O-kr#b3N_P>#-a*zaHxUaVJYluG%T
8aYQQe;c?zbi*h@hSYW4=^iHHIj63}?<P5&lOSik{%Q=Th6OO4XoK%5G8gLOb4>T2rqfi12^g}-r3~~gyTfqx5FF4|bml`p+<3)Pkr-Be_iQ1Gx`R)NP!eY^
srD;mDOSUguabPx#l4=_jh4xmxY%Hg0hZoG6m@U^Ir{7?p_aZl0rn%a&6Opj?*R92@^7-th8_JRfoQvOFiOIh$}0a|+tslpokRL=3|o{mHXv<$3Pxth*<6%4
QdKO{JSC@Eh~8l6ATS)R^&a#T;I?xq(VmXm5thz|Md=9_KUr~mOuHt-e40O3I~RfvkDbZ9h9a{Yfy0h7Sd+XDY(2M4{j)ss6eR!ov!k(TDn_?x&G?Dn00P*X
G=D=Xt5$Mxs3d*cDUQ9d+*^0wqoH#FEHPJJj?AJ@*~kc8Shi8p0)?@%h#Y@T0gb*#u+e#X-gy6kDixDX#V6jsN$XfF$%EB1SS!IIfn@1G4eLdg>|Z9hTEOrn
-o=Cq8!I-ph0Xu#!QZ?_${90gnM+oy`bw?cpq5#ZL3LdP)oHNCWwVML*Og9!RR7CZ5m3(U=GQW@)xN~f3XmRMI%Qm$Ysmlb&$z;Eckry?;o0>8?*O=jT)Ihj
wm73!2nrHYhyNW5N(zi;U^}6#C48fA@_E%>t$)7be6^jmK^^SiBZ;-(sn-k3c?BM~^N#y-F%>t`O4Crw9d6Q>fZ5)DP^G?dq#X06v{!%z1Ns>ii3PKPebBYJ
D5g*Kfr1y>UFwAk9*xl}DI(5ESTEADRz7YYBV5Y%P)^p=GP-H*WhQd_jSv>Ata1YRRZTg79ru`;(5c$KUt<D2|GIW8A++)-ihKsWo8<l0ZcE!qE1$HKLGwE^
BphgUi{MElKt8jBX*oU1>aN?`e=H>37+La%DFbDz+?Vc*@%8q2GXmMljLSR;xVE@@N#sg?niZ^+rwjTlQgjtRT7YfKqt;K^Yg9i0rMWiIf!FLq+Vp3LaM*3U
w;SkGom`dhEc27?7>Y~L#Xb_uh=(VU@?w2J*INpv&di_9;dgvI)ZEwyk880K5l#LZd9X-9oG&a*qQ=W%Rg~SMg{oTHX|GQ>66(HciZN%A#{m+E2T*5G1m}T%
E~~fDIlNc3my6iZ<v8xEkCj+ss{AfrZ<sC{eY-F+Qh{~ss}$S^W5pdno!9m4N;xC3N&&~=eL98HDH#A4SyYzzVY9d2$)ztR;_xi)c_?P?o$(Xc1brvEp7>ja
(cyQDe9kq`?4_>Yj`pKG%^P^+vR+PWu-M-zMz`1w-93sq@KlnH2PUG;*nzvD;wJn{K*Y;Y!G)GGH?jt*<YC}kgfzTikynOfUf2(@gLZMw$StTv2x<|tXJeta
3srmz!Y>3gOWB^%G*r+QQr|=d35^sQID5g0V#VTlG5YNs2NR`j9ong7!cwgGDc7bc6J-kGSgZ2XoMn{pD-GRq2zoFNdE;7@mpZ(;*+#^-y0Zr9;RZzL(iglH
Gzqk5&+5;}bLOJ6T_NKh(pGERO+6GL!zg1;(2;cZE}N4T?R4J0pg0X)2A53x*U{vD!P>3ZNtqz@*wSlEOzbxJ@7)tJDwjvY2`*Sw?TG?QzDLJafii0mx4EZE
Lm%LZq0iQ*4-icb=p?QGjc)Nf0K)pjvg2Z!v{>os0db7zbDdA38ED|Y^kOZ>*(RaTn!*BUWCwQYgu^4RNO~}x(pMZgQUt7iaczE0m`di=esJQzw2`codTC_w
x?&lXdJM0*lurtmeSp>kpVVUAFnLCE+u(J*)Xdwfg{>}AQpgVyC*XwBxGbp9ZQS<;Bu)<Z49I&E?*wyn3>|O%i7%(_TP~)M&}N^Yf1}Pi9Ar%QCL4P|U&;5R
#%bw)Mk|@IV|0$ZUm#C{`8i6LpZapPzDhZCrG9j7<oZldB}7wQ%m54f;KZ+Jd!3?T&9eYd8`SNd>_|0Y{ufI&LOVir9(VNf<^5>=!K*<d=p_n=TkIo#*8RTN
^+*%w4-3#CyCM-a`~%1(J9EuBS!#KyUMqNnfFqkqSoc@JQ{=q%;(UW&<}R$#KmQp5{xto)v%K8=z;|)J#)JfGIY>>*Jz{1a;M<jIUC`hY1-k0#AcBCXUvh3O
4B(%Wp6(4vv-y@rsKaVCHND7oRZoMGO#!E;E4S@_;*GofTZ9q|t1zy?%)AEIa&?pLuJXonKmQd7-wz#@<a$<Zf~w0TnP@dx4?7454lZj1uY*4@G1Y<58aHf<
9W8`uhbZ*3<~#Cy{B;$cHVh({c;H>cj2|%sdO%$#O)ejfmeia*?N1hkQ-1UD!aim{o4*~2HY7)19QZ}y{R5CN@k1$APwqEiQ!wb#mt|%dQ+ssgdv#QMSNxm@
z@P3}6;J|hZJI%8m7SVG7{G7Jg@>8-Mh_z9X#_ti25+DMX2XTnj<aaH$VGvffR2@{EFZ`(*#q?nN9|YxGAKwT6s^!k!4jJ^UmtDf%v94?T(ebS*$Yio0bqZT
FSJ*l!=A8$EPW1?NUq6D88>x+gw|~9P0dgu>oV2Vh6a*pdKNY1lgx=9r_U8-Zq-&dJ*3iex$h1#wxBY>u%6kEbh#QLTOLVKh%)t_EfVOxBx>wlK;<RSg;p31
Z@l@dOcyIfk{_jw*Dt-r_gi`!1=#Gd;1Ikbxw>zeC6ZNRm%6%`6X!t&U@y-%_L$s>>ZLJEqi#l^na5e)-QH^gl*iWNL10=h>f$xDA-R9pDnMiCH%FYT^PbCX
MnCQETmGY+^bgfObBXu*c*1@X;uYI{+)IiywJhMc<Zyk~KoC;Bs2)eF(h}s&JjIn9LPOG%AgRpJrEWvpWI3v#E)J$(hkRgp5=PB6iQ8|Hh){ooL|||B$@s_$
M>2TKL1mb#Mz?+;%zr?(nO$5ES^UhdkEXHODyJvm<%M&3pCp0-Klhae5spVeI(YcZ-&G8=tL>t1abXUvNK-gj*@A|@6_}>oQYhMO!@5h8sm9O4ipD(*kvVru
<{%aE?c_qY>E$Kd;TT}c!<bnmP4Q)gYto@DxAquD&P3)zFoDoKR$B&p9FFN{(_8qBbf<L!q4ZR`J-%d59wqAkj_`+QRA!OpCGRCx0)6&jqM=dwf#ze^lSDW|
X?qynUzd}`^$|Sqc-BrBS0K)-=F^*PM%Joi)aP!IfVoP^&?YF47(w8g@n-hz3iYz{Vx^I^v6BY=DVM!GXwk=$Vvi5ze$v%;L_gM43x)T%V=!5IYorUc`z_)I
EV&+5`BNfeu`wu+w=@7!d%n*tB2MB)xJ3<?Ch6KWc(W(|Kr)*MVVY1l9i?5e9Lss(We^8Pa4eo$G3sBU#7&!;US&QkuXX%cjc{Db&xfRlu0vvnI{>O`X&l!w
f;3hc6`$A!@YhYdS4GNSw+nnX(Qnk&L^n7ezzT-mG0r3r$<REV?3X-HO{!YKj1JAoeI72dw(CRXnW0%{PVM?8q!g5Xw02{-yd^GB)0KtoO=^Yd0c&Vmz!H7v
JgR->D-s)`vCfcIK5+J_@qq*rf_C8Wde}2q8sn@8po&*m*YG*VzXKPaebR&P+;ZK8KH%+~2u$J;Vdje<zl9L6<<2A~4U>qlLV7ks9CL2fWPQw$29rfenp*fu
qns)fVmiYVfx3V>n1-s@=3d5~4#8pc8Vz&bouYGK%E=QeeAtw+{+6F?7s>kCIRD{4ESIh4kYBPBg{m>-2$}oy{Oe?s%(})QQ5rI6a$=+Xz%)?lW^5g)_6hlI
X$s0rfflezI!no;n!4D2@ERJB#CVLzI3dAgJnN+Q@A)Cf2i!ZYh8Q+;i=L%!K|tzFO$2?E9dqYeN)}Lu+Vh_`2A9ILCG&8<L_NbW=n$T@9=a4BK~zZ`;>a=e
)PC)Cw0WpAvpdf3wW@#sFMuqw#cKCDze^hCJl=e7DHg@fOSen<_1-$tqCD*0Sk(t{pLc3KvDy7kFaT~^A3ufp^oDG6&ROj&6^9fwe_7YteUcaCf1LA=AxFiX
TB9W6rh@jjD9cI&2h~!;c}N?QqAq}|wKJ27z;chC9wv_E6M48ZXs`|R5sJ}XL)Z)ukk1cvEgEiprGVy~i)KhpV_>s%*I3q8K$yB0Js6|#qHU>is+k`(QjZ1`
CD2q!*~3I?;X1+@pB(#V88nLQ)5I>8dwNnzoKdm7tHH=u&g0>>Rf<QF%q~>;a>ZNzApIPloaij@M_Df(nNG9ADF&3G7(d;xYdf|vZ4@KPcV`g-BUgnZMMyUf
1dByz63&qD{*>R~auLFH%eb2*t$jM{rgtC{B5;YA!p~^;G@-WU`C*cpH=)SVjXao^?4d#dCQ+F#3+>fpMimv=V|$`0eRc2l!LlyW;P)R|L6Y0!tVS~c4?3``
d-}zNyD#~)<x)ACauA!`&3SFVd|7ra#H|{__242G*1(H%Bjn9;?67HRj0fshiYpLqnU{Gp2OYaU6#|0Fl9cN-de)N!hxYXCyWr1pA5vZ3E#|8rINpS>|D8P@
Zz-=<QwyZ{Pr?kHgs#M69tONE!m&m)m&>O7*HX_|C6m_vG?&cHk)Dl%%%Jj#dP0kTK`StO)w2R^ZL#y<Xnt7P0`INpKlwU;a7SzbNdl_}5+&VFeWS3adtt+?
4d%;kQB2HW{s2dNfur8RbGe7_g^p5wpc1$-A~a1;L`WGnMl3ZaIkfj}`BD%tnv=bd$~MICN7ZG}jv*X##O3FwtzMZ>5g|&aP0M25{#7v(DwTRR`6NC`3F~D=
rE$+xGCHsHku)$0Hm6Dh*G*yTB$1%-5~OVv{}TjxyV*P}Bd(sQ$@v=(bFKTsM8>m?^du;2wh93aV-FETqH)|2CtBLmP~O^MHM^_AtAm%Ertx@|i}iwr{M5JH
2Pi(V>-UJmKc8HEkYaJhlG~72u>@W@)iX=XowNz(k>MUMyEFw_h;AsAev(Nj;A-z!%wxh&v_F1F;&~;%*JLK-43L^i^N|B10&pRex54H$ZuoD?0ld)-z<RFR
L)tZpmWGRpY&ea$ytm>ekHtnP9!s3GU`7$gm`%#6pH&$iBAcVp55V3=yX#)^K%nUpv{dksAVvJjB7%`q&g@jzy-9pAPKuPK(~@@YA2bj?rG4>ymu(6``78nz
%YPy0Okt^>=3g<o3>Or~MtOmH7V%>GWCAcVdGTE`<N}fGkw7X3U_PV;Rb=m+kXt<`tj@8WVF@~$;vjnOHLE8nSX6Dcr1CQA7_w>1&n6mfJjD7HelPyemf3>n
RyvpiL&_+5*WQ-w=s)Ll7&|5XI9*qGx_X|YDiN!n2v;&p<7+?0gD}5UmI-6Zv*6{jB7dnA{UU3lQAN?Srl7L@A6HodJzM!vmTs-zyP2{n_v-XkSy<sl=h!Z&
ReBrfFXgOPqv)Q9oauFg7;+EEz|HKe^5E1|!%%1>56Q90gzP)j|2O6e?*56#?rM{Lzu45Fpkd+vQRW#3e^Zt^Gy2CVdw8FEn@DPMvsN~v&3^H6E4M?AK_g7B
FjH7mIyLSEx9>Xx70Ff^bt<9d00*i`OkI}h;+JG?4}({0Fs0$la1V+?FUsl*c>Z}T8H_06nW2>u@bnCiu6fer*17vJUp6kojxoWG?okLJj#KI0=?`pmH;z&T
6c3*eukkJ*AwbmcWyqX&k!uc;X&t<FUYRuS3Y*p%#8pCmy-7S{4s6damljE_qU~_b^B|!5^iBLZwzTM9OIJeqGTTX`_zY%>%3&)jj3FS>KUz%IwZDT5oG+)Y
;?oR=v8;bDhH--Sl9pc^v7wh_?s1Fmd>{1jQ)!mYS>;c;<?eGg#=M3zW%e(xAW5ZyUfmwA0}ol1gy<+$gyFVaW&$t^*-UnVUA1m*u36^z-=*%3^OozL27?o}
@Ow=18CAMWU2#hDD|uu&Brt?t0?$o1g^yv<akFOK@U67}6S+ull--C+Xf-dTTkn70xtphJ`R>O5oJ{U6En%U6<06x6j4IlBmWw%qJ=;aZ7Pf($S)U;XLMi)H
;8vh+<^t|L8VTg$SKL=)HXU8*93If|`d&nSeDRJkevm7^`KJzR%=B#!fgkB^mWZVLPdGz+q8<;q8mPU}$;Z@y5uHWed5lB>RX+tyML(8yHo`*?oNgBXG8ROK
37oK^-mC43u_R*ZZvae^=g``C6mveVlp=wLQhRh-mgddS+b=F8#LA!^sE;cm^0ZKYEagdcy(5e-@AN+=N;8C>E@pW{3b<~c(MfXItl`RW^xayonk4q&yIbQN
K|(Grhf+{m6cd%pvr(=62CU8_MWW@4`SGl>N?~V;Koc#nV^rtMp`RPy%d}NC{YT`Bn1hqC%PK~q`wXb^M{*Q?mlE||EJCC75eT2Nk!Xw250lyv4#}SV3!?^X
vfpk(PNekli8FVDU0IRT>Y6pJP!|fr-j$fuGRpXwIK=3U2MZ*I%<eG^w;^$1;2CG_F+G+u{_f%a@-lgRiOvO$3i<y%?xqxE&anC%_-)!Ljz=}no&vF9<YjyM
d53u(rPk!1D%>7xk`4ozM^R&p!A-TzFid5%Dgp!g<D}lYTh<p_H34r+L@^bDV<|<H8BoM%_4g>QbJ>ZOdB=TWg?GDL{`2+Mw{PUcnD?~4B)q&M?^f>|1I2Pl
`9n!bxx`k8_)SK#dU)n5iE7JOL2c>C9d;?~1~l@i)YEfR9)0Zht%Dnd_eje=IWxzU2K`aASHUt&J)gU}?6Ll21thZ8`f5Sjc(MAfw95AT4=>%qgZtm(Z2kiu
v!Gmo8hBj636)txYK}=6zBqGhZqENV*!L?`hW4lhOJt4Cov#~_B50~O0?)nSLcqU}aphUY6kv7>D?B3bx^1}7iIYbNO-fz&c6q>xe#1IGFFKd_PtLax&VU=+
e^IZadycUmEF4~K{{XnY*W!9uJ&yZNzK9L27o4x~>L_(=9akDg98ct((vie}u1G<MmyUdAMT@IFXxl*WywbYV=~JCkc_W`StuM6$@5|`m)+8BLNIWh26Pqmb
2Uw5dj<L7>WdneaU7<NyAlLqqX8wo=q+*~5&63F1132H((y0We(IDBxjTIorZvyGhsi+Npi<+1kbK=#9731-yMrR8&3uA<6DH};<lm#DxA}S76YlN>_00000
_~Cggv4S9*00G(V0_e#Lm>iPfvBYQl0ssI200dcD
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
