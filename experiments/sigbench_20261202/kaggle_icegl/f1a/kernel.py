#!/usr/bin/env python
"""sigbench_20261202: ICE+GL scores for bench candidates (shard f1a, CPU).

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
SHARD = 'f1a'
BUDGET_S = float(36000)
THREADS = int(2)
N_ROWS = int(8095)
INSTR = ['timsTOF', 'Orbitrap', 'QTOF', 'IT', 'QQQ', 'other']
WORK = '/kaggle/working'
SUMMARY = dict(shard=SHARD, budget_s=BUDGET_S, threads=THREADS, n_rows=N_ROWS)


def log(*a):
    print(f'[{time.time() - T0:8.1f}s]', *a, flush=True)


def save_summary():
    SUMMARY['seconds'] = round(time.time() - T0, 1)
    json.dump(SUMMARY, open(f'{WORK}/summary.json', 'w'), indent=1, default=str)


ROWS_B85 = '''
{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;`Zmfpj`km0sI<c%<eE8(1gY|#kaEX=)D0@?!;Hr{t0>q;HV3nEwH^vH__P2-4KbY`6~qP;HtboP6?jF5)m2OMA$;r
he#*(9^xK`4P{%>GS$v0-Kgz}cRe)4T(}gPlM4%Y{+R<j2dj*4v@aGM+p5nuG$AC@!Y3$8g3~*AM$FI#0thm`-JViH9LtC(5sNKoH9q8RAb&J;3?q9G1qWub
H1q%CWBL~)%aD6H?CHCI3`}LdZVup#rQM~Y)Na;cgyEWC$i*a8`8@(b+1%Qpx>%#!nsE0{PkGKM7_->B?7A~9=N4!d)&P^cp+&W7@IB4*Fm9qN#|B=+a=5wP
75Iaz^2<a_D&D!qWan<nn#E*b`&6ZrlWYIBz@`{@JDO3J<G$m-S1U?xYu13EoNjP3`W6^a*{#-ldosBn=d<ivW#1D6VDAz(^9*CibMjxra2)uTJSw<lU3IY^
eI@(FWjg1dAEmth9bV^Dnp3oGa&*US2c=$U#)?p!)wcJseO=yT9K%*YJu#*9YCyz0_J7K6#lb--0`!fY(GCXJaTfu}0BVWwp{fSjNG36hi<oZx-U5zzJ2DfC
-%khA4ZR9?(xvoQhX8=M^bJ6!zDCI*ya$TmB9jiyHWX}acv9ajo;-nh*F@JwSPY2mr)d00&nV9HFv{A30=6xin#*R6YS&F#tLd9Oy4q5*x~SAEE%H4QHY}6|
HYS$5+U_b*6L%oXY?$-f+I?d)p0Bp?M3-z5gx)DnE`m4|398`%X19fL{hmGQa@KMlG5bUOI}|J^=!V*J=+`7ImHz1Wu#c>Do7(8|kTeDs<a|eE`n~`_J&SK1
Ra`zzcs@R;+J32+H24gKR%!%~)4mmErtC$@O+8L@_HZZb^+di{oqz!b5$qjE8`y{M0^QT7R(L^NCI@c|3nBbNhLhdA!uT49q+Y@++@=zbLN{Bf9g8m(ndZgk
K^NjtBn&RSHkacqml=KL?swYDVyob7GwQ`p5@=_Cii7{7(U8^QYsl4kxfPDaS<>4W9%!utj3(MKi#%whV~Bc&(5UXSXF&g*NzAuZm!m!r9n)Kxx+s;bIxlVU
(R1iXzCbq^N|Gac-kW*!cvKZAU;B~r`s(=HP=1L#zEfmD9{n-~2hUH$!~outkSm@Wwe^N4&`u;H$OECl-eYe~?UKReH1~)$H%9!%@sFdrAkZaw3(51iZ`0IX
p=s-n6!<;)EotOfVNJqcbjg;g2Q^yq^fdGks3=(gG7dA1!UsDNiIodtBfnL`l(<!IoE;O(f)BxQDtN1txKqyn{WgEp(8Eb_p)0J;W3tlkeITVze_oIB$}`#j
?AX{(7lYnZs!Ig<H5V{h7gf?A0XxPq<v~=?Q9Y0#s)zhSlz7TmqQm|oUQ2RwaJ9HFF+Sy;A9-!y-1uF{$Rh!VQ>yXi$nj4C^`)_cb^YVmb0i(Ohg_Q3$$dQo
stA?|=Kb2-Jv;91@Gc27(%x>_q=~!n@N?2S^%9zU%4h6Ywgh!VxLZ&6bzPuWb&gnvf5vMm&0y+!Tr%=Ss~lE+usl-7C{;&h_-~Slv3tY^EfyB!)_itj$h$yI
!S&sRq9GmW(@aWEXs>fIG9cibRM}dym-NjH>E4$y^gnbCtpRqLoASgx{Om=ryAoPlGVNn((7l1<2&YGNRWr=1dxcnrqSuqzLhRSW^)ls-%(5kzKWE{!G_tfH
SK*%_Is21!##9gAA_Y-~cb1edJk=jnk|hZ2#V+cohFx=2itQo^D2)jL&Rl0F<Az^R4kReFytnStxWK+3xF}@Y{yj-NA<ws*uE7w8#9U%KKOkG1Z8w{V>TvKP
n;qCge*otTm2OenNO#^y`{3s>MqKDz!WCuQ7TUE%Oy`Ml0#<YP_iieWB%%6{MWfIoA<DuHIo^mSAhSDl(t|YcMuDTUuSzMpsqPVUjkXOcga}2W6%m*W(j#%~
y$jTNE`X>8rQDJ<lhIjX=y_RT9~`kmOdfxPi@34sCfFn5Gr43<tItd2{`fH95bA8g%v1F~$GBm$UVdTaN9}l@acD?Hu>6EQ9urczR_c5M?#zNSj0N5GQoK&Q
rLlgj%t#ta|J*4A_~>VF*+S{6=cC{)7ba=u(NHQG60bs-1HeZnr_2Hby*Ne#{`dGYVQD~8I^Q;kqKZ++1>4kEOSkyGYGk$t;L@ct`N6{It(t~b0l&6l`}|pY
>f{%<D54v8GUMiNdzU}*{A!f{rnXY+B8^VRef0e8bJyoy%mJ5M$drD%lI*F{0HJZ(IgB7fZjvPWA%Ype#zjv2Rwa7jTFGx6h&$q$)|Z7)z6u-E&-gA=X~|>Z
@#jo)^pv85Kgu)r<T5#S^;6&1!P`Po@Hs#yzhU1~&0rb0BJg@K_E~xoBljFt16=PF)&|MB>HD82PqhT4<Wwhq%VC?V73m{k7H^tK>Sv|DoTD#$TCx9cZ#MAZ
{5rDIC}393@|H$uMHp?$>2ismyjF^CKELiZC=>PHAh!24k9Ut1Om?U!uVh~18dOjodj22-DP&*@Lh-RB!Dw4*^tYLFaQu$Mm;~0Yj7h8aspl1e@&7Z-gfLG(
k&;4ym;cE%Y0%2+3&0(*j5MDT)(=^9*@WmdbPeDUJIM}=;7DFXarLj|YP!crKQdzB?Dfug;5=`*{3<Obxxmw<V^^!nHHt%b5EpFqq+j8|Wskz#5C$Fk!3_t?
^B+UngK{K0d8QBK-x|~;H6$t#gHNXK{jobp?drKswhI6yCEXl?_u}bLkC5Uw5opMvgIc)NJMEEb#=uAaPd3s&G5b;7D#9F2mPNry0MvUE48ijWL4W#Nl`aNQ
c!#|<#*SKmhu`xJX~q&T|BBVrY>b~KR+C_|rCZI99auObQf@&`chSvK=>qb0F&)*;%QnAntOW;+$oyZEP@{XTnGoYUuK~PqPyGA~pa`cD$+q-n(NP9JR-k{f
oTa4xNv0$aQd!xbZso-B)5Y$jG|*G)Ad^@+p4re~@)VBTk5ryjE2gHw-<lU$LDX&Hot2e?aq1+$NvccG)i~L!*@TESvlD2m;HBw8M>pZBpJJ9or&{$nSEd*T
<`7$juKV{EaGcDus21(I`1GITDS{d-cJz_y9K&CD&3Yqz9Y9)aE}?{Fb{r!S!e<c}2O+3y%-n=<@6zs|59B&Hcwgg+9}?EhSrDEt`JvM*$sF|nCo|Q;?!C#^
$JADR-AEb}H)LY7QW>KS4)lDTlAU8tKG6w-n755;L2)8rt3)MgR9Ru29&7rV_*{j#4AQn(kPusYl5f|yN-J<KLf0KHo{b7(Wh%#PMm$BEup{YsdK*vRE<5Wp
=Z?hzJomCf+Bv2x!n<EF+LgSk6`*~+L_FC7N90)5hw-qGdgzDfFz%65mc<U79a>rH;9>d(7Q?EEju(%Et%1vd*6CUUJ3|b7Z~IWFGvovTC)#Eeyu+ZH7_3co
w(QWTieF4=FtS{mW%s`|E#8&OdaWqKO)$rXm%3>%1HC&=oCmIqUb9Cr#4cy*kIyh<-;6rP-()=(_}h4O;>pio%^g6BKIs}j`FAT}`)Cl)Zok+n<TvoLJIi9M
6_^_CMw<{M8@RydRcAgMdzk+Wrv|Ccjip`8;N)wmq#|YhtyC@~j{+>v5wG|4dbmf<zRNn;lI583`aC}2vWv4+&9R<j%IH^Iwc`jK7{JUa=Y|2V)R6ccEcG5r
&w8C)B@qIaQ$J7_=hZ!Smg(gG?9i)CmcCYfLCT-QOpD#cC91wZtMb@{wGkgFN%^z074;(q`b{h?xKFlZkV>Klb(F^0pO#0;FU8_M*o+6f<gI8@KUwl)xAM1@
f8UINKb?II`BiQ40koD(?~#xAbT6AQ6%ojT*=5c|dHP2S?E=_b#=f{0o|?X2C@P%2_a&S!_PRdl_lY&GWFaC!3@%&9Qub^&Yb7+n1DWC~Gv1ejSuYchMrvCd
&+F6^6<e!Lm5cAS>k~$zlS1T<pdrx041Ha0>lud&TN)&d-DY+ySVvNPm=b2yd(zHB#Wo?SnFoL`zdF(ZOM}=Vr3_p`#rU;1WN*+_Kr{dWW%#<dwaa>`6jQv}
NRe##Q^epq_o%XjVl||l!}54cm7JA6x47W#ulaOI^ou^g^HLAvms&rXvaf$KlNu}(Hc5U5o6BL#P3;V+0H<rmM|WV6$g_ge6N8a^3<5UU1zXP~2wy#T4>T|9
O$As_SHYW`3o1?b(M6^kn@g1GM6!ykn<M=-@9iH^H4_zumsqhasX1#f`7a0<14DS?A}mjo19J#)PpURmo6g%Wktto~>8OOr1^0s%@)3v#Dgo>NAQ407#bCF4
OjX~HdD4aF@zUs*Hz-|HERNh)B+avF<3k{Y4d^!oAuZMdg~y)h5dS&;j16@MkG%WQV}AM?Y^|HjVGJLCW)q7BSR;Cih!~*rL~uUm2jmR}?S@QxK88%KqeL4T
keoR`K1wUkPihxB%w&uFzDl-SmEK9oz$W=_9CbYx@0XT+yvwH_Mj)B6LV+#3v)ZozCXUh>fhoP^6y9w-muiDrQ`;1$SQ|0ZO1w<#fE+w3rP~cm#sS#>yaN5m
PdrGq+8nS(eE2N;IClaR%bxLczrb&&QX{C{_CE>-m<|(C0${uaDgs6FEY5iaEK;E%VMIS%Ekpb&#NZB?z>>If-%$7fP5=4uxJglO-d1>Rz$VAOl9+tCsEJ0%
p9TqTc;4D)VU&<$hbyZRSu0f=4pqKuJuZJ$3ZRP%wi;yP?A0CLs^Q)~homPuI*hvl@Ij5jBmm}){C(X{yl#wbJ;9{a=;0~LU)`VI<3(tLs`XtkBYROU7E7;y
dt+FZr34khLP=BdQTbt}*~DW1Q$)r(0Xx8mSY*fjz5qCvQ$U?xU<R^{Z9G(ET98D<9lvxBYKBoUOt{m&rIkQ=8-uALaGj;ivi9QX05T9Vg#0=`T>M)PCcsu*
R`A{R5hY*!7nym18&n#k^*YH%O}#LYe7bVT|JMk=7bWOt0nWA*!b!6>ro@##re3OAYCJJeVB)jPaW#xbtc0!#OhnAV5W>2c0xPUcvRN&Fr$7{snR6@u=)7M2
L&iPty@4c_)G0#?I2hg?U(SE_$qQp};R@#WzM}q}z3;#0_w8Bt<P+~(CYKYZJVDP!obZ`V5Osne9*ddxZ@>C|EZI>?4lBmV?Atw-BlNq$pK~Rch34i1&Qp7E
7uMCu*9wh&xn`J7`~8=Fz9)#t%*}Qt*=H0DP#0?1p0uxw$IuKbhCnVN)D75QZm&D7`A0tIN@<mPiy(=l*4KK2HJoC7#UJWo{<CSK$Nns|m6{2)+TJ$jr`uZ*
6Tcq+Y`5A?yEvTQt!=hKml{c;{*+=pyRWExviCVwJP~lt9coH1H=jDWk=e}!2-mnQ;-N^_;Vp?JDE4Iy(GqeCSpQw;h(nSpJce6%o>B_J-i7S-9~o}JVuDT!
oW*LRnYO&#vJ*gN&sn+*d6xy2?wPMfM$n3!FX72N^kPAsOsqP;O@kpf=tQ85^+hL$GppQ!d1#0iyD=Ni52nm}^4*693pY!nNi}9c^*s=Hal}h?^f_KuWd#zY
6mDaq|Ic;C_P*g%v<D#gX_<z`plcZ9nBw^+u#gwU2R9?CmGdX@=L*A@G5!#raj6tKn&1dCR?GReXGfl}xzMW9hte`{&S?OG38p~ImSkW99K1{5j~AwgP3~yH
#wEl{W+K`g6l7jMY@>@lMddc;GLd@c%O%xR7`r(!9Xdc>P|gy!ZT`r1CXRVq%yi;tAcGHvgU2$)7JqGB9Xp$Zg0G3an@fPOWsC0iT_c>t%gA4fV>ovUiG?Jj
>iT=1U!pOh1xoB5P#0dV`#ls3>B|)K8gv~lJjW`?#`(>F0ioF8(L^qyotpxk|2|t|dZYhI(RTZPeK%pQ91%oABY4v=X2Bw7{A7$T89u<_??=idRJ%BAtlE!_
p_j9I2Vhg<O*$6eLAvOoUToYr=T}ZKF$ktgFURsnujkuL=mV)HD0yA9O&fpofL!0F;kvDBPvGm!!_pTql;5v9Y%w<Swq^dQ>e)zr>7H7!6b2Qjd{>)!gr7S~
aF%lS6X@+|HXwxUhIMo`tPkiTmEZt^9XBXY+PjJgcW2%bDTY%I@I^%cdl^qW`KUJgC*eC8a`-!js=+wKt$9~8w3jyuc0NW_c7?9QM?*AS$}V5m?)w+e5_a5A
Gs1gUvw8&ExmY9#0sD!9OA8w~)0nujVfDKqaxf^Dl9Ij<0e&OIIWg$B7l=n|%XU>(+MO$?4qL#;Uu~@G6Vd$mkDxAR=qm6ED)s_Rw8VzO!c?1PUVXy2D6$6G
T2j1jqM|9L!%AKftv64HM36YkL@^PNOAnE2TT`l{zvP{O%?X;<W^FMd*=UvBN=o;niF0-V7>XOZK<<sA#S?zMqJDgWPJhER?#(>(Gx;tW(F^(VB3YT>Q{R`|
(BI?9YM&Q(hpAoMg25;z{I>Z|+1V#%E)X~1_wf#cY5j&mIHW;BUE{cV#oX<`{`YJCl7IPoL%;-a1KATi#{JO2Nh<Zmu-B*)3Mg{ZyB#zUZUpSRQ%qW`QBvGT
)&StQ<%kM0x{8e>HEexi%<fY54#ey3-;@H0Sql#ie;Gs5WDA3o%7}>3HT8ba&Kpv8S%<J3j~Z*BFR{jUXZF8%UN{&)w*Xe%5xnwN_lA$Sfm2`Cf5?YYGMTVf
Baq2#HO6eDZ{dRL-wUJ)oF*kUnE2=gb3Wn2CtJE}$bTTi)<<5KkQVu3p7K^}D<A)FVxyJ{A>rtc2v}t*ya$_N>>rD$=rAXEo+%ZJc@|X<ko}_t;wLQNI|Qy0
*|MtTs|wdaAqbTR8^o8+B-S%X9dedGV%(~)JwY|+$@!jn-X%lL6r1d=AfO6R7F(zH50ck;rQE)Co8vkDlFFEzCnTcL<&yv{75Mvqr6KuD8t@2%n*L%Xe+m-s
)@#9`y3^$~>k?*I^hSOqjBR+nL_BpWrYX25|Jq<lg)TUni#a(*s_9q9V{l9`S$x~xbsKEDmAq5?ybslBRnz2r14VX-Egj%@3olJCYkKT^5<Sn$<%L-Mafi<F
63C>`4Go)DcZ{sayEG$&H!ZTWmm7TR0<cQd5+5JAp&ifGVqhXE!OvkG?<Gm=Jr2R!S*{wSkXa~rd^<D9Z(E+<3gTNkHCa){3kD~lhfK)YWd?<!oE}?}NH){-
9|zk*j<lqUgDaq7T@QIk!K}1mUqiCiTs51(&Yxb3{BRo;)M439#E%%83W<z?jDH6L8ddh)a-qg%=RbdX&1~f{{G8P-9lKxE6p<C&$vTyT(?BUOK9n;vIAiqo
4HPNrz{g5horBqX*MevhRo8Yx#;4{9zJBwFLnb;Uz)abhsfsbR>ykGo?2jcn@f$Zwk0?a`Mb1AbBMUqf)a**LdMz)g2O8;pF;%K%6e#Y22!*m|*Q!(UYe`bW
HWJ?skje*v(T#7E;luC0%F{@RZjsUZL9bvQQ(XVCioGNuy<EP|8V(Z>)Cs@-Pvb6z&ymeJA#<-XkZ<ml(D8Uf&$hxIu{6Me<7J36{fsyHT-8w}JD7^-nZLgB
j4S>A6&FErh@#+|V=kBP*d!e!6MkDVfo+sYeIZiE!^N&oH=6XeMu89F<8tP=1Y~q+_CoL$!44QvR)ueQ6No2~=YQ%W&HOK(3m|Dg)GsDh%0arOsxWO@&IgI`
iDNJd%9X4T%F_45Ui?*&A-GD&Q&>({J!IV)3sU09iv4xwjp?Gi=on|Zn`c)XX@4#AJXd>-3m-eW=p47}fXIYpA`^e7!&}h5yPjDjE51oT|4Uym(|enEG9^F1
IZ0v4SYT-{gKT#WUl*A7)<|I4OqjP^Z`=p3BeVb%2rrK+2v<kB_DWZ&Y)&~(>!}r}CW1@2@s>j6JhAz8)j8<%!QTM{dL>lg6Jlq%uczfjNi~Q4Gy-UiH;fP$
0B!e!RkvttLsEK_atpe7iY{W>4kuSlz{iAP!n0cxp+|B-u~R_j5L2^g9IwUdFusS6C-^<d(vhSz;p`CEc5<hNnT^_+1`UmTIoF)P!N9VIb6LL{64?_!oxbXw
okT9o+Ch+!^C48=7HgW?A(!@TTo<h3XMti4-eNx5o$1POG)H><ixFyie$X@wOcnmRrPi^JA1=t%siq_U_-x`fbBBn-8qbx+gCf~{QAkc0hzP-6>1N=H^`Scy
3nO%NKaWjlqTmm_kDLM@n&cap{Hd7JeWCYwzM*Q0_jVokeM#@xo3V$=F~P^KH~tV2Q;vw2X#Uv7uene!>)-_JSiXRwW~$qPg(1VP9RUS@WE=$GU)YI{1qz}o
6*J8|JGX5KD^^(yJ<dkQ)*g^|q1*UxSmf|qS?;YE`0}pZ(S*59v&@6Acj_<gnLyb%JJIj;<}k^59JKjV(I!@lxlG;p?Q9Lh-PM6~Gga-Z6ah7j78UcqM>m7I
k$EGnhb$v%LMqm)pi2MSLE*C(p=c(1Tk5VwJ-gAvmgLM(K&j<`?kAN5!;iaUhq54pB{(=fV-}(<=4#hdAjrfGuePActI_fb)iTSWB`D#B-x%Z1N1sNwc7M1B
PBBbS*YQc6=H{oI2+^nY<1f%$P|#7y{*s71JzAi5gBn)jqmAG*j$2gqoJw36+%8cbFi=g#c*qq1AIZk@7VSZ9M`QSzP^N08sk}28TBySn?|f*Qgvot?=?{am
CRF1rc=M+bCgHWOS>SamDVIvMjk3;WbMJ3CbP2&~KT81O@czzoW4YxEpI)KMbrsc*!HIyj%t0DD#5+eDEpht)v^N31TCbu-8AJoTh?tZ{!*bez-wLkLy?RdJ
d6Z>LbkYP(^XBxLLnZ*rO5<YMT1;NFkp3_V9RCqFovlPqKfF_wG2^|@OmF_>;Ewx&_;Z%S`^mDw9M^KeiIX1_yT?NlDuTRAf<SiVmS%x>XQp0HQOV7YlQLoC
E^TT3HgPc%*t4jc4-g2rSp2If4|9=R3~g%v&>WdBa`UM98D2A!?zzr5X)2@z5LT~<IhqD-#`r&geT1bhY11rXB4~3vpvm6U5ja;{qW5O1bmHf~yDH@It1;!Z
PYw9J?UDI;h|g=-hoG1Z<=nB3Xy?&@oxF@R8^s4Fqj_kDRfa^61K6Q&a(^1eGq_JMi}XEO9}*4dAj{_~je=9n@`YXous!aV!Jd#uVL_}vSDB*w`j;SN*XnSv
R=le7ClyCVIb38xld1D+Mf35H0RKK)Ca}+bQ)7?@z71gItj5XkkTu41Eoz2D5Cvb|uh$+Lu|e^=uvn%%_hAOLGk>k+&^3<HGu;rswH8PcOaK4>POImm5!$Vf
)sHmWdDs1%w*R<Sz@b7U(q0uY4JuYxXoXi)F)E@O-0N?w#SPw$+4zeP6Jesg&G<C(sE^ninmiCa0JJLZ(yfy|!E&dHU1`>HV4jO<*WzciEf~AAJ>_F!HmJkr
^=mw<6;L0Kpw!76{g0h^BAd}U6rXg}eIBGra2c+71AywUqIu6cxeYMO-J8{qETeiqIV;jeE_hka5q1|HVt({*-wq@Wyx(gVM-$RI<dd#qXEqHRcR`W5ECC>Q
?HJy9o0^aZ=L_q)Dg}=3gsywxE3`pZwLE7dojHtyfwO-RF&$Y*7QB(wh$!|{`jURXY=dqXi5(yB4ix^Y2_tEWyrI(d<UaE%_-B#xvyCNv{580<Ku*<RBok7`
JqYdUX>ccmW-N`RS*wmv<-)p46>Rj`oM9MMadj)jQUPF8FQ+%wy^G0+afR5iF|q~so;H4c5tslu6$aF?4&qZ-7*lTxS5Zb7a*Hgfu_@;$x&rLSQ}5k}3s3G;
?YHYkEAc(XMD>5!<(QfhQy8tpj_-uXmV-)P6zU9DuNsj?b=+AOWhP2391YFs!0KkK1<NE3kaCe@wHx6&K<HxP5;S1W;3E4TE&Vb8%BTqM`o6S<Q<D-2TbpN`
vuvh~7FJDHYkgMvnKEAi2%#o4!jK9UbP>mi^ss#ch$<}?(xLw1*BX~xW4#e@*+le6aSGJuMQMCjW_t0+qa1O&%9c%t*P`ORisyDDcbw`I(0^NFjf@t;?H+W;
n3|-&xQu|pB#sYFg~ZjfV9)$fF+`lj-5EzA9icYiz5>XdFjYCMDeLWw6+N3BVnG(^(*n{fK)!_37ya(yqMc=M*YSjkY9!2VM>#+&5OKP(Fo<_=Zp}iD@7IK|
+WosKL&-b8k{B!Ac_%^nFYvi;&4Xl%nVt#U_bc-nN1w#k69UPluaivnX`C*c(*`b8#Lvm40bO-h28c%mV^-HEQNT`Jm>aFzF`B1emSgI(l19?$Eg9W`X4A3_
3pRKfsqoya`kp8Y0Q0U4*M=<fMoh%M&#1M7D-Q^D)2sX(b@x7F1+NgVo?d`v4myW`*gwSxr8fvr=i91B5feT$4<eCt2@?uWzGw9+bcb;MVK$&{XTF`yxOTla
<v5K^21AN^)OSk!R*a{+PhRZ{=g1tX_WY|MC5M8l`suSggC+Nw$98IVcKrBjtigAbV~@v2BW89w<Dr=#7D<fAcGZ03foW+|Q?KJrZPDId5GyqH%zgeUHEtWN
`!=a~vja5}?2_TDsdp9!V?2r;(dW<`9vPG0mP*h3!?IJeC_HdBq(;hZ2gLa3iNy;Y8&Z_|Om$9*&~?%2Ok;kzj~NUi_V<p6U91O|n19s0F;StyzzD$u^g!bD
oZ!@G#PWq06AO0t2Su1B+ih%JPxA>veB|_dP#BvQiiHAC*Q`6=!>i+0fg7Ea@wwoIJu;h4%AZI??P-(91KTa6=vqA=NTbfAq>er3CO}=)$H1?>AEmbs6nVL~
0Jcw>IWf7s=oy3S3I#2^vASdWf$hg@QfkbS_MponUTt|K?itKNbSqxUoH+Hu^_gBZF}X$0l^cL3fDXvtNv)tfD7Cm}&)D^6tt$-8qba0>V>yp@+2pp9Xv=9+
ouOueFla-j83I?&RqpAVCsmXztb>Oe5DHhtBGxy-d87GdEKJ?@Y&daUZG?}L$%>A@gZlY<06;aFvtMRMwLEPSVWsv6oX=6bs9tq5wU>Lu)_?Qt)5zt*`)t0s
i0PSXNVLN8i*7|Ou%p3vk5tOd_i_z&HU~HmP8*=ajdX{}yOy@&rR3!7y_dCWXA4gd)`b0y%$twBko$Xpt+uBZHV$o<+Q5rteKCS5oc7Xja1mTGO&ARvb~PpN
ySp)cv4ev*xwG*(2F%ws?uIGd5s%P1^?$fu^363VY~r|<iqCO1t|Zm>;;^VZaOU*>HMg{l68?1&NLp<j>)FUeSbA#LL@#syUA~)nXA(XDSX#vD7e`pD%Rc1!
(Cls%?<?Bh7M?#jV5b-F9_NDmjInCF9kr}Gz0_Y(dh6ICCb<O9bS7M2g)G;}mK0OMRaf6JC;fp+z77Xa!(mNP4Dd9CQE((iWm0!dvF$xPxuh@B^$Gsl)MK>M
zBU=1JbO90?lw+DAPh`U2WmreMG;L##)A2QcH(WDq;_bO+K`yHgCH-Ua<2Giz97<QFag1M1Uhm|4kbJ^-7i|?rSOg(XsWwgx+NaC2>qL-x!4j)TCDaJ2!T3T
tr(cPz+E7rH5MdnB^>Cu_8MQ-f~e)xQ7T9<pEH@qcJ5OGBl`u!VCEV)VQ-2V;hag=m$|)J$P+=ViIucFr<fuP=AH+-v+i(e3xHoXq4g`8ue`WrU)cbmS(m)p
^Qp#<MWD;^YY(9CGgl>AlRHn_y{W1IM5Q~16xVRV3C$nt^$sK^`yrBYqdoGQ#D8HaAShz<Qf<frj0V6p!J|Q_4BmiIpAk^qC;f3KAx1PN?c=&^F%*&a47v4$
R6p9030BHRKu%hf74>_hdEFJv!Wluu(*oSgw5XIdfE`b2+%ThF3>9a+$I5EIQ>^$>2;era_A#2r!*JT@US@qVsVHkp1JW!XFUqy?xCkdP*bEPtb`dKzOqZ&n
j0q~ZWdsv=*A3e%lpeUcsg_({#8opa{_ht>K1j<a|7i_XMUkH&Rabv7&3jFm7#Xd44b|WYd*|V*jroq#4f&c&eEFl9^#Q=}StsbKJR)-b!<Dek4{DhjK#=_q
3I-$2T#I{RMvFfx2#n*23uBP<<b=UsYW#*fjUGl0dvTbBa=vFlH5T4NN7JTmzHsj#iIXI;jZDH8XvYE+BtE)gYG|qdt$cG)i1#sa{FYe@8)XHY$=`y{@TH0z
HEyS7L8AS~3=5`aNeVX+(#Z4F)|Lj;AFT$)^_kDsNn>hdCcQr&cv(&u`b<7@p|heP+KNhVs6hh+K7@*T&<c=;dHSedYWv&K-j}*j3fuz6?R{%Z)OLBjx}u#&
rn6`1V`4;on&nGuNL-zf8si5x22}zi6cwj?r|_H3jwT2=TuVm)04Nm210=F-XBHYRUup9uP=9S&*RYkztiGfg=;|AZKq12Tzf`JT5j%!Td9X3?l3IGX>SUsV
Y|n4_%C9@_rJ?+Jq>2s$+TryG^Kxml^P(byd;#1ZeRV@ccC!%3FMQjwHtLPR@*LDC6I$hi^$pe61&@L&_t;GOiD?_o!I<D22U$Piz5;zMeIqazo*4Z8$BakL
-rp;CJ%kI%;0@M39AZ2TURjM#qbx5qSmu?<V`N^2T^An<T(7J5GNiNG;}g)!Z6EM~zl{G@T)zg|#`mfNAwdoGA|9Z%si>5-!|fR@HW<&^=8(eK+yb$!LJi?R
Q?s}0B7w<1D~|#TTWl>wh41{m8g?_Vw)+Y`X`KeK>oWuwC>{>4I2ph0hfupibg@yY<P*|Cs3q>Rgf^VTJk?Tb0Jx-`-{005A+MYPO2THCUs4&XfP>G8zKtH^
iWYRBMLOhNu&c+XyuxsUs?S9l&Ji?xON=Eo>EB)x{?x$P&^EiRtk_4LNRK(SgUP)MgJ1G{gGuS97BW(MYPNCL1b<C(M_AJuP`gI$2!sm}fl5pNOD7k~raY5d
UOME9Jf{n?&PVStQ9AwRCz;7o>_8vKqxn%KB?~OS??N+IJpwL%7kzu;J8M({?hvp1umVv$fW5Jy-(u9}tX6KlJfRwnojk)dcie%*rTHr7PPj2+B|CxHHr*?>
aQfEL8e^>S*_27mR1qo;rTM3+4<wCD2L7!vV22F)=_%8$6h^}JpOb9mo%(IwGN^Ns?6VoC;JTJw{QmZq{#Y5;9?o{8^b-V;t)k_Q)S;&q9EVIa=op!4M0)=D
)^xj7Udpr6ssAms!1?nhVfQY3i9-fRK8&dzrih8_+Mi_zi(1nD^M3kL$zl3HB2kW5znAHLGy7l*Y5OR=saaJ6dblpJ?TJY{6Tx?`h#sc3g+v~c`2W|y^C-Q=
ZilYIq2tLgZ?^xVIM!$(C7?YIi}ak+L`hir&X1MCmJj4vLYyD|C!I>Kd&}(^`YE$pfY(dwvg`Ekt&KAb9bqBaa`!Toz8OKlfHykxKinonlZU6t*E*yC=9YkB
^;c*w?A?<vsO(FnjH*2J2KBh|RtLXr`Uw8*P=8-&5H@Ix0<7gyisCG_xzv(ymh!ZL%^6!6$=N#}s^FZW`}Mv}mD99mY$lR(I4HEkCuF54f7l2n6~@0uTmI}o
o~nXyn|l~iv;H-n7qs0oqOofE+-fW%y?zVah>dk2o?z3cJT?PuZhyA!!SlV^+}yA6^&W()ZJJB+n&Q(&98a?Vb4G<r%w_bpL{=*jTSk9g?wF90zOO~!@*y;=
0>cSnrri<eVIgwbNN>1i7lo0tZb<aZlD49qJIT}&)c;gT>X!rngVsbu_-`6%@LZ1C6NRhONhLjg-Sa~^jeGX_6T^6;MJip1;Luy@s+UlgHw(`@6prbGqVUfU
;I>q^j04AIye-Lx@O!qfge7OgCVB^^QUh-+(YccHkide?Zq=$P^DH;~@(6=>cJ|~KOLtN*hwUGlq*;IA$7~K|@nkfkIW;|nr}u)Oh$!MQ--8i*XhYM5P3}kR
O{J7mFnBK*MdZ6`ucZ&DaY5<e?SlQ#H|-BP_iV4QsA;|B6{;ekt*<oonrFCXq^keOa+Cs#IWpzEHL4-)*cSibdeIPVJETZc<9s<WJKFb8)nHL@)UtW7Nz^^Z
UG#CpyLsiI+sOO8_uJ=DW|B`8Bq&fhKswKl)iP!y{$OuR?V=N0ZAK)S^Ki;L+}*%Z1{(JRq60yMSk-0T6@dU_)HV%w!=j92ZXRQ3eCWq)(v*5rKFfeQ44xIo
*)br>gi=LgM_mOa|GaFCIk_w4)M;CAhr=~S;qMb_K8z3?oK1@l8<YBbrqNyVzpuS|VMGTFV)PaEnohorwSOcsqLWw7^EKxTPaSViS0Rz<I9cizsRU>FH6EX}
kpI=^q0IQ4z~KkDPbcO+J&acUxycG5r2=Y=PB{lSjTt-ou>1qOi`mjfO<<?lY<cw+@Rb2k#3n<=tlnBqF0_fO`@kh9L@9a;!2(1Y9uF<%7*DiReoZYygm$en
uyeVoUf(Kc2Pa1VYZ2*4B8orcM$^rPf&(>d5y=I6bPuk!tWO{qkLPNkLVqlPGCTk4+|(EMIr~Pv9|`gIW>$08_kqMKVm{G^;?aLQQ6oYtj4xJvl5vGR>Iwhv
II7xXGEHfQ2dV%t`LVdoQ}(;Nf6B5cbBcl;M77EX802B2=w=#&pjo>*41ndA8r;?}Ir)IC+8r0)rV+Ub<I+4i)(1Dxfe+kOc-{uYF%yNLqL0bH&${*GMMgQD
V~h#mxMh+AeG$<u?r?-EonZ;XPD&jM6a;v#%UoUiP`5d?gB=TCe^X@!lPYXbgnIB-!F(9W;(A6iNBBgFouKjFIT&Wc@Xpv!>nn*~6A^0eZnXTp;addS_n~2j
4zp8E&jz0~u`(e9B?o(-8zxrADI>LnmxmDR{Md?g%dq38gf8KvE7)luX0@z!XKeaqyeT3FU|A5Rh+*Pj+9GiNr(r}((nW5zT0EG(zPTfELf|O?^yM8gOItKV
AVEkpDpB|Yw-ZN$1Xt$IX84oq|I^SrrW5kBW>di;5_{ENtyM}lowfC%$6qPbV^EJOCO4-8%R}hzMy;3}NGe3{7K9lug(d$ARHkZ0p{}X{rSC(NUENc*E-ign
R?W~C(b_ant)*5FJQA%kUVdOr;l>nFybYGp5lkGq`4XSau`A-Fkdf%Bj(s6gT)D(NtldeOf)?=fv-m+MYf|hqMV$v{n#!U$`H$CF2v_70tVaO23pFHW5*Xjf
VpZ-mNEk-(juRis0y~B~sm#*2wK4CSo3e`G9tlaI<_EP<H2FhTrMC5B)k07qVe-u8A8N+HvEM7H&43qz^%JBp06Ol|^V`1#^%ibh;ZYd@Br<#^?BuM5so|fn
y#O)M*187X_BeTq&W-z_9HFH*moh*9voy4%HoRGX5$KKtf{x9vs8RmBMfn96ZOZO;JkU#Sa&~mPDZ<^e+?|N@$KC`7aU%u~tZuM`;xKkX+F)w)c`F^;As?Y4
zLyVJBw15n|Iy1O-AO%{c>y!RKzB9eEbvO#@%OdxahjC)qeZrkr#?F?4-!KFabox5BDNTmM&;}?y;EC;{+N2ul3*Jcg|Y-ETnokZss%?<(8h2Qk`E_Iw!#Pv
YTiR-6I{PtBI-A%7%0t_m(HEr{u>&K*hzVtjgj&A+z_Hzgf?7wt147U?jJ*LB(T}P_pe#YW{6GxyHx{3S110UZ~k|Fe$t1->j@0ZgU__nWZLk+o%yLly>hvw
PQ#~Q-cidPmMhhAcT(bwI)V9zyyzNm^`p=5+Ydx->y+mk7Fk^WaDMk%Hpv$P6kCOpL-3}fYR#t_ZG7dX!hw&0y9By<9Uk|DkVg=-q|7I0W)>$G^1q64+>OJ3
I*}W06tpuO&Q5R*&=(@0e!%LQ2B28u11QF}o^za7go1vm-d8#=CIpQuc1$O`V!T=?mV7@$(UjYgr>H}{m<HJ)MN{5_^OsN90$CLWxRxY)Qg#X^Ag&YJ>db-+
QK2XIo++pQnyk@7IGbKc6f94>$j#ojP+~E&Qu?EG^=YkM7eNPmb;=0?JLOzNO4L8Z8`-XaeTOKM!KxbWnQ_mY6PAjMYrY+;i$z{q@%37J@2fiqcQF7JVRqZ?
oVPGWh@`!nusim2yFlAecq>Hy(?<?XL!>Jr$8hPuL__Yqg(@k<MB&Z59vo`F9#$5G8$#G#yMRD#25DaKQUR#^=;q`|9wAI%1NwDN!QH|d*p)R*Zfy3J2ix9K
#?oUw&8i%xeA7X%)_+>p`+nPGx;bS;WiZ|C1?^p68${m0`2_^*r3RJr?d0Hb<hF^;Qg_0c<4ikX?JlOnU_E7}<VTE+RqiA!UWs}AJV~@9K|SQP{|vOIk&OFS
^#S~0uRkuqLjq!|_ID}p?Ati!I1)rzi8a#)v)gJm&bv$dLVtH^h$_70*_#*cpArZw#k)Ck(!W54U4C_3W_<fBfz}BmWBfcu{h|E%H5&qo1fWLXm;O9KwU;n7
S_1^f10HT~5m4|vmxC@1qeH*OPJ7gl85Qh(Bv#K)qC!=VFkL7so*#%D(r(qzeJv$S6wVoUU^fhwPH<$#C8HHR62U008#3iZzhGA;ckq-DtS!fWkU7v`9L;LG
_3b9Z2}^0&N$h;~giM*u5)^BOaMreim9)r;TsE&hlZG#PCuAFjmTJcJiM{3=>7I>9c5D^>@d0!fCLzTqZPWV_d<OEks~-sjcBT405iB36w<Sn3l>+TDS*!6v
G!Gx>y(ibkzR#KLsRN@h-Fcqc88mra1MJZNH73n{=_@T+2kctO9W8}v5+p4-a~D5d(9~%O^5U@VXpfJk?S&)X%73Vki5S4?U^^~*_bWv_d`Yv_!#s*XY+Xh4
l$#iJaZJWFN(V8A8^$(%@(>j?aa7c`nVLS8@a&2H-gfcnKfOFYlNKM}?ExW&>OSU%IAm~LSYfoPf}7vH%0PTlvK2(u2UMGX+-(*o*WCyK&@*pBwGs+oOX7V*
KKV}%5phF9R>d1%h5k!aW5T}!%Iy$Z5+D_JuVj4D=VWi%D2b#!mBXx`UU}-+0@@gM(hx2kNDK>|S$@8gzldEKx%#?SVoO#m-_vT-L)SNDp$tzrDizt%CjI#m
gTz(r1K8NOe#21ZUX2e7SLk84iIT5(6j4$)?{?d403L=u0QpfvMW^ea`<xx9NGC@7tq;9=&({!VY*+IK2q`*}VO{@+hh)O+7*yiw5<Vc6FF-W!*vd<vGRW3b
tEIWsuCMUTa1jU_av7LEIJ+$5)0B2KF3n5Y1}5ZV-6bT8RfP{z{kAD{lX~Mzq;iwF8r}Sz+H>1glgM8Cms)}#Z{{1QV^?S$R9~mBOrR;Y@j(@!Y0Bw9LDD*n
mH>De2-2T7@~{4zBVrGeJCmLbqNRL6p8g6>OW}i4sz@)NRYisq`toW~ZiMV&Vq1dqT!#zI18F1s!?0C3*NHtZHw+B;L-SPK7@3>m7zT!0<x68lS){T@z>M;t
FCE4V%LYP<bHiMAFuB4TN5FGg{Z6v3xu2OH`e-^o$Cx1t?@u15CHS#q_v!!&<LJM5#Nk+T`O9^?2UzEle^;t>;`{5NF*5LL{+1J|V`g@vpx}pUoM#E3SPjTy
@e4S5`PiZwcqH{^Y3=;hptyaQ{Jf1WxYt)dq+#woM}=i7CURO+gpp(iV7QL8jA~qB3j&!IJi%|+-suo}JCEusIPqIM6-f&#YB7Sgc}}&@Ke*Z`ivPzt?iv8N
oBf|Xk8?LaoDsYkLqz8erMrPjoJYRE!~w>%4*^A=w+o0w4F<064MSUl5LXbb?&em)Ab2<$LM!gxZ009#urxqqDDWU`Z+g5~Z!t#<_S=IPv9KwgF6Oa&b9v!3
GZ}&l|1N&>;AOm1g<7k~SgvNE!H!#}AcN$;4PVQ`8gx}fRSKNSx(1Zp&$p3{l&ZSLK~h6gAz|wF_#WJ(Z{7gy0O17^5y_~t_#nL3RJ29&WDh>>5pYsYv69N}
;{c-}pmV#q@F!tV4h*81n7OV50-rV=is6z-_@e{zKp7WC2?k`wec{}GG{{MIC68ciinUJB1FsT3MQo0BcUmoqgu2?kiWX}-iuM-w)^^>j@fO%sM-sDUWD?QO
2cJ0cY$Lun;`Eok*(8MrT93WzE~_{5@T#79UZ#>Ywi(^T03gp{TJn$n<j<|jiPG>rZKV{&XITnkw&JGS0eE1JRi(uJKsx==+S+sY7>4WpM_Yh0@!{SKsX90Y
l5k68WukH>N3#M6d<}(oa(vB1{pXpZX;HM=jCQUQ4xB9HV&V)?gE}V0T^zLg2s=gA<;oSeoRo&d_EtR-!|zO8^A_ff)}ejAy$7nY%3Epu5zP^U;65wgo24hW
b!YhG9Y3kRPAB{GY6pO(*+@1W4IeNf*689UEf@+H$a65u-$}lGT1o4qOQ6)6nc8cc3HDII0}5xfeThQrB&3r3w>Qers+%{Iqb3RBdP4NMHo%OO!|H7GI>^P9
xi)FK0V(V_b;<+Tiej+^>Fa$@#3vy$@|!A?&@%d1$qlLz5>At{=3+1D)uMMbOZhcJNNIK<_;ouO7}%yOS{||*5=vGf`sz(5ILHKG3Y1q-NXv(!f3Cm_!dWKy
Nvo$?gS&qfE1u|=pq+a+`w5m(=Gzf*Xs_X|Yfb4K&a#Zs7m$k8c?gzL8+Mny2IALO`1*rN^fJ}$IhZvUP&)|2D5>ojIsr^q^jjrxyTU*b?rWgAa_iqYmoe>S
57w{t)CW%|-CS%@`q7|D>aV}R4JgvWN|6+?2h<=Ga&KTitxDetkTyXap8opM3FSO<pq2d3`3CUDMOQs>E3f#YuNxR+dRY_<TM|0C`mor@S@{gPtytl=(S!#p
CMDcU;-6U*mqBDzp-m)Fw(qS7MpIvlbN}&9M}dIBIauMOWGrJ2BIQT%Ci4Ou6=%PQ;9JcUC8yk*`rZz>BAU8P*A*`>%5@jNwtr%hB(YvB<nvBQdN+3Z^5FL{
!!FX;6-N(dO;tW?2jjNRUer)2+A7py79uuQ>24i56%V|58yWihNx0#tP0^rP`f5cjlT}QwGxo&n^=yi@xO3~_2JA}t!>VB%Em!fe@)z&|=k=+^+;(JnjyhP{
zT^ssWH~oCnOoC0+~>{a@g?$AO!L~mK4~&tYjjWS={_^4#3ebFDa{?yB3YSQvOL&^g9<{x)xT9nwUzpJHA83XU|}Kro%#ZNaT1$T@4HffRV7>S3Bmz)Q$p8~
ZqSID#wNSXbmW3vli)KbtsV}~hZ6~h3aNjTD;)#}sbMhf#N8|QfyXZIdDQiL-*w9zWHXi&g*$Lu8-}RxFm$btd(}wkc5XTl>OB!6#7-SQ=2pKiQxV4>`RquE
+l1ma2ZAyv1AqSNTPG_{x5^gP*$%b7Dc+cK*;VvQEKkBO`TNzvNcBso(psE<<_iO7kU22_0wLHigHj!9?)O&IoW3;~?(E(Z#}tDFh#BLnKL4?9#>?sRx-KXH
mh@YpnQ@k`&LCQin!s!QqOnIN-RGSZ%X<V1hY+soy!-4jqnnhBW~xq`4ElwM2~{{w>Dsh2;|g8jIWqvRyg?{+WiBoXCMISKScqTSmHX|EEg>!8m)9G8w8sn&
tVT%+_Jick?hC3p(0tiZ@vzPe)?r!rE-M&HVIYiex6pZ(HtMFSheAaI0U|#oRl~G&`QcY60zf0+JYD5nPa|40>C@Z2jKk;mvP%0Z0@8=DIav6?;YxjfK@y4q
uSiyjmJLf5Wgm3<?waWM=Fe(Iqy5OgZ-k*%z}n0=I|gw1*AOxzY7hVzB8sB4x5y%(Yv}iPdUQ_!JE5H<9ot`9Q~bMN!rH=<(R5&+W>IyFe=EAwergSRG8B_4
0Q7sJ#%sZg_W2HjxUt00eg9>P#aOLy$Op;^TY+++yJaH!tg<#=d~FlPZ7=3>3xbxToo5JvP*Q+Joq5904;MX2Q@>Q65JTpm7}(RUF=zq#O+GN{%)k>D-84u%
ob&gGy#b-}XFO?MH!1{hXA?yR7^b7II1kgNKyYD>Oz8;XlF?N8ritCKAmnldFfK4ldrv&7+GuiNb~Q`g3fR>VDSA*LFWH8ENq*Z9k&wk&u$)ETpc)MzQL1{=
Zh_BPFSVlBpC&q~irz~*npC1?Ki7jsf?h6HRAzhgz)C;_#WR{x_nSK5_26l3-mZ;Lc{wkvq=8$Irio8>yFbjd7jMkY<Q1v_06Lywm2|w7xU*<6F2qN{l(|7t
-ELA+XwUDdO_Gy{p^UQSyJ@-X7i&hXs3d1lSX{0M3)(t+gOM3S@9uG}flYFo_CYU;kL9aM95WfjXV~O|U(~q?*6;ZMfOp|~9Wp<{WI{eSX3<M^RlPBzeg9F5
L+n`Z_L}hh5)Q?tbXuxa*y?v(|3tY^4t8nkiOUTafG0a))|a&s5VPH{JNy;>Q$?@KP2)gqZBC8vKc#c>2EGu=)HHE86^&^=rgr^u3}a=W!Sj3-r}R3QC#{P5
28agX1G_5<W0nUkmU88dvVgo79IW|K54K@bg2p!@zvt`7Ian7z-Tr(33`LS<^cXf~z0N&Tpxa13O`N>uEiep%b~vfKKrwxCaK8T~Ki^3ew|R&1xKkWx4IrRH
Wg45Kzl@$iwa_2_oAH!Yy9F!$ii-trgDV1vM8_gli?!srG2bGDKlB+yg(q>HF>B=UqrXxgFR!&yW47f9q8mrxad7Ib?dr<`<3QGmcC3ReKHtG7#`O6G#+SZ-
M7;E^L=}+k1Nblp17n6rM`@7DLVi12SX*6)${LAsKq|c3{@QU4h7RK11TVemt!-Ztqs%H}N}<m2d-G^DLTmjV@h3uejN8H0!>4QmJsS3^u@S!#Yy<u1wfC?F
dWgI-2`D3s<WQv(F)pdP3UQ7cyIy=rd%Oqsc}Cg!_G<*Gk1=0{(-kS@l4ph?C?V#O6k}U~TZwN@As%Uw?Kc0e<;H?8Xc;V($;oJaD7|OMUKO5XDtWoC0fWCE
nS?6Bq3lqEob>hKOt|M)4uc<@i5|T&u+i<ex-y}ybbHi24vm>2YOqnTn+S$TtOc&RyDHYrQ=JYP^GtTc*Cnh7XFO6Bt)^!VJX)D4ZqR<^nO)57E}qEVFnttS
=$N_^(h`}0TS}W=a?N-ZFs2Ht5bR<Hx#G7*w^Aaw6QZAM8h)X-m>{m2WvDIjXy}`p&i|dZ+N*;f@#jOCcYqF)hXGp}0JkMNcefa$I-IraxiA6GQBS2SL#1gw
g4@)&*(jEb-ZPOG*mz49X}j87hSgjV!7V;hkU}Z{cNfTlkq>E5DODRrJYxuamnPF8(|L}c+6e~~4e#SNz1I8}*nfd~<v7sbpc<uJ9<aQW2V?zT(=;1`d;nzS
WR0`Q8DFj^os-s$x7*8Ycq<gd!ZhAa$pHWJfXBe?n(4-@?isZ;Ar$vf1HBn2w92vwcMpBafh$MZSZg!(qKX|)UhH>FmNKUum44M5u14Z27gY_MUbx7X)Bs#d
42`5QqJGTfd}a|kZVST`iJJk4a-`{#<R%$Q!Y_;j%s@*eAM$+jxIyBep6X6t?iw-vM3hA=^oHD`O#P+5gTwuH^A|3aUqY5@j}7%TcUp!+52lVLI=TMad4vlt
&W2g8I7cWgAko*?SigJINl*!@>?!<Rff*_E1$G75xiaXit{&<6Y#$W~c@!kWz`&^1uUy@nq~Y;*MgS|96;$1OUB9|?27%-V5HPtsjQ55<+fQ>4pmk-|e@FTT
uLQ8VIPu3Sphvk!_IX%WkUQ7*6!i&$B~yHczJSD%-#V28BuH4a<>iY0u}(_J#`DT&-uGt$Xnv?<?8Ly=YV8Yss{y{gi@q8r-h#9;Y57TyWmU_KgG~RLdof=S
U`{La>pGdTP0=lx;gTh`f#0d_hH>F}<)z2j%{~2s)G2(yz9*;jV`<VG$0tbzH9*31qII1sG!ugG!02=&y;JK9i%woy$2yP`iLc&tB)*EIetFRrU%zxUJ$d^P
4kTy&ehl;wO<&(PyRejeSDK1}A_SwJ&NH#*HhOV&766CYkl{q<-zG16Ir5h;qyV(lrA(({u^$_$H3ZN_5@X2nG6t8PIyggV$!pU}sC9-{vaAXYG_!rKS<ZAT
Mdl~LHLAFcMnF(FX3W*`hm8@ouNp}+%QVeKJ=ZP=)hR5?Wq@;XwGd91B$;g1e2EsK*$j2#$UrL?ejL+p06<0Rm^f)z?XWeNGov)As_Qaov!u2-`+uuoQkYyA
e#-`18B1HjiGA}fPr{w=g^TKZ7?!KriUw>+lo56DjQHzN!r2d&;>a<{$yc|o_5fy!U_et!Id7huS4LRH6lq0>;BBevm`9~9TE~i`@Zuq){wxpEy2S&0Zipe)
@ohl|sH&#6Dl~)Vax8IwJFSn{Xioqa<|BrPDtjE1^Jq)SPH=$Aeg^Ty<U@fa*|Zd#hz%CYqJ-Z!g5=~;SEseFBS~&$6x^cQyraFa;jQEe19IIF7Tm9GVws4-
-UGEYWd^XlPU|45h%>6dHx#%fo<v$M{zQXP_@c`bbAzsroW+G9wwo>RmU*u(ghV6(P9)$xfxu!t1AOT4G%WD4X-}<k17~`Xj+7-xoT9(hi&cS-N0VX7Po}S|
VU4zO4$IPik4{9_FEPDkE~X6flv`B|qe&#BmAHMgNb2<m!O{g0D(EDQs18P?aE(+0yA;A4tAk3BU(Su&R0EjCI|eq$Ix4%7AwTmR6j!?rs&RTTb@L9pZc!T|
F;O`VlyvR~y3Uzva(<OHWZ@Fy+Mf?IbW(*He@k|BQ-=;>?;{UPr6b#$ukRgVwU)Es{5MJi;jS3vM*`!v?>?#Jy9rDH^!f63O?Z*)D6L<r2`M{`JkOM5)h0xH
h5C^-ceIm?;nv*Z(`DS8Jp*Sa0t9ks4q!2lu&YHA*=+@m=KvN#mC!H&7hK|$ImxPWh^aIt!x)keW8uNdzNO3G<#!hgTKWNKBd}x)_a5m2h1Rw*FQDX@g-tL&
;y&~|58k;2B7H5gZpW#f{uIfH0NB2>Tp2vHZM(nJF+W8Pq*($<F3!#BJMG#nRajv?ski@m2xsgn(Gb===cC28?nhUn|KPuKfDY^l7JAg+zb7;GM)JlW19`4(
drwZCX#pCRx)3x{;~=#hc{ptQq>y632rcAW4iCJb8nWx(nc=x`B3UdpX7QuUHGWP(7swBZGv@$Mx@Mx~Yz)~z4t?sd2}D8cK<)oGuFsF=!hkpNG$lTmmgU%O
9K0&*+u!$t21EQ)o1P__6VI0C<j^ds;`-nk3QGwMAxFTwVd(d7s>9Re$h`E=X+un@?o{D6z|b1Twi>P(gFWnvA|QM3-WxLzDlwtqw5$F3NTJQptodwthlswG
WAZtv?ze0q5+lh4+V5PC$TdYw$w{n$SHwjUctDF6QOnvzI)PnKsn{@~<Cm1-zF&p(&s8uqb*=G|*2aSadO`}yTge)dm2V#v90hRmQioX?Ula8s#C*RBN7~q*
+NPKYb0cy>dQ25*e+aw6y_0>R6QIF*n4T+G+$!n`B;U<XTMkAeAlX;G8G-ZjrO5Hb*FBUXu4%_(H^@RtJEymxiu8isa@J{#?kn7o1vzqUiRzKIxHA1yKC${i
V8&ja^<hjv3YI`{>Xi6PK{$IZDZC9%g53pZJ@<R_wR4N%sH=Xw*=9lqv(TD8S(CUaM~fK!$D;keW}P=d4v_`tuW@N^m5TSKP#>9g6M6_I@ZnZ$NrDubShd}|
ch<|{=6o4$n~&&(zaQm&LO3L?Ic#khr8jGTm&c-&M4e4}W|YAhn4E@BW~npJ=!X`)K*vkDUcedXb7RO@DDki9U}Gt2pB<C@XY8LZ4r>lUB_2>cf6ai;o)ES8
!w_F@vNFD`mwY#pviM6=EiguZo8Hm@w@cUiOri`KBFmuySZ*w(F`PhoBzB>;zaWqYp_z*Y^!jCo-BHilcYNioWR3mcQdBQn!LwhxEX~BTkeV`whKqce<SP`d
2UlRQ>Aa!=Bf@_;>Ik84O`-T^^9iC-X5^6lR5Qmw9tW@at!WpAZL3prxyPb+b?^~V-*{ohx@@y!sgSwP>bGHCJ-DSJh6G|t_GndEg$$f_K52vi1&aPS+#<EG
$@ar~t57d-FsZ#s?w|UO9ngbKF6V=>F3;-N?np<!B`?gJM#<1*)3&&d&_(@{C3KmLpk5)uf=1$WvH--Mw>R}}$*pNZPauj_LYt+o-i+0kyV5CnxfkwTr+Ph2
mR!#jkeOqQ+A7sWEi53~K&z>nAe64=T!gU*(lm<DBc)fvM1<Sdmjb=^CBcfTEon@vmx3`Jw%;qQ3;E`wYbu!NB9q2}&7-A$RdHByUBEPpC#)+A;}5_CNlKh>
-6OewHig8;rBa_mz?!lob+&g%z6p+AFr=)6op8*IO5?=;QX-gKd#7Lp-?>785gA09-BWUQENH}Vy2#AVikCo<z-V-Zo@3uP!p!)D30z`G@hQ)Xs+EY#E3SSx
=dVOv@vS~j;^+!Oezkb)CIq`Bbx8`0V<;}ljyyqh+Nzi%Rw1pOusXU~P0N=e{S_GXk*opEy9R*1deL2m1;6tP{S>=<zt`gS^@?(tD^I)ozFlI2r#em@t#ZR^
A^u88jN9WnBZ!y|BSQ%ef|Sqb2N_#`|0$@oi53<d7J%G&5-?Dznu}L$r}_9+4czgprpY8vGigG$dvU&JIP`PtAFj}v%-F1wr>>OD+&M=vq0(nZWrim98$jQS
x=46!O$Ncv1PH5f+DISJyr$}06$|~SrTN+%qJTRNftBg5hNygn7185(g^!#TM_PALGkIpITdPnH<77$DIQLY!N^szcZ>7wv7DFOz-4wEV(!dQP3LlR{mQG^(
ZQeNOb(9#w*uozM+_)tZn(9FH&{&(24YR(>bi<I{iu7+91?GDZB|*hLWCRSl!VLl0xaNZk0%9c^W5UXlB-|O!UMFd3)$F8e@EMy6%A}B0k*<Is2v%?jT0BE?
j0rP0#3%Ez*8nj9Bat!(6Y}o6Ev(+82XIi6Mf!9k0QSP`L6DgPM$M+jZe;dn_aD+~U+5SWNAKue9E*_J?o3X~ue}rQz^OSWla`P_7gwF4f_gjj+>#DtT9p8~
BwBWgnjKjgil_BYbiXzp{K~;_%Zc=gMhN!xa+FY8S;TRbOa+>ghsm{0No%SGD|qT%&_50u)SP87E&?07?cfh?zjz7D@fKq9L09d*;LEiT<)o=-2$_O3-{2g(
mCcslo;68y;Q&{Z*HS35g)ieN&zQ^nFY-)F>h-0tT=l%4D!V*xdzf(V_3cmW-fuR{R!~ZtbO|m3WuJF+*q!eTJbxT`PtmC~g#cuVy&D&vH$?PsIMkT=xaIKH
-eIt`$!0>cr@jSjI8IHEh}K1J8rFpy<(x&PegA$wW-+vwfLEh}O_Ar@_zmanB2y?#8+HZrCH6p)9c41@|27??_><ADy~all>;>@tVzoGcUTJ~Qxb45&)lI8{
s$9k96DcRveW84`(Y<mx<84+)C7jM~qZfv0$dVKZLzz#6i3f)^Z;yv2YN06f>mWt@qbPrjO#9p<c7N^I88vTABPmB;W*=%USvRggchRJ2G!f^$Ga%$lSj>hL
WR}5mwby@`stQN3O1swYw)>7koErJWoA<lTq=ZnoAXf)~$+f7~yEbg9a~9X{3{ov!pxR};BtcYVvc2T}vP^I4bj;kk)F<daK2BD>rQ(1`qPxmal4dU7a0~n1
gpA?pSd)X%r3eR3Q4?O7#c9xK0Db+z+KPHVe-|%sJ<=@{pmem!O!v8xka5d|g)82Q1F8<4{+Qay7c@uAOA$_z_}pbuAKdOC2{Ny)F&u66EnDJxtLuUKbO*aQ
D3<jYAH<P=Hn9vbzJ#xMv&Y|)WNaOLY-$q?-xEn-d-HfvPHOSmfOVUdh5E8CChwvPS*_aZl4`F$Op1ZU>UlnVKjUAeNxeE`VVAXSY!P+eC2&XPei>rc(Dv>F
b)s_K>^kDH3?E))+fcv<_lC%iv|`b%jtxhch1Piw=zf2PVdv+m?&(-L<3V>2TH4B-u>huF{!epJCXZi@(w4BT?PHsyr`*KzhwKlXw^OL>HIw34AsaH0Dm7p5
e!8>nL<6|tEaw4HpM}mhtJ~x$L>MXkb%4VI3^itJE#Q7r4PZd@ptnPX53BPA>WgnjsS1j*=27*+O?ZEfbY2eFh-ssgxVc))wX9r)7d-1c-7=w`);vtRAg-I}
WGPCAn7%<?5KP(f2vvP1oV<mZ?R_K^i-1d%L|{V`Bou^(3C^j`>M4<)^E5R+HHtKm_+$Tj<e!mm#jFZwg>ImZTRLZ>t{#>^U&o2SP(%QdXMaOC%cRZ~d0Cli
KnB#PT3M3w8uDkNDrTN%ju>MDSAu^KvOjr@e#BZ_3+sf@dPyJOR3<fxN-k|#mZ%BKE>zDus6?Je>FU~qkLQ8&ae3_C6?I5SMGIoIV1lZ|#-^b3@K~#^!2;yp
1tzP}`0KcAOV(+{mVq$X;9x|i$<1w=;QuvL)VoN<6u3(r90QIAC*p_U&VP&SRqX&V?7ZsKj}GTZ&PL6OIRB?5oK&YW9SRNz7D7Cd?>Izc*nOswfUXjD_x0Q0
2Cj2VLLH>xocpSq54vM)qA%hBlCGP)h8m%63#&?ffqWJen8>aCUTSQcdL_4w$QbsPq7%PWRvnG2Pq3wN=qvUNI?l|Dy}m9vdF%pMgdMSwYoKJfB=g9<ty3U0
40`yNlN=S_httdYD6xFv=z^4CaHzVZm8N6KD*6_rbxlcDqa=mbSm-h31;#%^bT~68W1vfFMq3!8RufI?J_7A)D8@$S0@Ye~9*@Km?xDRRx^7WY-B-W=0~;#M
{yQyc!POHxk{<#<%EqFk^y5t7sAM_<nhMF^j&4PtiB+zTw`SoZC$9~s<+)~A0Jfly5D3*5n{>8<uo{#e{MMX>W)2^$I!01I;5*pzuO1@+Qf5&Qv(sbELl`2V
`jiDWc~Pr!thgR978@K0@bw^MldJ;rk)*e!EsTuw;U72b>BnA+b}rla=ZsZdnff*V$H59+&!#F(wrFC)tNlhNNv`6KP0mk(vtMP)`I=pjJi-EPItH+xWnBi|
sCy7C1Qlg2MlQi*Hr)nA{@Gr#antsh>(`hgB79Lv>4MVJ9sE%ig2KU^8;0;0maRZWY}wkdG1>3vpQM$HJ<9hO&8{|vGC9~%*BSslKioq2xoo=WPHa~mg$qJ$
zl9Ly;`Jb`OOuma%-X$^h|xSx^>Rosepxpo7=*cQHw(7-1s$Amq0OuxUXSnH_x=^EtyyWm5?rv0EWAn6OruB&*hx<vn)a9)ID%Igfp+d>UfBx~pzKfqI0i#*
lujD8Rx2FEcxAfMF6swy&K_#}s}m~65lEqDbYF;mf&WK*Y0tcZ2BkxhZKoh#K)!d^re+7Pp14A-<{~eZ&!+3NS$~u#=3QO*7H|;3amevKzVviTqN-p2+teoC
um#hjd6(^O9=7Q7cHm_A&|7oZx`-ED@q1xeoDr31%tT>nqOo+ldUXxgK!MG^oST7{;QF;Vjf@)(^NI<9G9{a{vVQzOh@D1IJ1AKqOMTxL*L7van|I9Nwo#LS
kBFCb7V!Ib&s(#dIy65DFNT`f(g!IYl35Ewa)J`{bsQdzx$X@0PTk$n5+)}1wVv!81D@^~YSOn1FI0eu{S@Bhofr{0N+!!2Z8L?*>h>A;VLjL{pfz!sd!jS!
i7}&A*EIjQ{2FFPGLC&H%}FU&BGg>RZC*Uo0<HzqE8z0r3F=7Q6C-$r=u$bOFm`*Z#onzHAQo%wUy2p48qFX=3J3)*WnHK9dy8|wbf25dpP31L6kdTia!BIN
xvk3ja=x|ob0fvp70Nq%UWMeku5QP=J8`dxfxThRgU1Q%@D+4-r5sI=-JV!Px}^n-)}5tdG&5a}J~eHFLlSiPJL0>kFUsIbs;|7Vy_ua5M(wn{!%JVFba)e2
tUkInE<(t)Lc%L0!g=8F=-hyp+z2|F3K?&AVFt+RUDT5;X|B`zcftg_x?E`^P#yr5T9a0}5Yb1Ofk6Fv$wtyg$|*-wB{K==WAecy3y~t?vqXx9iXe4WW*1z?
G)tH+7cj(5jn9Y+d8Muv&vJt`I!iW>U3W7!zD?hEw5y7OZC-S5b?MT}RYz^qp^zD8)G$?AGT<s!3M38GKfinmjs`YXk-a__V@);YfU(u-C<)F%7sLasd_(Zq
m?_)a#oc{<#m++NQEFSoyi#9a=Hh2CDA2^*f1jzxXoQe49}S#Jm5e(q=#U#eyhDgBQq>7kaE_tj84>kNQ_})KT1qrH0MOIAvjL4L?r^2&p$DP;?lJtUG{Oa#
#+7&j2%B}8e8dT01W%`5USM)Ui4|6L+dh7O%!#2<39KC%x9zl>_yJ<*D210~Q0dI*0^8zkhsv$Nmay%S^j+UQ*mAFHX9y}D!Uxtq;Wo`R?dD2259VM-WyaI9
AR&AooiF=Ky7Rx)v3wYxyJSC{FLl{`xSAaGz(xijzWhI?GWwT7BjkgPWZ||%_JnIPDFuVZDa5TRT>*kz6H*1pVduy;ypcZyQ4b!?LqT_!cb1ZyP(PEoY_9;q
;d%u^*csHqonjKV8^Wtg%@&6Sw__Ig1`+5hqyECJZ_QWb*B2(}{%v=jc02D0Vem$%E7no-a0U18jNXb1BLol*!#CvRZhW3uVp=dGaEP9Y2&2PM4EUmAYrD#8
KDIjWYneIKw@6JJhTnnOA^p5C$kPC10wLc}$Q#nLFBq=@O%tCzeKeVF<*+g!_=FUt08R$rP3U1guvA^x;HI(HJhwv@MK^nR6h5tX$No%wBmkxCHeyTiD0!qm
ze^PkrQzbO${fFp(e^UP)@qp@iTNHT)iU9$T3y16)!$E4;o^hxm?~?{#xPMu3K`rcF_*Ffakj=xg@Yw@vB*`}@;p3a?$TH`gU!QK1D_!SqOWQC$#73S*0|)u
6x(i=>KqW;%?uel_4J(h0_?8bk>06*fTNbwll-bI8T;Nh0+N~*#IKr;2eFCRmdmtv_{A7S`02<^z$`1%=gf?__aD`xv8#LCVH2tNyIGj2<9>14zUpsHC6?O*
tq-)VTnv(Z^S}Fk6jx|MkaG=pK7*1QcLn5iqAVTJ0)88>w_lCLMpuEb16)z>Zy4El<ul^CClqNpN=>Zvf6&$eG97dFuQ+Y;&{eLuG`$}`meA8N_ClZ0b0Pz!
ltNHec`g$K-AsgMZU3MthRNH|XzR2NV0+UC62YwYQz|EGOp7M3yC6Z9%S{a5Y3`IMQ;s%dm4b)X={rW(pfJ}t@13iDDZ)sEK=59xF$FG_MOJJ28;MCmk(A%=
_lQE|S#!AgH+c06`O8(Ge|QKcoIa)z+sKjhnl0m~;bDa(OTyc9cBNDUAM!`apji5IZr*kh*&q=N^+idn<CK;rPj2>{{p$<?wQ8LshN6oSio|k>xOTL>l*($P
NN(^{i-|l`>YCAYp0<#_rCwS~OnIMr8ii$!=@NlNp?C%&-;!6<z!|cXJxLa8j}@eKC1B$$XH@Pim=9p{4}gEmH5nLNF+o89a+iQ@V(>f4K&!POAsHJwXs=D+
u6wy8rLZ!Kkf_JPstAETJu!Ev1eIi=Ry8M;)a-zR@H-7@PaWCBvzKT}6xwGMxDR!u;E#8gXX6W*(Xw}11KpZPW+(A??fE5_54LlgmEXNyVenD+g6C#H(|=pP
>zutGs?I_#fXbT_gRkixG{6?DqRavpzD<#S(K<aq(^xk|!wP513)1NdpIaco6{c{!tkK*p3QK~k1p6-_*bC)aWYQ?w4xpx8dmsaq1CKwBqBvNlK3T)Y)jz3q
mh;LlMIi*~9*NFM_+l33QO@^EpzKj<`HU&1TAtCV{2dPFSFbXaBGt@4es(tJ*UgTSYi|%K0eE3aLk%79_-@>vA+~YRwb?vH`O7SNAp5oUYnZ1{_#gi|5q+6Q
@hks$tui`^{)H3SBbYV<Infsk+=fu}xR2|e=6D<g59gn0m3`<sq`8xwMIf=2dw-od#)ky4=z7FoO2h|r;trBYJkS4pola>FSG>#iOIS{%F|(az^(RwGdsF+(
h`RqQCDuWRu(&}Qc|Qje>AIB;V3jNPLlq&zu}vau?Az1@x;loK*aXL%Y-Fu<XOx=Lqoq}RRpNLBT_UV-J8EZSpWJym!4cyVEQFCcKwN3v<bI4qJy#Uew}bzz
0{SJ2`$9VwD7=e=77kf{>Hbo|h$Z-5Jjoe%lWX2Q4o(^#fVd6P!_+kcG+%&`!<+#Umzmc`Kv;9+(Ew(kFZ0$anL)@a;yEzCR3ShlV@Kk?OD4(K>;2V)toZtU
9;+LwEMTB$Q;3b~<R*d0+!aa79eOWPEK8(Ob(>3rCrZuqe7{6wSYYIIZ7oKrn4_git*qv~SHUy-mBY;Xg&x@h!7N#Ce3sPtEfyx~@#+|Su4oxrs^ZS5gn1#`
+j{{;u;*e@^TW*XzR(>``n#AT(APc-kPrKR6zhHS@D&$RxtP4KVRZu(VX=XrYe50Hr7bR~{ZP1@^rwW>JNXlN;9Av80wkiv)^(WD94fYe)=pJGP~xn!Q@uq4
mH}hmVZmOLMY;zHcHEEbQs*n?a1`0ckY~1RQ83rno2ay+0gKm{XMo=d!(c-i4XKo27Qq01;kk$aoNYTUnHIzETV{oZ({2;{s$`Q6sA*C(+g<?;{u)7dh$i<Y
q>{JKB#$m0b#iz}jsvP9Y%g^NBR^V5rB9pyuBYPc)3wDH;Y00=|67R-yEH}Gz<`>kRh$R6Jf^sv87|~5#cn}`d?i8ega}m<>Y>eg6rN>HA?k$1&Q;jB&jBux
%QhGT)<*ze;oK+UWIX42Tq^}ae#XUMSm~4*t?D5x%u*iz+Lf|I{3|NqI5X9)xgTXMJFert2j!AX{@Uynhj|zfplq|A`up6ZNm*~}^p9d>z{cT=;MgT~<gYEu
O?QBgoM8a#ncV5O@{3j?H-j3nf*!Um8ra11A$Ftr^(x>+XZj*byG?1K@KoY-*iaaAL|l&6+tG`r(@fF@KS<q~(QU))@aMfl!$4xeauHw5#)JGr+R)lXmy5D4
NcES8Hia7tG;>AoJ~ZwKY%N)$F6uLXH*DM6ngQl3@x^e)2_Fy57a3NR3p54%>H%~-+crMqBq#`J+~Cj|PP)8_0JwbW#-l+amSSF&P0!lzu%6}DTRR=Ikip{p
de#gaO<5`To1?U{puzB)zn_mhAt&0?d{54x@|~aZ`jD3KY5kvR#j}S2W;_aGl6-J{(ZnRy$gS2iKHIJm89DtBwD7NVLOZ2cJ^jKL+(^m@Z@uUK0vQSgten)$
4!f+wTw>flhNIJ27&IjGHN9S^Xmc<~>5g|qp`1k9?cF2T{M=;btt$3%%l=yYL^>EnZ!k#RbF@STixNiu0!ukb5($H7s4Bx1sVZMcd=7yS1#>~BH_3*w!%0HB
CNH8vH+WD{H}H$*MMn)K?Kq3d9R6qCRk^OPQA4XOJlSqIU~-DYKKhkz-3;5drkaqpwo=Sfh2ELda^e#v(JRy#t{MgA!lg!`l02rSW}R882*9T|nEHBKRN?QO
9-C!XQWOk1+}K2AwW$(9YyklGv@E1<o`*Q^%4u`(<PkqVPltV3+Y$Id?1kaDJ}(Q-{=HV`h}s|n`kn&u0G#kJfeKeqelluial+|II}<#!vB(>S2~L%<@9{GK
Y-k!eM?fp^5WGhWFwG~+CIfvsKH4|lN9WagZCYuaAlR)^<@eBWfT=xTmtQ#pWdb63F@nnV%*j6N@_i`f)`3ggq-pC{EBkV5@l;fP%S>cxIN?<6bOXsxYdoXe
0BMTCp{pXEAvq3)s{cb@MtiDn4jK>(18M?<i2;C~C7rnD#@1!2?jm&v=z8qvhz9aIDv5)fO!DD;h^rpyGR%d_kC7(5G5M&{R@M-EabfMs(i3jEiQ$uo=?~wP
*{#GK<4ZB%*V3XJP1U<yfHw`UU6!s1$W@F`;ELA7Die*7)o5<&8ab+2%07ZjiEJ8+xKbFRe_*N}Ont~>-3VyHuLuM$yk@GE_ym^m<-qo90qp1%L6?@GzxgEG
gQRTfHRjX@8og3ZMFy&8BAin%S=faQM>O?Nhozz5fkCv4DT;if!TM!KZxs9gK%CPwcJ?rz2lO%J>iN+vEN6vNpW)1Ifi^8?w?cjLWEIQtCkZT4nQ!(x!%SJw
%ux8AOFDh5-WFGQ`;<r<&Yem6-q?d0RvLJE2~kaXBfdu**<6|HC?0ci4)F0j>X@PvIj!rQR`G7j53)8C8n-<i8!^M}u5=@%lUBeQ5clK|@nKW;o4JzqGTJYh
y;uWO+fuh;hbG34gqNL9#6+C}?=(YHW3|_VEVjJirCmzldyl)8=bcn@p3<$y2hSqGh3$+}D@5o7%_mZk=*M5dw2D(e5vZ-_@RoCRDKODic}r!BWudlv{j95E
J^Fx_V?=Ub`fzdrZGV+|+E^BnW_xNyBy`ggx~8vNY)x)s(&-fciGUJ@%6w3{q`9{S0$&DS2kvEi@~CQ!I}<0e89X~uRar75!)=-}(~?EFGOqO5Dr^;Nw+vd;
*o9f-kwqr&=^F|(jn6R<^yy>o5AWvy?cuH9co+R?#NRnL@b4Xy>%R4A6^>pU9rFRVcJD)NB^98vik3hsqQ)4Ju@`Lh&IwD_9Pa{IXBjywRJZXOek((A?1Oe!
D?V}%xkbw5W1|aXf8C*GI^>ustitqk<_M2m(m3xfDlpdAuYg*-RW6i_0Iu;B8&Q2WFQwCd3#)KmQvVjMy%}-7B#g`Z5jor3S=54*udT1a<IYjHs@Csug5S(9
8e`B?$fQ`7cp>3)n<tin&obqIWRdO|b2Zhv^^SRI9Mh4?LQ;wGVlZ!xp#n()wkq=Mo1=)FD~Wz?+kb_)_YTa~++mKMtC`gF0Qj{5Un~}5#F84U3TSO78J^KC
1DmMc;-ts`q}E5}q_jmP*9!nH?&gAae`qvwSvAp6?oohf13VsN2L}6q#De*O(X87#GB_3eqB{U?4IU>sIDTjgk&pW#?DB!oj^o<0?#HsgRfYMXK#0Uz;PLy+
ru}PusU?@nPp2HGF2gq%o-CsS2d;vCdhprsE{QgHOA>5t>1o@8@L8KiMFYPd4mCm3pY(Q=!5-oTq+SJAa`+z&9xl0)JYKc}-^rrDpbJ*Y#V*!NE-<C$zzlKU
pO0*jJAJR$d}1^-i7-78Xo}5eQzAPrmzoj+(qHIq1?2}xTsNr919QVQ>^w2CiXT?Rdq-SF3t%ktI`!I0cvWx$|6G6JdMhn9lZV0*QzRkpE--NA9EYp|y>iLr
fD295{Ap5=X0z03T1U@U(=OqnRz5M*jZ940I|MjR0ESg8UY~HM4EWx=$A`bMZB_s7W^-f~77pjJ6!0si*(mzk(7;XdG#`vgs9XEnUmbzWq9p_ktJfpO$&Epc
;)d8D3<*na^T-iC1ISBG)SeFCLgG!HL!CmSA;mh;;nc&mf+)B8oqH2oJU!%|xZ#T2NM8L0XS($TmW@G{iLCgc2zTl!Qd@AU`0I><K4xF1?P@?J<NVV=RD#gj
Y2~7!T%fU`1ju}fI(42QMB~I$FU^+<OOP8%lPL1KX=H4(`1leq?``}Qo#ErQwBm?X5%xd5WE)U)HeA$`P~=1I+6%v9zSnjVs)Y}J%lH7{GBs3{^0Cd<S><or
EX;Opz|RwckX1nTEsB2C`-jhM5dNoSv9Ez$CR|;P^b#BCbu)#maXGQnRxhI+Net`>GBtjSSZ22LKHks;VgP}0PSFK^#fqqJH2a-fb`|k*vq6uLNL(#u!eCKI
LBo;7cB-k+r{ug}3cx!qD0MOoic@?%Qc|9SO&~##IpinSm2|9&u006GjGuSw4b+Y~dw?~~QGpQUB5_YZvZAcfM~VLh+g=hp;(O)Z<b;)bo^?a|9&DmpZL7tE
YoTau1>vcGOsu!=BRE-Ikqn*7R$)K2<ZHrK2%MnK`QJ~|FBO(-5ls?1{omOrKIln<odD+G-fIag?o#!%xwG}*9{R{$RF6@rHx?7A-F4EhhCSB1-vtI7H%443
J*(1N1`)eTz^-iVvob5}7b*O|w01{vn))PXd$T<|UR^V!h%;N=N2>URCIH40m)<zHCSm{S`{J0v-3Nc@gxpSLqNB*}Uk3#?l3<vhX?ridkhv(_k!q#Ngg_*h
$13>$>_BO@($>6wnUwFovXu}h%3Jig?kW$s$1vSsFuLBvZgK4EJ+2sftxc^PGWb>U`B;64`;={9CMe661RIFz--O@#1Z&!HPaz1k2mEv$$t|{-@)6)bmT0>!
^-(T!)atFgljnqK@f?JeYWnziPCVBkt$J#YhnaZ%ZIc)DwgP+@**a0zG2-w*u+hPc@hbnS9kr}60KQSyQR#WBxbKE9B4Qc`_yRzG-`iUJCO0(dR*w%O8jF3R
I;V5{Zz|aLX0VaibNJL6k9GEW?sLIcYI>w_@HwIubLphAyAM-yfM>m-=vCuC*BwcdfHQq1xeZ|H^3e|s9bXxp)%R4*d%FD~?J-NDJixAJDOwDfGgt$9Pwl8n
Jp35aNh=R5AuNKVcutgP<B;)u&U}4Dy5k6TIaDaCblKEdv{QAx&P5WX5rZV)-yM&6vk_P+@&X)1(AxO_H(#8qM7isj5ivR{%r3+Uj-_=L0d)aS=Y-TW_%3|r
y6f#+dN)(;Np^Yol$L8!sYUoz9?-f-K+E8XG*I!}tBKcd77a;i^vo8B?ty4>cMjulSrJtm5mzYyu!cyaEG#-bA1qx`+DbtZ1q|UliS7iI5%VB|a$9}C1O$yT
!+me^zf4NRf0Nlsp6|Z+p{apF`Zfkz%@%5ypuRBjvp0p-F@nLya_9Kco2<tYX8eLeREm8VfE4*JlW?JQM`aea>Spvq9T3`bc|z9$B^@H=QgCgbGMdf#lSUI!
azz#el}XkeK57)Tj9Ek=!(5vBNslqQ+8t1I|H<t=pUI<Uy#eeH>3i(>Av%wL*Aw*issr_Rz$5DFZh-?Oz}PMbh`BBOdwB6rGYgsjIvSBOLE^Fiot9}+@506-
Ei?Cg)heLVPZRJ@E%ruA&i~(y%L0k_D0^lPcl6^L_6nc5`BNrqO{11-9DYy=%flrB+ZB7#EG;C&IoCpa@IHX}?Z>M#wbYU;1+F$06uID(+jj9Jt8>qHC)6cE
go%sxy$zC>jE^^QqZACEpdg}7XBU9U{up+H2=zUO#5Do-aNRSdWk(7KK`KI60#erdkQY^`Oa)X$qi2@nAEVppB39`<N9yqh>9gtcfKb!$>%IuG|NgX*?cCxi
YTkrct<BiISD+ePBz@v?zf-A)#GwyN@qug7<NU9_rSY`4wj>yEoqFp9$3dk}IN_QxNHg^Qlb|QYiFAK3-VA@el|Xm^OQ?OaZIu}`KwIikMR|;cSX|j4a_khg
u<Zq+8B@Kl#dVt7-W--mIW7b#)-OgH%1{^?PHDFbQFc9M++|vTQmr?AoWoWwOmA<UeX|6}O%KM%O|J5TpK6`A5!wjuYW3+seeY|Wc-sA98M?arO)B_((jJGb
!WZSS;AHWr1YtI@c!B<RA;&i9$kS#OfZ{=rlwfH&BI#rk<7ls1qhL$gaVyovwecP`q~7lSLGvWzgqKcdX8HDA-RH@anBcN}GXV#JN4pI%q;=sSU1n`ttz{M^
tG-8}k+;EH^^nC=R%el$Jq^fz+IW)Ok_&i%ke@V2CGV#Ps05+3NrHCH*V{g|3D`~s+T5pydh;-hiFlwzy1PB0U>ED>dLi0w9SAjTHz$ktHa@2)wqI#4e|YuI
zJTS3;+%Y5g9vRmqkC7>^<5_cv2on{AZRQC;s<J>XK3Yd-49nOM&}vuwH?>$bgU9+8cWc)RhjnWxmt3oNx0s2{E$P1D@kLV1BA??_^13~^>mWQlV^Y>rb~;X
KMO!Gn{Do^l{W-I^*y4UTL>+n3&}>sfF}Mpa|M1*LbgS3#sryw&a!%sN)4>R0>>pGp}d)!mH*v<ZWL=|{guLs1H46jgMEB%lPx6)MZF}eql-<gh(L)MysxCk
S^q1sf=?CizjXj6o|?_79VI^HKisBD-%II#{ZpewG{Xb!qzMF6Z&Ga%Xp~qbCUGDe3M54eSQ8KCcR0J8LzL_Rugi*ScH_LLXf0S&_Pm=JkKVZ3y7f?*+9Z51
g8L5>qQ2UH9W&|3wX~+x;BQgRLT$OYD7D9~3j*aq(38gZdI$<p%_SR|%(S(DZ8=TTb*K+A8S<{^UW6i*y3I>J9@9*PL#z7FR_!Z8T3`iY!*(wc^ili9p~GaJ
1DvkS6hy-yc3Q?Tx1H0_yJ+&ob0j#0PE+NT!&euh$G=;@F3wZT$x@hF-45ZhtFAg?nQomoZwgr&`!o`?KP3b*p~U9~#|S_lu&<Q(m;Zp=sBh=(ymsegYsitK
`b21ig(g>QjHMZ7O1=cAq)%)aB9SM8z#5fKy)wZ4-!z;NHUsf&GiIdG`;~vwH*aW1&tn^kHiBN$-xdmY(hZEH{UEjT|8;qK_ZiS2XG7hCW{7*bwTpQj6wZ*J
Q(-`l3VD=Pn*4!jr;fTOj3kR1V#?#KR9jXVb%xd+M~R)M(jb-EPGalzXTauPUe{Fr?me29JT>)b^4be+F`B88ollcJ;En5N*W}Kj6bp2HAX!Fwn>aSeHg@#0
@QceYS&M55qEXs3qynqKuMYoU|LwQzNxxaqkA=0n@{`>K2ue5J34xBHxG5g;GT(sm`zOGk-GgMdE#B@Da{rYl)YJBxNVSjpwCv4}fLVoB{9>0ZHZLoTauaZs
(Dr}?(>{X|4Dgbo>WvI~a{M~+D)GhBxu|KXZq_bCfP8E3^~p}ozAvOK@W#qI!P2UdfdVbonbjG12wK~SCZ6Ij>T$s;6@b@GhcLt#8DpG*u%3g0wX2bpU8vLc
3}Xwax=%^5y?=g2ZvNW^=Vw@}+$K5Oc4Fr>?Z0SD#v!uh`rB#(pQ5UcU^2EKExBncZcgCQfk<u#z%(?3auQI0^$yS+ZSM!3B1br=9JD{LBLpA;IcCZzPdB7a
QCd$>jt)>ZbU)r@cV>nB!;XC-dmOvylIRbL>178uiIttKl#<yC==L-X@#-US;Z+q#?H+lk=^$z32NkibVLls1pQv(*f+aijF9MNb;b;w7)H-LdHn_;m;Js+x
kYhNkId&Du8ot&ZZG+<{@B3#1qHGQoTsd#|uN-YI&c()IhIwNV`F8lg<=}WUh51@CF*DGC3SB&J-{+-lW@>M5{K~j1psC&>7D$}f>&nHWN`V$hp~?z^^!yv(
cdjswjvMgXyDaAh^XB7~Ojfs%hg(hpR-Q-(s{m`9La#VCKg8wHIKzZ>IWPi0yJlZNs9@Eye=_ICKff^=Hgw?5KIb&_Ho2}TRx;8-d{m7I^<h82b(`!uy~gSE
_S#37GUY>~#?-CRriL=}KuSuZXT@-0(uH-*V!*Qg_#0~}R5Lg0NaKcT{bD|BJ~>UeBZxl?2L+BR3B2Rd?0_6YMB2NCVlkocRTot_23Q~rHCY8gF$IeLEM8s5
Jbvx3Y&NCVuwnZfQm99CVXE{S)ozzb4Hj2QL@Ag0;2|V;W~jzobY9?Eo$6UlKFYm?O){xpDj#&ut7b9I!Gx5i9ox0W)XPmNu;YfsrQYOFs5aupV)Y~QqYIa5
(lrl2Ye%JXr!s@auH)45B1~qPMS4Ysc)xG2SqC)ORMRu@0x>yoA?**j)g62@|H#EQ2bG%PqUAc6r~|)OH1x>U&7bCkkTi8H;NC&yOcI<spQEv}>Q(I9C;|c<
{>4*D%X98*i;cLGP>`~yP0z23OhOM)=GHV+81}1tAG0cqD)b$@{j3**ukMGZWalzRi}M%k3R6M_3~I;dNH+Tx_D^x@$ar41t}|Nt$X<LGU)SJ`A)a#2pJldw
@ym*)n{U+j%!_NcMAZHmPGeQ=Lp%>jDzS5k7w5Z#OjcGkW&)c+N=b+TQ|a#NF`ZHL?6Vc^c9fgd%ect<q5!D&W74wtR!0JWBtYBgAEqKidd&;vouIv#3ipp{
@;Tr7P51cSgRR2{%o3d$p_lc**Ouk63OBg3D7dkABUMtAclo^dO_ezgM4~-twDVajjN-ykxGH`Q6Jya0K*NvEyaYfw$s4NqFA#UhTuVJ{vdBQszNCpc8kyO{
aKjLe&=EZK{p=`akPVhJ!<?GKL6Ss0{a3;!x`uz~5H7v-o#P+0oXvdqA^IbJ{Q6P-Y9dKJ+}`wb5s4P~K;H`UVl-0SK==F&Z4Jcgnu`bs!DJN{^Y3Eyq4&B!
bJ4bFD3d1LDQ3mse|aqoMs#1b_oe~uKUfoG*Zd=9e{aT^&OrR7?*IRr*brV2^l%FawFI}#)RYx1VC1Z3oJBm&e0urABpWV+4(&|PjElAI^RhXfnE_iP<VQ86
YSL(zkaK<i3b544Z=IyT_<huuj?9*7Ab4M<bEy6y%G9@M&8wYgrc(o7DfeL3qqetlw1V$;?!Jtr1eO0yBF&7G0M1uC1w0D8CQ*WK+?G&Ui1xxFG%PQOlyqYf
&gS{vqL&F(;#X+X7LsI+cFUCYo6*|X-n64;U<U^QFydQPxn(o$ZfAlo`o9HOW%=@e?o!}_RbD%<$duwRZRBp|86N$ITA_S!E~)vU2kERTKkmmJ=Mf@YC4XAt
ag(_v?QbWQ99XMn3Kiy)jqJWW=cuy^B@~2UU|XqW{*=mtO4C}HpY4pvyjnLYFrs%7Y=W4NTMZzeOe>Sk<K#AEuE)ek0$n?6suj5cL^Ymsp@|Sds3$ZxoiCKG
Mu->x^$ru6fKGttGp#o9AyalDL0#ZLlF7;`K7W1f=|%`(`&JDADVRt|jO@}tPYnI6#4(V?UDa|jXdr)g`?DA@H^KiY(1g;OLw64-QT@kKQr8u~0%%Tk;P3Qb
2igMAEzT&rs4qw1L57jl#`t<+Bxd5BV{%CFXE|T&<qcd~KE|)OG{R}2<p|n-U{XfSxX3rkBjhyoAd&C4nFG?`%A3m2#c)WZ!Z#;puyXde%@uiN<YN+91Bk_v
wk_MTJ0t!NkERN2r4REth=TE+I;2e3iMU)k1o$WzHmhEL#5G0x|HT9!3(%+(s3v-Xd71FCIIP3$J%DTu8X4C{B7Ih1ex_?u<D5u>6yfqu>@|Vc4uZke+9dkV
>t6a8b?P|RfPhIes7o=%n4<u+sV=$d=&Pa=Of#=3@Y=!~3_Gi>p=FBB$}<sgRoR2cD*+$3m9v+5yhra!s6yB{EaFes#r84o2Bhg)OV~aBEFJCDkh>^)4H~z9
pW()6-14(K+$MEv3o1g?mH(HQCXySuzK_5t0T{T(n|lgWN?XV;CQw`>Fiij-%soP0Fhp-XjhV;soABgiwqR+YWn-<7mMy5sz~J5qH=WwL%x$;XIBzL+@R6g&
Fp2+~JH{@f^stDY_7#ja@jwTe-|#Va&G0p>;V@E1O%pq%*jBc6&twgfx!?r9r0nM_&&DO+g~;MZRoaYnX^fDIch6->v?)e!xX#FugGOq1?f}sDU2c!h7sNnG
M9OrZl{JkcYO*eMT!lRcwXOm>r-JW%2H#MI#X2+5&->*)tEAP1u~_<leCVUmg!k)E>4y2aH{f|c2T>)UD5q9NlmK>~B+q6?+OY?6?s{L}dTpWYAge(Z2H|Z{
J_)4R9uThNK#BGk92SKXG{jAoP3O9I%R5i5o1c|A(d{0kC#CL&HJBSM?4&~NjT)i9mxoV+*}<Uv!gb=M=!q&<Gxz?3VU(f^$HIiSAOZL7#KPX7q_=8I-yfwV
s1L$)<hc&J!f0gT>yNbnH@ev+)v9fj;V^Grk1g-#Y&(G6tiR6n2!vw2&Wi^fXGB-IHCi1*$^|w2qDT{{^eHS42#hEx>I<=fc9-$|Vq)(S;Z*feSk<iHHf?r<
xy!S`iHN|oE8=+Y93BRFQII#CEXGV*F!aL{LWAruS@q@m-Z}c9gk(yn-r&P9cKgqbfR3t|CI$ldrJnt)pevy_A>isJRp4@>!PniA>F>%C?!fuVJQe<}mO|rC
XWEu;MHKqg5?!sD1?92#PgF!lwnMItjNUZ{uHE1){b6~wH5<rY9m(|_LVos3WbgC)k$dNnf=P#sb=vwn-sQ$4>H`y<v*@-&)s7g#5k@>+)WHMTC#qq~qJ(c!
`*6h(-TpAuIzg=}z&r4nY{&9s+TYg*A&i266sd)WP2iImZeeM?bFs4RIV?!v_8)q>B>SBX*cbu5VN7}ow%=V}yfLS{7L#2WFSe7^FI4q3LR6TylG7V01(77L
l1`RvL^-PpKgoNOn}@oYd3PFUPkI;jTlGc#Md^y;r*1s@#RQIBbcB5}?e5L3DR`F$CyXYzy{AVf0Vi6tY$3QWFf0w<)QFKkYR#3-`*I)u*DVWEl&`V81Q-rw
I7Ae^!EEsgFm35LI6dq7V=6aOpbC?jJhOK}h19SckCn9%$)_W*BCQ64TF5bld<a4`?}HC*M2UOHJiD~e>IG<GgAUf4FZihL3(Wp|uL6wmXFEBnnY=<zb@>7&
aQ44Rdk$#;lj6(Yp7g>}ekW>72L5TwQd!hrdsJ7l6A#fRtc1i?1dnOJEODw01*}cvg`V<MI+Zf73hpc0F}U66V~<?ahiMn=^EN;AWR;u?8Y?hnPfC1_K*Srm
XP)EKW9s#BQ@c=bUJc{U4l_D%q?Nv*_cS-kIQ;b8ff9pEi05wZ&HS5vdA^RKSPK3b^eRU(pI4vrOZs>32(E1({}C_m=s-6~V8VwG%+KuA#;)^Z)(B|Yw!SkV
!}-87E{|2UJMsId151DGd97X`A3qK1HM8Ph*?>&x?4|gwM{|c>yGk|jb}i4dI$7Njp8Owg>|al%6-*AQpkSm#*T+)Q4Q=KJvb$R$p_?~T-mc9yk_~)$mwkoA
kpCnlCM9p(N%bW&7t#D_PHM;<+A_~85CqhkwrNf3-klo^-TkQ;mqU`opsC4IGlk){fGj})hS+~e{Ie96m7axsYki5RtQx$u7K%M=ckL*O8OcZBFTlw4G098a
Wzql;<x4wkW_+Ly151iE3jf%jp~4?=2D|O{(q!|7P&-QEr;)p+`+vrq{@Zmg)xPaZvicRElodw5*;QyxZT-C_crpYW$9o|<u#89GMQ6z`Y^@m$Ieo#_Ov7!T
3qRV2n}nh~e|A~LvBVGGvSFo<n)XgI+QzwMvrEZ=JB<|4ihqY;o?P*y@!*&a_-JH{bdDP-oK}>WCKt!tKWPmCeO<@sm?foq{Ep0tzJ(eGO?ZV1U3nG}w90OY
bCm5LI)exR56|=gd5cyvA<K?|i;qlKvoS<LI=ksOXK$Vm3KCP>16Q_@_s9BqxJd&$q7Q$U1FK408Ef(yOLyF5;pwl|%Z#1IS5P|p6%~G?=}KLSobgKsZ|Zd~
!>$S`4XYJ}7-uv{H6Ml{SL<mL=M^2RAo%mP<Y6(@?||>}^=QAbDT?fv8_)G7ar4dk-*o+}3f|(N6~g}g_%-k`gCyS7m}*oFtF-wv)2{Z$mM_(%D%iV5M-Bme
tWj!RnaHsRi3wNaj-qy8PEu^yVEXHQ0>-@{f}tSgFw%;zhyY)YujCVZ#|`O~>0)au=+Yih8ko$mC(6{8vLd4iDi3nRw1bbZNG8w438NjI#_k2_Dc3dT?3#MP
XHPOzUR6;tIrI69jlg+IT-ZuX^c%6QR|LTMxd<UkN};n;i*Za~3y4pArwDk6S1__{XP5lS7O$@^9qrml(L%H%;k;P$n|yNqr0NRqC_yZA1MT_ciu`O`x)iP-
-)PO6_C_k@DB9Jk!L!%w1$m%o9v)#Ok<B2sVu22pTJu{ZAy9f;kgJkZB_eQq``P3``Lkfl!q2eA)d#<Dg2R&Q6=cl{`_W#^6tK<2*q1hc&FdiVnT12RPvz<t
3ZPR%g+IMs&vlVsH{y0s-MOYwqeC8GnEGkG>Xo7L5M&u=HJw(^$he(`idBrAxeb38_}Ie3(X=<;&?1xQNm1}Pl-&{dmu<9LH*p$SeB$g{<mW^V;gTiP-B_Td
*2K%l)ZBFoW|SX#iE1WFB989<_{T53+LO@V>f*YUfw;L{%`Jl>ldg{^RS|<7)mSjq;6lu;Y~JEa%c6K8Zf{^<pplPiBo|XG=$F*&<FHR#E+A)KxvO+ZS~SYJ
w&&iu7NsIyFjmEDT~vZ2m(Pgk$9$*RC@{4xPNd}YrvPnAt%CaRm2fqcXM=))FROtHeWgU07%L5z$$2}Zhu};WTo?=BjXyI+{KAGqsl0A>hM*SB5zCCVtZXFm
H(O81#?0RFBqy5*bXMe};JF6fTr(yBRcLk7De^#`WubfL$O41t{?78*I-IQSlKxf9W_@Mivi7DBJ?Xmdw!*FnsU9esuA?m+Dk|<JyJ#2B?>5Fv3YR)|sL_e+
{ZM5`90iSI{VOl{ModFzF$+?2NzsqUPg}=J>%i1*72tiQikxT<PoZ94e!7^Fv1CnKyKs--w7M!gi=vpTh3-cuFsv+6ojYP`)(NL#<!!Mtx}-Lt0BWp;hST=7
+FSR;M`$Nhv8^M9LOCRJ@n=j7NweV!m3JEK)66Zp|JAy>vs{B*<{ds3s?*#><C1mU=9XzsN;1N5!ZK{@V8#rrXh!h?^P8{6Ql-(R%Q=d>TS$o!$YmDCpTSzd
kf&}0QE&_^ghu)*nn4NEPe1;P({4BM%sLBWQ}Wtaw|ES)jh3*ak<9kgw{fpgW5&BWxy>yyCCUyzDR$QeQ#V7~xNpA5=oql>Fns!3+2}u6(oa9yALSC9R@Dfr
Q|0V@O9_*jkiH3@yC>k+wbh$<$?t=M$5Nx;229_I7mU!jIb5wb{cwOMaz3-9$|JFse%FUF6XL%@@zFWO**_?FonY_70!y?|;<NJ!vZhQ9FLt4cc-7GzKKZt6
cHA-E4Wh#HXakjyJ@)1yWTm?miS=eRnw%^rk1v^?BU9*Hl~{}9BE)axZ9k=(F=aAKwrb|vS7ea}i;SGLh~+}LYJCwV7Jj4i82l_kvRCj!t(#ucZ(j5wdkGMz
85es(Xtkzg12>S*atI45RX0ZPI-$!CGmDkmItzM@nR2gvV4li-R%b=XA<Sy3dDa9m&F$01h9Q;q@q5A6wsxH-<Fk`u9WJ}pTgNlnS;}Oa0DdIgWjrO3pN-_~
09<nU?%Z?E!eV7$2krl>mx`FGtH|39IO~|2ge=+tskFlQYf8w|4_vgrVdnd#6h;Cli|SSfBC49UnO6VhZvRwDoWkgTryGo@cYVl7eIE4|w4IIKF22SdfL+zX
*0VXQVoFZVPy85fKY+}^I-Ds&^4NRCTz;Cba;v~xkkufesrh%BkNc|bm+%ipr9fyNrzGM?5A`&Q@QEySW`K6saSKqyf&A|lEsV^JQlQUnd6X39h30PLfwvgB
q-eUH2RV^)Cy8b_*&Q-z&znlgoEOG~C3IZazN3Q~Wnvf2?2@iFZCs?5H6T4ii{8V3ed_cN&{@#xg8yKcS9aFPu{Um$*7-VoDORCcpF_E;_+$nTyx=WN&lMdo
!Y&*qpL@P-9?Ex?OAF%6LOt77P53M|8uvig<hv*KvL&W^XBOn#2?P%NfvEI@l|hP@DNJ#oHYpr%9>Gl<CCf2+S)(bQz3hEH1d>4v1!XKM^fmvHnjo}i%IF&Z
i!zat{??b|7wMdwHk~J$uzYiW6BA3Y`Nt&(`rEkHLZm&kFarhoK4VM64?okHM}<?iIM?*$Wa=)sKSZ1*gQ(+0kUDs&1|}cYZdOuOy>HSux+(#Eiu{M*w#~Qx
N;1wSuK5h<1~j-uroq#P&8^ODR0#x4X?C||vN2x@WaEBLtP6O-ejiBA{$b>aulDm&i4|KqBCUWZSjmoUu%d@V(OV+{7UwB3!xz-_TI-88_=p9Zff+9={PVm~
fF5&?n(l5*yD69047ongf(3Fm0Xu$kx9v~E%z(ktrDScd_B`sGyw)@EgZdEpt45xXJ^E+BLy(n6Lb4g%?vrNBOpbE`d?Y$L^~n4`M+SSzB<|vJh@IN%AZ*rz
O;urCh;`{59Jp=h<`ryYCZFDjQ1e`sBr8%)QU6&!$yki=Pl7gz{2A4&m5NmaEywB*M;-aLeAq<g%s~96C(e6<XxhEH`8N?g@X6BO|LnPu?=>#mOZ|$k`z{YJ
3C+(EX-HNTWC)#^EZ^;6O=*xu*F=t@h7AP-?C{VS5<_#g+iy_3x`?2yW0{Y2SjJ_F)&+mlXQIH}?DFS1RZ{W3zjyHInhP;@*4Y}HoIpUJ7Oo>LIwMgShfoTV
>ie}SiVA#ag3)g%_qb{4xQP?V;C}Y@vuL+Ur1p%QRKjz=o;D_``ATq*Ubu0?Lb+1$`wn|E49sj!HGPbF$3!gyi`a0!g8)3Sh`@95SMlsSxd!~fpaCAG=?FEh
`}(j(!?><-l$l%dGq^7%V7uAKUJQg!Nvy$HHptZ;!>ywJQdB#Nmx@qBnmbnQbckHv_nt_I-8xT5r$!;09gNAmm}0jc1Is`sNQ7opQF}x6JX(-t@c?s5Fj{B-
B{Z$`(La;tS?Es-M}olkPgWA?X7SRX{|^aORCA+tZ*Qv6%sn=;2RF0}9(?{9f&Z$j^~*t1rJn}?>x@N~&zX%;HVEMqcjfLa_=uG-`?e5lt282q(j0JLj-0ft
5b|JW5MeF(u`EW)i>JIsyj<_hrwg8@di^5D#^rj(4|FA6r{&e)mx*YsQ&=2cwX@|@tsMLOM&Yz+QFYWoX&Y!t6P!$^AkM{vnw@a1iZstQ1{C88v|B3$%>9db
hgh@gUu=$qfa_##IieJ69fKZ>+wYBq^Hb<?)m0oSM-|9r4!wER?8wD<PR<Sja#f>GF^YZcX@A9u91N-EKWiJ3Qkz?!`8RQ)HYrSFHgzPn!Dc{VE1}Y-1sKPL
gDIOAtOXr<Kgp#>2KYDY?%Xp365&fHl}}9eEVxt9j>PANyA#cJ$CJEHtz|9)luSMtK&9+ITlsK2^R+qjVwIUs7BT<W^hmDG3in-(Ny?ywd}U9CpnwE3e_>R#
mSTZQMva;(60SYLu=b``Jby~Zy{^1eQnEO_k0g`hZ+b+c+Tf6N_$FKAQN22khwk`njrP2Khi+=RptHJ=4mj+-OdG(MrW9M_rdi0GC4M3&GqZiX98Rc`AKdy`
Rs#|toSWghl&L9`!Ex>kZyBD^FfqLs69o&On9E#W``PW;qMe<Ir|9TMj}#DpsR~ySJiOjsi`T){WE<IW9j*6_B)Gq{r-J1s-P$^F)Fq}YxKR{<v-;|Gkz@gU
w>{5Lc%-%!)%rHjF!5;TF~d|cH<5&?j>UgU#37-G8I?y5aB;-tIH5G^98AH!IFCtyM5f&-gQCR4Y+Vjg9t8=Qc}kTGi>?1C!Qsl`9{c$AU-Mek%U^$9O5!0`
*Rnyw9}bNS(V!<rH-5|*jw7L)O8G^~9C@|h0D2s#WK`pZi}9=~o*M_i5y-5TX(h0Nvy!w-=i<Sw^$9KiTjF!v#*_S7g_YcnfW~qdFEkf5wV#6JF3#vydYC08
#_&0XaUZfq14j}*u^ci?M)umujr!zu)T%E8Lkx)_{jGfZj<T}XlC68=MQ1f!l1%j}8s`z|`oQnPq-aP5&$v9IR%qZOe{8!qi^)*3%E989gjL`}E$JqgsdCPF
zrPm3?UkS3zGP;g2!fEpTc$w%*VuL`r&{S?N;!rEc=nWJUeSz|@_L`K1VL17`05@+d{-jOxsaYGO6-QqV*Lb6hvPgXVhZQt>O|*jZ4w`e&SS9(Uq6^Fo7VIs
jExoWrc%l3(niXp=A1VQdOc7t)zf5u78DzbqGn^<gSIt%&}n=Ja^1LvvmjGV&bgA1lw1i^DHxC=VaBJ8_LF?#Rsv0b+5t-ER_f`Lv&y@wFf}lFNktSXM~;Fo
{6y0bWaA0|#9`!GvTnXYEcyCltRFA)bIa?y`<y{`D90GoVgUv_fn|Nb3~9T(;2R+${vidtSM^pDoSj(FsfQ=kucZhB{dMuSDt%r-zpjcg$>))9+@y^a&V^Tv
Eqfc#alXi-4@jI106FoL<fwEJwg?ZNVr9t!Ry(qb8*yI#Vu3Wip|^vQG0WILZ?bYIioXS+n;n-t4uJ%FfZ>G*(GuTEYHGoYLU6AR1LUNrw1WIwOWoB(ul?gh
f?1u&>CY#P+*3ZA>u~~f^&fjO2IH^`w<hIN(w9#eB%=nn79oCiV=I6Noz2Q@iJ{J4eVI`Tl-ryA9?lQC?#+TvAZ;w8HS9Ju@Jo{dEh;d~JsrT;_ej7pq#DXY
!~%cPC6;&)kW;m2nUA4;Zf<xTV#IU5YmHJc$wJ^u`6Fgx0FH+v)5$(s&}=N=VnR7Ulf8BY#SR_e{1SQ~ZF=OV@N+*G0hB}TuOT-b1hRTYjJtR*6t^T<-}i}z
F)}gGU=5u{qmf>T_g73dO~cvsGJA#!ku*M6lsq+p@wIk}cP``oW^NhOSFteRrfww{muqegWVvN<_EKwl0Yk1w5wYgj?b+wEdN6b()WE!>EBso=%v49`XUrDD
^hMa-8fWx|)Yd7?IBIH6zfmkLx>77Bjze6eH8z-Kd=<}anYFTEOSymYSO8Aj1)p}4ct|3J!lE9G6HG66LU~rZgFJw6jm5DBgoLO<&}~$v*I$hoDCKjA{>$u|
^}g0uq}5EbZxM8;j8!!YPf*;<N9K6F(A#z?<S+&EQk!1^h3__1Eo^6y*Ha4S3CD(I$0;wQp40u>1tB5mqWsugvV)z#pT1u07_z+4K3RdBU#K#Mdo7X$BYclm
U-FoL(2e#z4z|uq4hHb6*2I70Hklo~A0Ep>L|mD;$mN{|lYf9)Lo;fAs;#O*LezG&hTA%6)mNff#h`G#@k1o?cRb*<U3sNWb2g_UT=Jfnx7<xFzfB!9+*Dq$
#bH6;PDVk)Z8jKWjD+6GhE^BhbQULzO?=*gmSc;TxVj>tU7F7L6PYPenKPQ)HF>egrY}>^hCbf5ZB9$IEkcD~H_u<pHznIn!m0cIVH(Pi$^x!Wb~;>e3dw6z
t7?K1{~nK!HQvv#ReMBQzwCL34lKsJG9f1IM6lt?qDVy`+)uJ32Gtblfbf;Fk-MMa())vLo*-Mig{#2fVONN2TwV~Z7dh7-Rzla|FLFn}xX(uR(9n!Ae)*V`
@$Z8`Ha8cVQ*AS3QBl0V=$Qfj|CIxh<u{e3M_u9OssmDz(#Hx?dBI?Hl_4NtVGyCF8oFGg#-2ycGwJk3-o`D1NWjeL*r>5WW+JJQ(iwJePOE{b?`XocwWy=v
8+~xVCfA?-yJjw1rLMmUA2057PIK2Gq0*Lyz$D_JG_DI!9+RFd4z1;4L6LgaF9djO2cWqv)YjiiO|<81V{EJO4SgeY%Ev&CJgEA^IzrBtYJRhW?Z%eaBlJQt
vRT7G`qIiAR$01Lz^g3>%Tf_Z<kX7sRJoP)*&7u^q9p=n%?82g5>>GVF0GttVca@;qiUj926UR*KpK3qFH((xoR|b`t|#-=v=_vMV8CDzv-(T(f-n4O&`k*s
1mv%mS`BVIucio!iE~Y{vF;`FM!~qpvY=~QPI)oVrpiFk<LPh~bp}Q1VfYp|j!fy)U!ntyHo<j$&!k1wU)wm#Y~V%SYBhNl;q@)xY5^4EniHig_DkMMpo|7E
;LVrI!w7Hq4{<@db|koM#rzvFt?5jX%>F0RuPuir99T*<G?GV~iM7UcW<DhAOh?+95CG#o711(6ccLaxS(0aq{&2B_h(xyh*il#g`w)l4KVbFa+mtdCWDY72
Ge6Tr-=R1sD+HG)Nnheaf1ntHSv7;C9?JQ6L($>;KM2_14uV$90cQq~6VFP;kg|bV-iw-vOmaixLkQ=dVJ{tw>?Fy~-`IUHc<BZQ(yzF91=0@;iHoUHixV(u
zT$78YBbN4lcf*2l~0^WL(Wtx>tFWpOU;on%*Cvr<t<v+ok|I-Zbv}Vb?xpxDSv-R>6L$B&S1)PUjRA{oY^jrWCdw6SNyCg10zaVWM1rT>C|^P8>pO)pzf9c
m5LD{Oks+nS`+yZjap#M`o<9zS}_SwDpHb<b-6@}P8S3|>7PuM70wSEw!0OQuzpV70HFsXi9Hr_%#2v+SRk1<hVbpodoZpp%lq_pGl)hAuW^|`2i6-y9ROIX
qRqf&YiFh@574$}2Lck0VKAw3V6~WUHAXL{pVu9pM(r$dbWJz}EzH5YVJOcN$_!lAc#zbO;m@=thi0#x2grXih#GPNp@o(U1-pV?-X7CBsUS}*tfm*k+^S)6
H6W)UFYSn*B3VetFxhUISE?D*cxsviAJwxwAEd2%Y&&dYDNZ~LiGfz?9~V;0I*qd}&}Bya8J?1!YMZ}v?7775|Fc733*E1E2;cHriuxr^H(qf>j)7iok~8wP
(OjmO?pn3=_o)ZXQ8LJf9Nr5V?&r&!YiXLxIn|eFcB>2JtO(p;P~8$G!f^E)-Zd7<_4w#omSkxglDWLE0BE4Q2ZxlAK;F=S05f7MvnO4eDn7Q_MoJJf3(sf&
6Q^%6w=Z&ojACbNH|_EwKtMR%RhzpH!5dDeSmE^f1KQRo&!cyxQmqD~8&m{s^hp3h68`69BUDwgFBBjJA`${q(i-NuQF;wzauXvFyehK|9$fo1E1kpCr_4^(
NngiiAcG~`8Xz*pZdSqK6JzU^DAkWLK~$WcH;+0`<RO{JkRS$fGkiCxZ<i2<!5K;ljKf%FznA?chM5{vzpzeagYZp)|G9u{i%@)d<y9(bM4zqo4Ge<rp}*ei
H4$%b@O6Hgo|N1i=Lm|zGwY?Nl>7s~gO@8~0K>z#(4+pmJ-NyO?U!9$gBBUL#0yW4nuAXfH6W=oqtMCC+a@xR12asBbW17VVhb+plK=*laK#wI1}F(0ZWavq
B0E6hX;uw=&y%XhbA7`|32=Sk4&r#-8#Wk%eL?#M7?UPot}DXt({oT)G|plLBF4R~!lq>tdv3WvyH-q?;r@Qj>pnmX^O_YFPz=#B-d!v|!Ic_fm6@omIa|SS
wI5r89Qh%(=iew~z&rZ5;$@1z93aN7IiWZ<f4bK73&-|yO$D%RBOH&G-BpO8Z(8Eo6{P3FjO?V{o1iA$w5%MC`0kvy2I-NGig^M;ygxt5rV9QS&@!|!=BWW7
(lRf}my+*sI)I5AM_Lu_2AD3pN|ps}cyS+joVXJq7HexTEI6vkv@;8|?r0kNWluzUNH=0$Sb;IXB)$`n;%u=LPLi0qcNR^5GG(mn(7&O^i}cO^$Ky$06hq5U
RldCXSHL!!D-&llzs{-r^}Yj<?S@9U10Qy2T-$X&4f^%)>2*cAi93n$hl4)X@*29j7=YKN8u~gmU;0e;Z;^u4QP*47%=gXk3;!%zZc(Kz!7%IJbej)^b{FjM
CL&pTa&JzQ4yE$RJD8LKxaFmV2lhuhvJ9&pd&JokE)hSqTfHf?=ygzk{tRlcqMh0Y0Q87U7L6gUu`a-!zzz&BUv-Y9t@Tw>a8+w1DXb%MR>1z{c&)QC66$W#
3ZCpa=u{GHNr>qWy&67t3-QW~pq`dEMy1Z>EAjdi;C-DFq+(aAEE3sD&nOk+%ut!TRc{!SjRC%#t8@2OWJI1J+(1bb(F{Q?2xK5Y-%cOz3ao*Ezw^CKw|U8E
8dF1TSNLbxM12~2q2xTwx1U;yJmHbSaY3Z;zz0nQlq*+7cTkl67NAVwI|Kn(bAs>M81B7Jj~pxpp3_Jfv?867o$Hsd;rL!uxR~_aBe|%EyQ`u2+${j0nwV3V
XE}#9YTUAH_`I0M5J_n8XnoY3`|2at9<?f~79~$j-U%x1md8dpD|yY~bl)8IfF;^#obg`hlhV4q!$TGY0xH}fyu*$$(*ItOZ=-&ow^*phCQ>5<cx}mtK`cD;
%prwmo{A&RxS7k}#Ud(@*sfz{UMJIYcYVXd`)$qh7ZTtLm*E<s0$ar_tX&ixyViroSJoN3z>5HT9P(N2Lag+dz_T0wgv_Jt>UBe|JK0b7kHp%hHmy}Lnycu=
-8BpqvnFtiGmb`Nowl0Ltf__08++iL)7eo<88Q*VOkXdLaeu_Tb@^~BikFFAogk!!j6xHyQXr=w+}94UIQ@jZlUZ5J<DvPsk|zjU<!4+;NH^>EJG<D>0`Hks
RpE-$G_dF2p87xXDHwJ)Co>xK-7+I~G&=U0An4;7xsm+o>jLG}YgTXihRPr9Gj+?H&PF;Ok|=RnaA=ee{`COcdtnNYD{5)F@`P7t>CUG<86eq9T2aCkm(_0=
)$}N9HUv}HxQxLQ^gq1iv_~TFP-RssB3sedD-Kf3x1^m5_kEL3!$taJh87!jxRJwFaMpmk@5lW=W%>kf>%;G$O^T3eD<<zG0ivHseqyHxy?o^yYEv3~#3xYE
vq^t0sj0*}dFLNR2Ru%>$0PI`1A>33p8Y}QLGBmy?2G;6IOGnKV2IOLz+LZ0R9`-xGQEkhtAuBbkTgaIGX<>{L)X-yPkZOb;fQobHHxmr(Q5;+=j{8%$)?%w
M#TAhZ<TGzV>`|!Q*~2xuNHs_*04o-yFy5^#5gxj9y;ce!i>NY5TMe^NBJoC9+Gbc?p2DOk6!09JxE62@70F*pN5C`MpMq%F?gGxBfA?%gv7vBmp3y$Cc;A)
|8siqz@$^)W18FtHKKE~B4<MTjiT0d{1jS#EPm+aolv#+ap$Dj7@W5kC;aoJE<n`Lnrod-)%L}B5twf|520VJQ{$8#H;f~l>H-g!iT_elnfKO_3f|@6HCmHg
_gpF}ekO}qiyQ(4*w&$ZZmc&M@)8NlTMzxdAvqzqE{R_u{JbtS;PMqP<~eW|9Ztl`GB}%bVlw5R|IH8|LrsBYn5`pxmS!iZtw=!R{QAINeXBQc|0HOPA1tR4
!ruBM`CW;g5Rg2FoCt!+;#MEoC6jR2I%?0zK_hw(U}%4&(YAW+nt^4_w#LiIz@IL~Y#KCSrue$IJuyxG+@^4ceH7uoByQ2g4NbaI*#LtiXc2VL(yt_cWlCmR
tK!cwLf~%<hm;3hem2-)2}Rggg!nx7Bmdue&J_%9*+rNHl18pMv!r|j2x-K6zST(@v-cs)jmt`F40OULN2(Bfk?!#*$}d91?&`yn)r+w#f<1pT${f)N#3}t2
>ms2DTdUZ5)|ji<csT-c3o(DyWu{qSuY;d3!<&qv?Qbs$;K*(u6JlWuz)k(BKRk2aLR-@_ul_M_2cIdH*<gFI@=JpuyO`v!iW5WFMSxj}Go!*Uk)Gr<<$v>y
wFk`5tmz4#qypCTUWhRFT@B6<5rxC1oJs2sH{!Y>R7EWkPfuN~PS4ABGtUXOhROYzTnPUmei^PjHY_{%yBFb?&?^<an%FJ3G~;=2s;(rlcH&OZJl`%?^fc`?
nn$elyKRe|E=8nXsf@FjYtu9Az2u}pG}>D_;$^1tYTqL&rYuOpu_N;QrBD|Fu5UDLB|?dC>QWGVORM~#YA6PC^$_DnDdZeYQ*jDSpZ!;e%&aC8IZPL1wC=XI
57Koq;t?`NN8p%^M#o)4oEby1kZCjh@7Ar~;OYa7Wp^>^Sh{6FFA>=X6q;W2{V0C2+1~R7=q~{k*+UNE!@7zvUSxeJ4p0e>ppTrpgrBHClu`v@^bHIzq|yIW
ZdpV-ggoTtRxB}OJ>qpAA03-^9qC<`6482lO^w^?k}5)-aq$l?2L&7Z9^|2!BC998#be^oyZq<nxfgCuIs04>&v%{BfE8K`4lGkmfVR?H(&NuS_-w4pX$HN-
J4QJ34;amjv=e(4Lc>z};_H6#SnZ)d5PT>g60U1pcYfal;>RX1z7k@+2V}yq$t~>-i3G+>P5YxWbgpIf7<>V{<=%><V+qyZ3Gjn6t?V1tz9*C-z}ynpj(z)p
d`cEplJi=~_kdzK&wDAG5ZdXb0vHY902rU7ZlOEfSdU%2)I@c+z^IG_eV>Xg%t*3uleKwJJ|Yc(EM<K8UsbP<xsw+V3hK_m`)FbesU3;=S&y#%G)>G8c6DWp
*p$!3`ZL(asp1cJ)Nd!Eo`#RE8Ec%14m4sTpeyCwBK8h~!NGn0x7;O?TMRkdnm`p(*Wwu(Za@8$2DvB*q>SkT2Ha+C#vFA(S!&3=f`h>ylbb`VGc;{|x6<ah
Tooy^{rXHq_|kzlKH?;7AJoN<MQ9jP7qQ$6jd*Ei5gv&i;BDIRG6BN?lgW1Ay5+g$L&oK}cBp@lw0eehYyLEJ2;e`!b_$WR?uES_gNRwKd{`%3;v<^dM-*h%
X_>SG)msF=xHOhaAn7#-GWuAJ=gf`y1#=5SB*k=2$*C8oX-f_i))mogHB1ZKUPS78N6obtm(iUL|GG72`x5L2BW_-IX~LRx(|ExezXj~xNPHc4%W{JjXcIvZ
V+*6)j#OpkF9*_|;Sp{YVQpJ8rVPqyr+RgfQvfNH8IA}EZ}8O^#gT-DgEbu)0jYHiu0M*T;F_Rr{E`uS$*|<@K=AO>W&*qWjHRXB)0*mJQq0%7RtI*gx-j>1
FBke>)_m~&dFmv&HA<84HTWR{@smYij~_s&Gc0%NBz44Vbh?b<t%7_B?I3(5zF$<@`&F&&N6&ST#BJ|;s<XXoSrO$F?h%}1a)Lomn+`t%v4(l(Y=qK!mx^VE
@JzG%WZCNeSo+<x5)M~}3}Mj!r>DTQ@wr(G=gJ&zc^kk46G9c=vgm|hWQVO`adeYLPgY|tx7_<b2~ytV5`b+ZBcfd#YSKq+{mA5ZQnEAQ=c6%PDcB25OLW_f
p7BoL;rkWACoy-QT1pk>y_!_o9r&wsMSCPM<m;Y>jC|gP3L~rrAZQCHL=jXpJLaQ*Oro;cDwW)L$gq1)`WDK>@t6MqnOaP`=}LuZpva;ZI03-tdrBJ3SV4mN
CE`D*Ci<M-6(r=FKZ*)&0^T&g#nk?!+*JeZ$)eAEe%Td80ySBQSz-MzKkv7EYPmJ~=phK?7>*368@nSEUqbT!psA+b#RrC)vaigJ2M7jcS(5JAeNoZ~_3b#Z
WR{cA^iEBteTRTSQqTtDAce?>=NA}a>n#LwZz2CI@spzO#Ha#}R&pC|wA2#KkwUSb2BKSV&D!)^4!uW7U$Tp5Y1Y_#&r3Ow|G!WA?XdCzJjndw@(58^sQsbK
qFENLR@_T;rFT1h6?m~rwICloc$rX;HZ!X1>w!c?3pI4;q$b_M^nm6gWAS{f?=35YOpaesH%JGzx(%;K31jj0hzyq8Xn{Pp3D5eXSWaVkg>a?|Fzna(?ke6l
EvMKlb)f&89!yBJ*x*B%Ute=T;2mEzV6Q+fM(KPPa5x<-MnB>MPbFw*%Uar1m=<uj;Vme9d?@V!UNIOUua`fA#w%<0g((h#=5BG3bc8kD6}tRIwLICK6Q>fh
VeJ=)mzpVot5&0`?J_Tj!b`2LQBQ<4Kg+*bdZ&gs9dgM-!3^jzSwzoeA_O8-;s6H;t0ndtwSQa5_nzxAY*69R;U<m5g@H&ak@owoZv54`M&)J<cyY!q#3#;!
gJZY>j0b_mu%qM<FLON|w~?UDC3_OrJ+u-W`fvKp(e7seL7L#PsyJlP<j3V})`=IA^`Mi|<7A4F>lEKA^|_L~EO5Nch73?#AgcEu<r2{F9}?`i0JZua+7s!h
&TM1S056NV4hqDF(bC0Dw_`+SWtBH_qI8as9_-XmDa51UT`Wu!C?p?S#bJZ1B8P}lT%FwOmja;y?KB4>_VQqkaf%DEWG<7Csa&|*f>IcRh|W8?Kuf#^e^l$<
@yzEdR%NxOpAMj@j?^}*Naj=z4dNd^jFFrF2)aG2p3J}{4Rb+r+Qm6Z6x01<%lrK_ZSy^l%*QY#D*fU%_cW!as)?90e}VHUY>{+v&k>*xjMg;DxTsL;+Y(g_
+tGMTO;_L3rHdYPg*!+{Etle!-tUNb5{q%i#*bve;{oIL{`YmTRPp`N|E?5bR*g?UuQ4ZWJg&Gs^EFv1GvKafCL5BQ<t9cq8%@%1*-k}AcI3BlkPfMEhg$N1
vtG#$dh2R-7PVK~6zKR(k$QyZ1brBNQXk_RqPse9!86f#*o8-$^ZH)V$M8}6VacaV&A<zA?t$$*7SAlEbsu81sr7|o>Gg)G2+loXMhQGo>zk0-ltNQy2?kR`
=D&zWPwynjo>d!Ig!cpBC$sDMvP5xkUy|@gnzwht<&D1ruWbfGd1~U~m1cbhphxK4<A@VsudeC@zidrUlcFc8cU~C;u;x=8Epym1J~E&=%G3vAq1GfcZMvPC
6<?J4S+sV43*sI1<2}lNEQY=398iUtKiKpqc1Ln<S;Z(#5TKx9<ZSJSazv<_Kj{6RO>U7j2_e!~NruQ-eEob0<@yD%DH{Xz<V+Y7Eq{tp0~6BspV}vdn5vEb
Sx6X-&J5r7)%24gfQoJrrH?VPcGvXGW>_2ZjBfQuy%T$b(E#=Gz}tzliBw2hUB(U0l?=Jt7&t9DS7#nT@(x`SCH+}XX_h<=d}J!CSQQ^?wY^32xl!`L(~aZm
$$EpEpBcXYil3M!DY1EW&C^q$d<hj|nV5}8#oR(~m3%r9SBb!exW6b{&C+Oa(A#w7C|I52jODT6ev@3V5HFSHCPF!3(%xfHI=f#3Pa#|-3t6?PI5Wz=Uj<}k
epac?FE82y7CNMfz}|&q9D$R*{A*xpOCSM%a5?{g>lO~3ieu{7PU#CG_sHKLSAN1CmU#ht?be&=mgx#h;^hS=R-IEhz?(Ueq8#|u^H{v;;rfzFiIlH>6MguF
mw|-obSs+*AyG$B8|HtfGH+0VAEtwt9#c~CEsHv#ZSDFU4HeXc;!x`|ny7&XO{U=v&*@j?TVVKpIvz&q1#w`iq?mt*X<4EWTxm6n<fLz$TOLAba)66@xdeGX
<uhsXgr)M<Ui`^&pq$xyo^t1$$h2nsh&9mwOMyX|$k6$mu7g>!HR#CaFEm^w+?h^vcbqEYln@L66mNIaMGxRZb~&tikrMUJ^=$9ofsHx3)4A!ZJE~v<jb4Di
>x8@0o3>GZG>(L{9~7>_Od+SGsrI*$|JYK@voQQO|8HVGu<TDu^GxuOMw3~P*5LcNeleR4>oJy`<4CE1o6yv8O#a`qs?AM5SWT^IJ~<eGI&e79kF^&Ujf`@=
qd<`f7fg0IjMd=hc9peAm)F1_x=9dXySWdfeMci6gnqQOSO#u=dJv_6&Csec0H2ZjJQ;71+pcy6aXek0W8#h=KNMQA2dXOIT0UpqWVUW#!dYDFpvwX-#)Sqa
T~+weVCRzcpbIv*Y-CdvES7w!8_gN)nBnri91qqAS8#AnL_n7M*p(cU1}=<Xusc{<5|6w%IpWc~0y#%$1rAyay0}T-XPI;b868+ek|DTuJn^!X#=`3gnXEyu
U}~5l;!*#4+IeQ1DH@ttAcE2U?>LXBoG9v3TpH;9;&QAaaNJO6ovleWybyELO99I5y%b8~pHXXmZ5j7IthN`6VlQ8}_&czGPEj>HKjkRheUS?5G%w8BW1W@>
$Cp#II|Erb+aAQ9!cW}48;g;c6xT+t%<Ms;IwqMzl3n5L!4BTQ{Q597CC@96bX&$)T4kr9Tc|+D$T{Ukgl~;@LlWB{F*?M855C0Z3e+PdG%PF5YARsPV|(Dx
%>a8J9mj`plGAok<l);x>F19hmqcioiY*yEh2;7U;O>$XRkB~>s)9N<V2#Ib@2l}~PSBP6XpBJfQ@Z-qo!zqn5+3}3mdU`QpFyCd9ZoK2EU;^NtNpmx!yoeU
9R;9u#d)m`W+uolfc$=#O2_0kId)Z3#`7oG-d?LxfLy;<BQ@CcC7(JJW*3;}N1N|h685P@Kc2ow>|CXqrLMLTj#3_64ILAvMHLHZ+zAGK04tQ?KGu7470zT+
snzRw9?{d&QH0Np$T9}r$C<yrLO^k1z*5j@%^$>IaJ7$fBYT@7XIFTiKAbooy^Hw8oEg9TP;hJoqlc3=dXZ4@t{;8ExEgK8SEm-bPje3tAJ~~}K>=8^6z+cK
7)C4%=HvGVv*7%2mM_a4Bww$iKBmN!o~cKcAiH2x3aB~{V*byCaQ~;*x9T{f2UycWll|M;fuwTlpfj(0L6RnyG);f!9epdUq*Ith{ezB^*hUc#{r_bi2q=MV
O-?vuYlviYGsTNMxv*$oR80F|;($l#q$xOB;W>J+$~yjh%A=}8o0PqfTF5c&2Xur+`hU%zr<dxt_;yrea+ix$X+)Dnv9o}pskmpbTmxm#`bMs-Q11t1N#PkV
fsKgPM84_^?a~QKIe(N7T3?LNoLc?I7}TH|(f!I77CcUoU3HE(PP4#^`Jp4oXB>9-*Txvxc+tV|KG=X;%K1yN0CmnVyu`Ck3Zf#v!1(x;&UH(ONAW4~<3wP5
^q7oi12Hus-xYNk7B*uBShHZ~911lp&KmTIM(A_b21<w`2PW)7E$B~T#aiJ~x|)8}3Lv+1ztYgPM%m*7a#l&4JNVUHJOj#~WD_1y`I@EUbx$0)$GSZh@$@Ex
EV3A$8)&;qloSQ3nP|K8nx4OpuLB$Ookn}Iljp*viY=@9)cRuR)ga$zRA}23>gd;?8n2U7O09hj@hBi&`HR}_X}xlYB(oq-;5co-u4*kPxsIl<HY@sgwl>Pk
ONPTIcNvy2by8^0Zh6GGfX~omXen>Gmi~O#k1A1RRlqaH^Eqn@D90XstTs=OqXN;bp#yU!YAX45!iG*LJ-V<tv-@^>#Xp6PG<<C(>x(Ix*pl&DRF^we8yj7r
^gpf0r}JoH7a#LKxv`p2Pyp{rttxPwD1}!>FxA)`9_jA`<%5=$S0z+hF?a-W+&ZyDhcth*1lRqx9HA+Cu8-L$0A@JAmVkwCFN^@D)mK6&+P>RzxDP&S=tXsd
MSFDBA$7vAf3IkX6k6eFealbR#0)Y7_DP|0Tv98QxuPoYCBlIEA68HBDyl2x9VyppTU^H%?!$oQFwvcEJ7meN;xi8bs$+b?^PUE6g_;MJJZ!!EmcIsE%sBlW
E<9JQU8AOYW6ZX`JH3HBpj60wCY4xgtndZRJ5JAw=Fbl0Bz|~eLY%KyB5HZW{8OJ<-u1>lkf-?^{cy0__>ey1l1QH_lpI@1ASEIab8wbzOKqLKe$C*lyxkr1
HqahX=AysvWFlEtaQLY}-PXW=I3+2U!S?h+bA#5VgwF)SL!d;zc;FSt7GyB^7b<K60sI?rd)gc!5CPaOCzv*pkc@?mwpNTuJ=!CPzl^uSuNR~CV^J5VJkSp7
J$RO#4)<@irMVRKd>k5APFfz!ca%68CGtSewetWr<@{uDm-M-b<7o#h5jboQ9FACgg1b<dZ+3YnjZEPX7Och~#o#oE<<D8UCSv-F*gBBd!uzMcf18QyiS*zY
6M{qQozO%f(#`6*B5~9K67|I$hqhn9IJdACln?HEqZxkU91_;x_5Y6MDNB=M)y1Pq6J-(zLR-#O&Xa<m@fQrn=MRhYIRaI*!_pcQxVdfI(@8<XymHpQ)IYot
vdqu(Unf69l-%zfV$_6)&w&FR(Be$}ps)aedb3TwebobaxF)2UM})2E1Y~1TxTMtf4c<Eo*g~$_d-K9w4+o>?R!w0r*Rur6e^hWV%~xRyH-Q)qUsp4&NQ7jG
--!{k1k{|9l8_=>4=++az#Drap7-fEIYUlQha8Y6Fb_*Hdh4=eco4AT7~PBOR&o!QJ<As=Fd?HG@|7#?BY#Y~v`ru1Naqd;OTP-eYdG25-YN_P7N2t%h>P<z
b9I0YE6XS2`dYqKp;%M!_(_Wj-d*Or2D(u7GuAymYgt<^(FBBW;0w=*_l?U`y!vp>K9N8t4pr1|WD%tKxK)b%Vt|v`umSDQdfTpj&Hux2Bl(dD{_)^kF=<Gz
SB#D;DbHlX(7dUXWGCaqWpL4OHn|i#L`0G_CFZ0OMQqGNw!gUeFbI7XU1Qi}b45{i_xyy$c=6WH-c9iez=w_ULb=Qyee`qw-x1ti+xZQHH8uzhxgg;F#-7p(
!>5N}45be@Ld0|aiOx06B%Py^xa)faqVT;B(h=B6+r*)k_}wZ}#6A2ZoBf@n!E<?i025>%u7Q?+58$0uRSzq#lr(^mM-_z+QIOI#mPz=;dXoaDb&P%i^rFsl
oceGdJ}?1WwGHmM30e~91dekCo0qioI3F-Kq%`|P#lij&72)PLU{(H@?Vz4v+O;(6CG+4ym%27ADGk=MQOpcEzM0L?j51KpI3U9t^5cY{d&Qv|rpEX>6_XT`
3MLv{^9+f<86dO8KB(9Rgvj@WL63M{afxFEOfhjl$EWEru~pWrD39HXiBrY;ZYHsNWoyeMGmyF84gj-3gzvp|;z(DefO~*mMGFDYEP2B%+y;8rU=s*#qpE$#
cKuVl7}thSg2}}?@s0^VrZ%);$O~1|rer;9c&w08yBP2262aG$L)G&yh{bEx>^G3p(4i8^CdtWWO(3H5Blwx!7x{kXSYTP90}g6FSStFDH<(B>e;wI_4Y)Ch
Tv#gcQZjm|`PB6c1ur-P0A`garpN*8aR%HGf&$gd@xkReiJTb_AW|2b1s#3gi2pN(0_2?bUEiVGucQpe1%Q5ak=-aljPaEZBNN%<+Fs>%nvQBI#u|(JrpFJp
%tg_BS*DGPcXI(10CH@KfTD5X+=wD=k%VXV+uTN?ruQ=+;Ifs88o;l8s&$^s0WJP1x8m6rxfoGtueu=R<D@6)X#;P&48h}{4>0h@?Y%{zRMrv*Pi<U)k?&1G
DspVJPbpp(iBgG4Lu-iWmm40f0teZC2bZ23&K^KT5W<MaLhi+Xfw9f6h&@>nk$H}NYjrZ?(<gv&RP2;Bhym&M83ZQ9(K#B)<*E~s*hq;i(B(4SGBspFUVNhv
9rME;!|l-7LR*ja+dbUeDqp}wf%;)&l=Y`XL$mC4KhB}SUayd9FU&_j_4keeSc#^=1r}FN{&;rB8!3RjjhabBEcyHKMiP}YmnZ6u9D{5oQ{G|IQ~xB<?}sjM
#7I}{0*Owm46CHP2XnnTP--W7-gH|jdG@07w!dI&M0Shi_$+*ILvS4TnC|3V&7S(d3X;3_QPxdtMk^mE9J!EgljziKqqqHSwMS0lue0j4YzK7$7X1237;8qW
tklfbdx}WvKAvj&9){6}98&~gy2rug^<Y(%nw>u98I2&e#}sdA$+P6VmpAK2rMis>NhqE=l-*5xW4iAlEZc+6CNkkX=^837l-tqUZh(;sq8!AjW|kIxOiMWx
O!8lUo5pKhUDc1XD4k(2{rW$v5;we4x@ra*65Dcti@tw8mo@YF+fzfE?+xWo5qzo(l*Vu(`c-l(1HUljM7oPoj{bE&`!@4P^brG`nTxy4v>u363Mupn?#DBu
kK!D+uxGb0UDe#!Py-%v?OdH_&}*^T=`KID`f5tKGTcn-B2(0I=`!EwI$a~80YDmPU8gh*`jX%eIm}+2v&R=*Cl!LiadDe3ueS~jK+ewr7(Ba2DpL21XMH{I
49b5#xGlJI*$SpmVeh6J6xPKI4VMpxVC6b1EO>2#`&loZEFn=ka_xU<f_Xy(E|>Czv+nS?PK3W)TROq7!+js&c9@33Ut?<+Q~14_f$`_&k3jzxqvDbusH2((
V3|ki5Il~_I|u{aK5ZNm4-#S(0xgurAB1LYpOH+LR-DG|Zq#<o5RZC!2&EI$T2DHXl1<jFXEd5f;?-w)K)D>+{MA%ezjQ_VSy#c?uYKllXCc~4RdMkb*MREb
^-7n@oya*uClSN)j26@~{dE7h13z-oU@nt?5vg3>0iaJ2BTbVsWHvAy@J{YN8Atu`#S@2OC|a1Ou<lxIGJhIOsBVtfs@#;T#K2Cqhi&`)e8$2_tkMZSKZ+xK
pv!a<@Ltm$i`6A0_X066<$Aoamsd1~&ulyb5N4Db4-Yt#8)A@(JQs2W<0^L#HE>9=)yau{(~nH6%u37gN93YZacYMYwLQ{e8q;5Dtidk7W&jn#Q?pjYlDPHh
nvNBV$dtNV-IS6?x3y`OLbsNW4BsNs4N?qLw+XLC!SuQGYnr4-`*4;BQ3iwunc~98!4$h8RZ;&$?kq-~Pl+?JPiPhDRI6~^yxgi2SN+ue!F8g`FL(+m3@|mC
F)xZ>qiY*FzN*zDgtVleDEbFwAZ6|L|5}R(uctIglE<$B%}w7_26V{51uVeuLgvHpk<%ATxZo4Ty1n6aZF30<CsX*Z{@3{Q$v@Q(7zFLm2U-I3tlvL>CKtt+
ugVNpv@k_tThwKT$+=Be3*87Eq4zenV$${G(2piyQ9;T)FttojA&U>5EKUpn`3pO|ls%rkWQ|brv2uvd#y(O3og2(!uV7Kad27O<I(6E%7*%bj;Nm7S#h`v)
^<s2O2oXiQ91QNvqUOzZ>?&G{-U@VDe6uLUue~}*0M7jz*e`L%Q=8Zl&Zpxx<(LoBXi07xYDfMT)lUpEmx_T)_A&RMkzuMV5i>DA48bZ1wb2$h)Nh+Zgolci
F^>ooB2>5pmCiMb1By1zvr-LS-+~V8RLMG%_b8|X72x9%+6G4xl$-|2^-&ZZC>Nk`-UYjUpxn^QgZZ$WyMY6u=@>PlP4P}C$#rwSV7t{N+Z96yn+QedLLD&G
5-Kul(-1Vn43mWa2e7ed!lQv7x(v8$pvZ?E-~h2*YhI;tCgz#!ch1O#<W4n}A88j)fy)A$+#He107s>DTQ^$OHawHv3%trE&h41jN9u)$9wS?WhBzClSSuRg
v!raYkddZ8K4NozjUxu#E*)z>xGH$NIHQp+4Vbg_J!Rt2BlgxDB8Z+=kxYO`W?KUVC}UxeXUnq~LPk$l97WNgS!@v1k1okKx86n>*CwhqnMrt_8HRbQk6fqH
ILYfAfPp@BaqBS52t(<UZ&qG=6cZWNRhzTn3u|-U3qx<3N4o@RvbJF=w@RqUGR&Yx*9<{5#LmovAZ3@#93hW6qVOjhOX5uR7nWP$TFtyb$%zPWJ*kAQg%nBq
f8x3`T~|b=9?%mK3R#k|JwguneqnbUC9rTmtR`7=pcB3WZ6Y7>>~VVrIWP~uG@m~I7WH$f(EvRWr~0ABeZx6k85|Xi8!@CLHu>Yh<~a>=;?*=ZW&1G~90tFC
*n>sAQY)s&uT<Q!0kT>U1sPtN>^Qqfu5DKiUx|ZkOIl%}cIMZ9ZhL7CS`lp`LE_&<77n-yW)+2<oi#)hQTLtrwTb?9-eTOBIUNF?Ch~as?~~1k`r(SI(ciM<
w%f{v!iDO{1)FhjIBAQY7$Lf@CE;JPBo=!=6avdsZQsiXNVL%0gb)%9m42x*kIxJUs+Y-#4~Ey3K+lL8!XPQt#!j|TU<q0Q)FiGtC@nh>VD;kVXuJ^}@`Ef;
m6e1Pf1e6HM3yeV*I}Hp<BzuU5a{3+Fh%>t(3q-tO<rn?34PKWodC!A5&$0FYAnZ<#WWdWkcbL+l$YGg`ur{OsCPTNxLYp!9KjOr0ThwPm5DjXA!>N=yH((h
qWKLb6__z(f<io%K{_&wcboU0&T>Ys#Uzrox3Qm4*HS_yzlCTmNc3N~G^X~OvGD;tV)WCFvVUr#uBu?E87BF0MYg_g(_bd!lP2Z&RIpRA2>}r!LWpuw%Hln!
pEQ6*L>yt(Ub&)kO5&KECX(tsSa0Q$_QcX#PDtjI6k#9#G0H@^U{8v-CCv)tFjUQ^zh8darO)9mjew3n8@<r@8svn-8tST71oKW~$C*k4mxbXHb}QDtuh3pV
poizdTJp*Z4P1US400e&oCTkBq#TS?(}sXs$XGAyKXVEO7Lfm40N>u-qmpAM$^ET4B_E$+2XQ$;)dtBp8!u?UR8CTB+cL;J6^P%G>*htlK9eLffcER@m;T{}
J`^JvMWTKmC6i8m8_$?ioAHC-1T;xds6>d$UpaTOXfJ_~**&H12%-kwv+6lb-r(M3x!==xl65jWfK2itN=`iF!E~4x1MI4J&%GWM8N{U(<JEYCZE$JY)FxGC
G{fC#uDj0kTYM>cek0e$``|{?cGCOp8#ThCP`wF{j;(zY&Vi+X&Ut0l^B>D9(B&04b|ln>?n>6g6pic1iO`1^iYei-R-0&oMT8#Op3hXbBz45W#F{Xi+uemv
r%HWk_8Yb#FN8ovr81ie>5+V(jM&9|;3K7|wWL$bzNI>D^kCNyRa)mW%A51$<JgQKG2?E!4+56O@96w1ajQ`wKI&eL90)4?0~~}Zgk5sLuWwMST`|{#>fXY2
C=eFBj?G30R98#dJ~H7&3l8bvYHvV8Bs}HTC74FcIlbPR?cu|7{ksFIF+-kTbxdRs8XEAkk>%?~tQ+hQJ@f~W`gQ#XOY3V`{@fefaE%W!gp4!IW!Yw)N_L$p
z^CTC2!|AmXXi=lnFS=TfJ=51Ld{tu1-;?(b&f_uQS6GA3-Cd@5ZwTaGQE!ULT<R>BaMc__Jon4c_`!|aveGOy`_r2clni0;*gBNd9;N#ht)w=Og`vlUZRu-
g0exv<J|fK+O4wisHLDVQnk+{8Ec01P@<3<)ID*5?AlQgXSI4;t6D{2(4V05aI)j^psh#vpYzFJO?6Ku+^&tl<Mnf4siPVE8o7WYuH9`4U)&4lc}47CqhKMN
a3twTqhz!*aq@M}ibT5-GA`Xb@Kx-gLwasQKj8F-u_YgiMo#&bRJNDe?B6KhmsfyXSf;yxJ{(|m7D82iv;~?+N+7YGQ9o;Jr05;gGSq>ms68n+Lg139uIF)g
$DbK*#x8xRSOzlpXE?ui$C7@>kpfwWHv#$hDH=ooFS;89_l)5C00F%D0_g1vMJR)svBYQl0ssI200dcD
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
