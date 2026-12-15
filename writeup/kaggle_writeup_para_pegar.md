*Private 0.385 MRR@25, 261st of 7,424. Public 0.532, around 1,031st. 58 submissions.*

For anyone who did not play: you get the MS/MS spectra of an unknown molecule and submit up to 25 candidate structures in order. The score is the mean of 1/rank of the correct one: rank 1 is worth 1.0, rank 2 is 0.5, rank 25 is 0.04.

**Short version.** We ran the popular public stack and added a rank-1 swap from an older public notebook, behind two guards, without training anything new. The public leaderboard scored that swap +0.000. Our local test said +0.017. Private said +0.015. Most of our 0.385 is the public stack's work: without the swap our notebook scores 0.370. All 17 of our late runs lost 0.10 to 0.17 from public to private. Notebook: [casmi26-0532-iter17-frnet-exp19tail](https://www.kaggle.com/code/jarturo/casmi26-0532-iter17-frnet-exp19tail)

## Why small public gains stopped counting

Funnily enough, about three months ago, in Biohub - Cell Tracking During Development, we made the opposite trip: silver zone on public, tuned to the leaderboard, and fell 837 places to 1,066th on private. So this time every experiment got a written protocol before it ran (question, data, metric, pass or fail criterion), and a small public gain was no longer enough to keep a change.

Five days before the deadline, 1,207 teams were tied at exactly 0.531 with the same public notebook, and two days later the bronze line sat inside the tie. A copy was not going to be enough. The public set was also small: about 130 molecules, so one of them going from rank 2 to rank 1 moves the score by 0.004.

## What the notebook does

![Pipeline of final A: the public stack (white) and the two steps we appended (blue).](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F5570865%2F1c94376422d0b01ca6d3ca5216ee7f8c%2Ffig0_pipeline.png?generation=1797301939676988&alt=media)

The white boxes are the public stack: sanpier's 0.531 notebook, then cosmorin's iter17 at 0.532. One of its stages is FRNet, a small fragment re-ranker with public weights by taeyangg4, which the stack only lets reorder ranks 3 to 25.

The blue boxes are what we appended, and the swap is not our model either. It is the last cell of a public November notebook by yangxiao1999 (0.495 on public at the time); the December stack does not run it. It scores the top 9 candidates with FRNet and a natural-product prior (how widely a structure is reported in organisms), combined by a small linear model with published coefficients. If the candidate at rank 2 or 3 beats the current rank 1 (the leader) by a margin of 0.4, it takes rank 1. We kept the function and the coefficients unchanged and added two guards: no swap when the leader matches a reference spectrum (a measured spectrum of a known molecule) with similarity 0.8 or higher, and none when the stack has already replaced the leader.

The tail fills the last two or three ranks with candidates matched against computer-predicted spectra (ISDB) and ranked by a spectrum simulator (ICEBERG). It did not move the private score: 0.364 with and without it on the 0.531 stack, and 0.378 with and without it once the swap was in.

## What the swap did

Our local test was a panel of 294 queries with known answers, taken from three external natural-product datasets. Only 51 of them were measured on a timsTOF, the instrument used for the whole test set. With thresholds frozen beforehand, the swap changed 25 lists: 11 gained a rank-1 hit, 3 lost one, and no correct answer entered or left the top 25. That is +0.017 MRR (95% CI +0.003 to +0.031). It is not a clean holdout, because we had already used the same panel to study this swap on a different base.

On public the score did not move. In Biohub we would have dropped the swap.

On private the swap was worth +0.014 on the 0.531 stack (0.364 to 0.378) and +0.015 on the 0.532 stack (0.370 to 0.385). Both numbers come from the same private molecules, so this is one measurement and not two. It equals a net six to eight promotions to rank 1 out of about 270 molecules, and part of it may be luck. Over all 400 or so test molecules it comes to about +0.010, inside the panel's interval.

The panel was not always the better judge, though. VT is a stage of the public stack that adds generated analogs of known natural products to the candidate list for a subset of molecules. On the panel, removing it looked good (+0.025), but VT never fired on our 51 timsTOF queries, so that verdict came from other instruments. Public said −0.046, so we did not pick that variant, and private said −0.005. Public had the sign right but nine times the size; neither was close.

![Figure 1. Change in public and private MRR@25 from each change, against the same notebook without it.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F5570865%2F82d427d3c1426c432bfd46b81592c4bf%2Ffig1_swap_public_vs_private.png?generation=1797301964935221&alt=media)

For scale: yangxiao1999's November notebook now shows 0.382 on private and sanpier's 0.531 notebook shows 0.364. Our 0.385 is 0.003 above a notebook that had been public since November.

## Picking the two finals

Kaggle counts the better of your two finals. In our simulation (20,000 random draws of which private molecules each final gets right), a second final that differs from the first only in ranks 2 to 25 adds +0.002. One that is equally good but disagrees at rank 1 adds +0.016.

Final A was the stack with the swap and the tail. For B we had two candidates, both at 0.529 public (0.003 below A, less than one molecule), so public could not choose between them. One was A with one re-ranking stage (STRAT) switched off, and it had evidence on the test instrument: it beat A by +0.034 on the 74 timsTOF molecules in our panels (the 51 above plus 23 more), 95% CI +0.009 to +0.066. It disagreed with A at rank 1 on about 5% of our panel molecules. We picked that one.

![Figure 2. Our 17 late submissions, public vs private MRR@25, coloured by whether the guarded swap is in the notebook.](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F5570865%2Fc2a86d7bddea62fbfced9f79e65f1a3e%2Ffig2_17_variants.png?generation=1797301975395977&alt=media)

A and B both scored 0.385, although the timsTOF panel had called B better with an interval that excluded zero. The other candidate for B, a second variant that forced VT on every molecule, scored 0.369, but with A at 0.385 either pick left our score unchanged. Two variants we did not pick scored 0.387, and nothing we had measured pointed to them. On the last day a public notebook reached 0.535, which is +0.003, again less than one public molecule, and we did not switch.

## Other things we measured

- Before the public stack we spent October and November on our own spectral encoder. Pretraining it gained +0.141 MRR over training from scratch on our development split. Fused into the public stack, its selected weight was 0.
- For a few rounds we analyzed the wrong output file. One result had a 95% CI of +0.006 to +0.024 and turned negative on the real file.
- The stack's 18 stages make 66 changes at rank 1 over the 294 panel queries, for a net gain of 2 hits (81 to 83). In 153 queries rank 1 is wrong and no stage touches it.
- On a replay of 607 local lists, perfectly ordering each top 25 would add +0.215. Adding the 82 missing answers at ranks 10 to 25 would add +0.005 to +0.014.
- From public sampling noise alone we expected A between 0.46 and 0.60 on private. It scored 0.385. We do not know why.

## Credits

The base is [sanpier's 0.531 notebook](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap) and [cosmorin's iter17](https://www.kaggle.com/code/cosmorin/how-to-reach-silver-casmi26-0-532-reproduction), which build on work by jnliang, yunlong and ozertuu. The swap's scoring function and coefficients come from [yangxiao1999's notebook](https://www.kaggle.com/code/yangxiao1999/casmi26-p495-np-fusion-head-1119), running on taeyangg4's FRNet weights and dmitriigluzdov's natural-product table. Thanks to them for sharing and to Enveda for hosting. Every external source is public: Kaggle datasets, ICEBERG weights trained on MassSpecGym, and ISDB-LOTUS in-silico spectra (Allard, Bisson and Rutz, CC BY 4.0). The stack drops the rows labelled NIST from its external library (117 in our run), and to our knowledge nothing here was trained on NIST. All of the notebook's inputs are public, including the three datasets of ours that feed the tail, so it can be copied and re-run.
