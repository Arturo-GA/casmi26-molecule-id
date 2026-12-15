# Bibliografía

Todas las fuentes de `docs/research/`, agrupadas por tema. Los metadatos de los
artículos (título, año, DOI) vienen de Europe PMC, no escritos de memoria. La nota
tras el guion dice para qué se usó cada una y hasta dónde se leyó.

La literatura de modelos (codificadores, modelos directos, de novo) está en
[`../PAPERS.md`](../PAPERS.md) y no se repite aquí salvo lo que se cita en esta carpeta.

## NIST: librerías, búsqueda y control de calidad

- Cooper BT, Yan X, Simón-Manso Y, Tchekhovskoi DV, Mirokhin YA, Stein SE (2019). Hybrid Search: A Method for Identifying Metabolites Absent from Tandem Mass Spectrometry Libraries. *Anal. Chem.* 91, 13924–13932. [doi:10.1021/acs.analchem.9b03415](https://doi.org/10.1021/acs.analchem.9b03415) · [PDF en nist.gov](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=928129) — **la fuente principal de 04**; leído completo.
- Cooper BT, Mak TD, Stein SE (2020). Beyond the Top Hit: Extracting Unknown Structural Information from Hybrid Similarity Search Hit Lists. Presentación en ASMS 2020. [PDF en chemdata.nist.gov](https://chemdata.nist.gov/dokuwiki/lib/exe/fetch.php?media=chemdata%3Aasms2020%3Abrian_cooper_asms2020_beyond-top-hit_ppresentation.pdf) — subestructura común con umbral y ΔM de la lista de hits; leído completo.
- [Information for NIST 20 Tandem Library Users](https://chemdata.nist.gov/dokuwiki/lib/exe/fetch.php?media=peptidew%3Atandem-library.pdf), guía del NIST MS Search 2.4 — tolerancias y opciones recomendadas; leído completo.
- Moorthy AS et al. (2017). Combining Fragment-Ion and Neutral-Loss Matching during Mass Spectral Library Searching: A New General Purpose Algorithm Applicable to Illicit Drug Identification. *Analytical chemistry*. [doi:10.1021/acs.analchem.7b03320](https://doi.org/10.1021/acs.analchem.7b03320) · [PMC5841953](https://pmc.ncbi.nlm.nih.gov/articles/PMC5841953/) — la versión para EI de la búsqueda híbrida; define DeltaMass; solo resumen.
- Burke MC et al. (2017). The Hybrid Search: A Mass Spectral Library Search Method for Discovery of Modifications in Proteomics. *Journal of proteome research*. [doi:10.1021/acs.jproteome.6b00988](https://doi.org/10.1021/acs.jproteome.6b00988) — la versión para péptidos; solo resumen.
- Yang X, Neta P, Stein SE (2014). Quality Control for Building Libraries from Electrospray Ionization Tandem Mass Spectra. *Anal. Chem.* 86, 6393–6400. [doi:10.1021/ac500711m](https://doi.org/10.1021/ac500711m) — cómo NIST construye espectros consenso y elimina picos sospechosos; solo resumen.
- Yang X et al. (2017). Extending a Tandem Mass Spectral Library to Include MS2 Spectra of Fragment Ions Produced In-Source and MSn Spectra. *Journal of the American Society for Mass Spectrometry*. [doi:10.1007/s13361-017-1748-2](https://doi.org/10.1007/s13361-017-1748-2) — espectros de fragmentos formados en la fuente y MSn en la librería NIST; solo resumen.
- Yang X, Neta P, Liang Y, et al. (2020). Developing a Data Processing Pipeline for Extending a Comprehensive Tandem Mass Spectral Library. Presentación en ASMS 2020. [PDF en chemdata.nist.gov](https://chemdata.nist.gov/dokuwiki/lib/exe/fetch.php?media=chemdata%3Aasms2020%3Axiaoyu_yang_asms2020_presentation.pdf) — pipeline y cifras de NIST 20; leído completo.
- Yang X, Neta P, Garraffo HM, et al. (2023). Extending a Tandem Mass Spectral Library with High-Quality Reference Spectra of 11,000 Plant Metabolites. Póster en ASMS 2023. [PDF en chemdata.nist.gov](https://chemdata.nist.gov/dokuwiki/lib/exe/fetch.php?media=chemdata%3Aasms2023%3Aasms2023_sara_xiaoyu_yang.pdf) — cifras de NIST 23; leído completo.
- Wallace WE et al. (2017). Mass Spectral Library Quality Assurance by Inter-Library Comparison. *Journal of the American Society for Mass Spectrometry*. [doi:10.1007/s13361-016-1589-4](https://doi.org/10.1007/s13361-016-1589-4) · [PMC5439505](https://pmc.ncbi.nlm.nih.gov/articles/PMC5439505/) — detección de errores comparando librerías; solo resumen.
- Stein S (2012). Mass spectral reference libraries: an ever-expanding resource for chemical identification. *Analytical chemistry*. [doi:10.1021/ac301205z](https://doi.org/10.1021/ac301205z) — principios y trampas de la búsqueda en librerías; solo resumen.
- Stein SE, Scott DR (1994). Optimization and testing of mass spectral library search algorithms for compound identification. *J. Am. Soc. Mass Spectrom.* 5, 859–866 — origen de los pesos intensidad^0.6 · m/z^3; citado a través de Cooper 2019 y Engler Hart 2024.
- [Página del Tandem Mass Spectral Library de NIST](https://www.nist.gov/programs-projects/tandem-mass-spectral-library).

## Medido sobre NIST: similitud, ruido y pesos

- Li Y, Kind T, Folz J, Vaniya A, Mehta SS, Fiehn O (2021). Spectral entropy outperforms MS/MS dot product similarity for small-molecule compound identification. *Nat. Methods* 18, 1524–1531. [doi:10.1038/s41592-021-01331-z](https://doi.org/10.1038/s41592-021-01331-z) · [PMC11492813](https://pmc.ncbi.nlm.nih.gov/articles/PMC11492813/) — entropía espectral sobre NIST20; leído completo.
- Li Y et al. (2023). Flash entropy search to query all mass spectral libraries in real time. *Nature methods*. [doi:10.1038/s41592-023-02012-9](https://doi.org/10.1038/s41592-023-02012-9) · [PMC11511675](https://pmc.ncbi.nlm.nih.gov/articles/PMC11511675/) — búsqueda rápida por entropía; solo resumen.
- Engler Hart C, Kind T, Dorrestein PC, Healey D, Domingo-Fernández D (2024). Weighting Low-Intensity MS/MS Ions and m/z Frequency for Spectral Library Annotation. *J. Am. Soc. Mass Spectrom.* [doi:10.1021/jasms.3c00353](https://doi.org/10.1021/jasms.3c00353) · [PMC10854760](https://pmc.ncbi.nlm.nih.gov/articles/PMC10854760/) · [código](https://github.com/enveda/weighting-spectral-similarity) — **paper de Enveda**, con el host como coautor; consultas GNPS contra NIST23; leído completo.
- Kong F et al. (2025). Denoising Search doubles the number of metabolite and exposome annotations in human plasma using an Orbitrap Astral mass spectrometer. *Nat. Methods*. [doi:10.1038/s41592-025-02646-x](https://doi.org/10.1038/s41592-025-02646-x) · [PMC12087458](https://pmc.ncbi.nlm.nih.gov/articles/PMC12087458/) · [código](https://github.com/FanzhouKong/spectral_denoising) — ruido electrónico y químico; umbrales derivados de NIST23.
- Dalla Valle N et al. (2025). Improving Spectral Similarity and Molecular Network Reliability through Noise Signal Filtering in MS/MS Spectra. *Analytical chemistry*. [doi:10.1021/acs.analchem.5c02109](https://doi.org/10.1021/acs.analchem.5c02109) · [PMC12311886](https://pmc.ncbi.nlm.nih.gov/articles/PMC12311886/) — efecto del ruido en similitud y redes; filtro por consenso.
- Ma Y et al. (2014). MS2Analyzer: A software for small molecule substructure annotations from accurate tandem mass spectra. *Analytical chemistry*. [doi:10.1021/ac502818e](https://doi.org/10.1021/ac502818e) · [PMC4222628](https://pmc.ncbi.nlm.nih.gov/articles/PMC4222628/) — 147 pérdidas neutras; especificidad y sensibilidad sobre NIST11 y MassBank; leído.
- Oberacher H et al. (2018). Annotating Nontargeted LC-HRMS/MS Data with Two Complementary Tandem Mass Spectral Libraries. *Metabolites*. [doi:10.3390/metabo9010003](https://doi.org/10.3390/metabo9010003) · [PMC6359582](https://pmc.ncbi.nlm.nih.gov/articles/PMC6359582/) — rangos de energía equivalentes entre QTOF y Orbitrap; solo resumen.
- Szabó D et al. (2021). Collision energies on QTof and Orbitrap instruments: How to make proteomics measurements comparable?. *Journal of mass spectrometry : JMS*. [doi:10.1002/jms.4693](https://doi.org/10.1002/jms.4693) — comparación de energías QTOF frente a Orbitrap; solo resumen.
- Hoang C et al. (2024). Tandem Mass Spectrometry across Platforms. *Analytical chemistry*. [doi:10.1021/acs.analchem.3c05576](https://doi.org/10.1021/acs.analchem.3c05576) · [PMC11007677](https://pmc.ncbi.nlm.nih.gov/articles/PMC11007677/) — concordancia entre cinco plataformas por energía; resumen y métodos.
- Hong Y et al. (2023). 3DMolMS: prediction of tandem mass spectra from 3D molecular conformations. *Bioinformatics (Oxford, England)*. [doi:10.1093/bioinformatics/btad354](https://doi.org/10.1093/bioinformatics/btad354) · [PMC10281859](https://pmc.ncbi.nlm.nih.gov/articles/PMC10281859/) — filtros de calidad y conversión de energía sobre NIST20 Q-TOF; leído.
- Wei JN et al. (2019). Rapid Prediction of Electron-Ionization Mass Spectrometry Using Neural Networks. *ACS central science*. [doi:10.1021/acscentsci.9b00085](https://doi.org/10.1021/acscentsci.9b00085) · [PMC6487538](https://pmc.ncbi.nlm.nih.gov/articles/PMC6487538/) — bins enteros para espectros EI de NIST 17; citado como contraste.

## Análogos y similitud estructural

- Bittremieux W, Schmid R, Huber F, van der Hooft JJJ, Wang M, Dorrestein PC (2022). Comparison of Cosine, Modified Cosine, and Neutral Loss Based Spectrum Alignment for Discovery of Structurally Related Molecules. *J. Am. Soc. Mass Spectrom.* 33, 1733–1744. [doi:10.1021/jasms.2c00153](https://doi.org/10.1021/jasms.2c00153) — solo resumen.
- Bittremieux W et al. (2023). Open access repository-scale propagated nearest neighbor suspect spectral library for untargeted metabolomics. *Nature communications*. [doi:10.1038/s41467-023-44035-y](https://doi.org/10.1038/s41467-023-44035-y) · [PMC10733301](https://pmc.ncbi.nlm.nih.gov/articles/PMC10733301/) — ΔM frecuentes y criterios de propagación; leído.
- de Jonge NF et al. (2023). MS2Query: reliable and scalable MS2 mass spectra-based analogue search. *Nature communications*. [doi:10.1038/s41467-023-37446-4](https://doi.org/10.1038/s41467-023-37446-4) · [PMC10060387](https://pmc.ncbi.nlm.nih.gov/articles/PMC10060387/) — ranker de análogos; la feature de vecindario; leído.
- Shahneh MRZ et al. (2024). ModiFinder: Tandem Mass Spectral Alignment Enables Structural Modification Site Localization. *Journal of the American Society for Mass Spectrometry*. [doi:10.1021/jasms.4c00061](https://doi.org/10.1021/jasms.4c00061) · [PMC11540723](https://pmc.ncbi.nlm.nih.gov/articles/PMC11540723/) — localización de la modificación con picos desplazados; solo resumen.
- Xing S et al. (2020). Retrieving and Utilizing Hypothetical Neutral Losses from Tandem Mass Spectra for Spectral Similarity Analysis and Unknown Metabolite Annotation. *Analytical chemistry*. [doi:10.1021/acs.analchem.0c02521](https://doi.org/10.1021/acs.analchem.0c02521) — pérdidas neutras hipotéticas entre fragmentos; solo resumen.
- Aisporna A et al. (2022). Neutral Loss Mass Spectral Data Enhances Molecular Similarity Analysis in METLIN. *Journal of the American Society for Mass Spectrometry*. [doi:10.1021/jasms.1c00343](https://doi.org/10.1021/jasms.1c00343) · [PMC10131246](https://pmc.ncbi.nlm.nih.gov/articles/PMC10131246/) — espectros de pérdidas neutras; solo resumen.
- Huber F et al. (2021). MS2DeepScore: a novel deep learning similarity measure to compare tandem mass spectra. *Journal of cheminformatics*. [doi:10.1186/s13321-021-00558-4](https://doi.org/10.1186/s13321-021-00558-4) · [PMC8556919](https://pmc.ncbi.nlm.nih.gov/articles/PMC8556919/) — solo resumen.
- Huber F et al. (2021). Spec2Vec: Improved mass spectral similarity scoring through learning of structural relationships. *PLoS computational biology*. [doi:10.1371/journal.pcbi.1008724](https://doi.org/10.1371/journal.pcbi.1008724) · [PMC7909622](https://pmc.ncbi.nlm.nih.gov/articles/PMC7909622/) — solo resumen.
- Schmid R et al. (2021). Ion identity molecular networking for mass spectrometry-based metabolomics in the GNPS environment. *Nature communications*. [doi:10.1038/s41467-021-23953-9](https://doi.org/10.1038/s41467-021-23953-9) · [PMC8219731](https://pmc.ncbi.nlm.nih.gov/articles/PMC8219731/) — aductos de la misma molécula en redes; solo resumen.
- Bushuiev R et al. (2026). Self-supervised learning of molecular representations from millions of tandem mass spectra using DreaMS. *Nature biotechnology*. [doi:10.1038/s41587-025-02663-3](https://doi.org/10.1038/s41587-025-02663-3) · [PMC13090125](https://pmc.ncbi.nlm.nih.gov/articles/PMC13090125/) — codificación del espectro y particiones por histogramas de Murcko; leído.

## Fórmula y reglas de fragmentación

- Kind T, Fiehn O (2007). Seven Golden Rules for heuristic filtering of molecular formulas obtained by accurate mass spectrometry. *BMC Bioinformatics* 8, 105. [doi:10.1186/1471-2105-8-105](https://doi.org/10.1186/1471-2105-8-105) · [PMC1851972](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/) — tablas tomadas del texto completo.
- Xing S et al. (2023). BUDDY: molecular formula discovery via bottom-up MS/MS interrogation. *Nature methods*. [doi:10.1038/s41592-023-01850-x](https://doi.org/10.1038/s41592-023-01850-x) — fórmula de abajo arriba desde MS2; solo resumen.
- Goldman S et al. (2024). MIST-CF: Chemical Formula Inference from Tandem Mass Spectra. *Journal of chemical information and modeling*. [doi:10.1021/acs.jcim.3c01082](https://doi.org/10.1021/acs.jcim.3c01082) · [PMC12570388](https://pmc.ncbi.nlm.nih.gov/articles/PMC12570388/) — fórmula y aducto desde MS2; solo resumen.
- Goldman S et al. (2022). Annotating metabolite mass spectra with domain-inspired chemical formula transformers. *bioRxiv*. [doi:10.1101/2022.12.30.522318](https://doi.org/10.1101/2022.12.30.522318) — picos anotados con fórmula; solo resumen.
- Dührkop K et al. (2019). SIRIUS 4: a rapid tool for turning tandem mass spectra into metabolite structure information. *Nature methods*. [doi:10.1038/s41592-019-0344-8](https://doi.org/10.1038/s41592-019-0344-8) — solo resumen.
- Dührkop K et al. (2015). Searching molecular structure databases with tandem mass spectra using CSI:FingerID. *Proceedings of the National Academy of Sciences of the United States of America*. [doi:10.1073/pnas.1509788112](https://doi.org/10.1073/pnas.1509788112) · [PMC4611636](https://pmc.ncbi.nlm.nih.gov/articles/PMC4611636/) — solo resumen.
- Tsugawa H et al. (2016). Hydrogen Rearrangement Rules: Computational MS/MS Fragmentation and Structure Elucidation Using MS-FINDER Software. *Analytical chemistry*. [doi:10.1021/acs.analchem.6b00770](https://doi.org/10.1021/acs.analchem.6b00770) · [PMC7063832](https://pmc.ncbi.nlm.nih.gov/articles/PMC7063832/) — reglas de reordenamiento de hidrógeno; solo resumen.
- Levsen K et al. (2007). Even-electron ions: a systematic study of the neutral species lost in the dissociation of quasi-molecular ions. *Journal of mass spectrometry : JMS*. [doi:10.1002/jms.1234](https://doi.org/10.1002/jms.1234) — qué grupos funcionales dan pérdidas específicas; solo resumen.
- Demarque DP et al. (2016). Fragmentation reactions using electrospray ionization mass spectrometry: an important tool for the structural elucidation and characterization of synthetic and natural products. *Natural product reports*. [doi:10.1039/c5np00073d](https://doi.org/10.1039/c5np00073d) — revisión de reacciones de fragmentación en ESI; no leída, citada como referencia general.
- Ruttkies C et al. (2016). MetFrag relaunched: incorporating strategies beyond in silico fragmentation. *Journal of cheminformatics*. [doi:10.1186/s13321-016-0115-9](https://doi.org/10.1186/s13321-016-0115-9) · [PMC4732001](https://pmc.ncbi.nlm.nih.gov/articles/PMC4732001/) — fórmula de puntuación y efecto de las referencias; leído.
- Wang F et al. (2021). CFM-ID 4.0: More Accurate ESI-MS/MS Spectral Prediction and Compound Identification. *Analytical chemistry*. [doi:10.1021/acs.analchem.1c01465](https://doi.org/10.1021/acs.analchem.1c01465) · [PMC9064193](https://pmc.ncbi.nlm.nih.gov/articles/PMC9064193/) — solo resumen.

## Simuladores de espectro y generación

- Wang R et al. (2025). Neural Spectral Prediction for Structure Elucidation with Tandem Mass Spectrometry. *bioRxiv*. [doi:10.1101/2025.05.28.656653](https://doi.org/10.1101/2025.05.28.656653) — ICEBERG; solo resumen.
- GLACIER: Rethinking Mass Spectrum Prediction as an Object Detection Problem (2026). [arXiv:2606.29161](https://arxiv.org/abs/2606.29161) · [código y pesos: coleygroup/ms-pred](https://github.com/coleygroup/ms-pred) — cifras tomadas de la versión HTML del preprint.
- Nowatzky Y et al. (2025). FIORA: Local neighborhood-based prediction of compound mass spectra from single fragmentation events. *Nature communications*. [doi:10.1038/s41467-025-57422-4](https://doi.org/10.1038/s41467-025-57422-4) · [PMC11889238](https://pmc.ncbi.nlm.nih.gov/articles/PMC11889238/) — solo resumen.
- Murphy M et al. (2023). Efficiently predicting high resolution mass spectra with graph neural networks (GrAFF-MS). *ICML 2023*, PMLR 202. [enlace](https://proceedings.mlr.press/v202/murphy23a.html) — modelo de Enveda entrenado con NIST-20: los pesos no son utilizables, la idea del vocabulario de fórmulas sí; leído completo.
- Kalia A et al. (2025). JESTR: Joint Embedding Space Technique for Ranking candidate molecules for the annotation of untargeted metabolomics data. *Bioinformatics (Oxford, England)*. [doi:10.1093/bioinformatics/btaf354](https://doi.org/10.1093/bioinformatics/btaf354) · [PMC12233093](https://pmc.ncbi.nlm.nih.gov/articles/PMC12233093/) — regularización con candidatos de la misma fórmula; leído.
- Stravs MA et al. (2022). MSNovelist: de novo structure generation from mass spectra. *Nature methods*. [doi:10.1038/s41592-022-01486-3](https://doi.org/10.1038/s41592-022-01486-3) · [PMC9262714](https://pmc.ncbi.nlm.nih.gov/articles/PMC9262714/) — solo resumen.
- FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time (2026). [arXiv:2604.16648](https://arxiv.org/abs/2604.16648) · [código](https://github.com/coleygroup/FRIGID) — cifras tomadas de la versión HTML del preprint.
- Butler T et al. (2023). MS2Mol: A transformer model for illuminating dark chemical space from mass spectra. *ChemRxiv*. [enlace](https://chemrxiv.org/engage/chemrxiv/article-details/6492f28ea2c387fa9ab2a465) — modelo de Enveda y benchmark EnvedaDark; solo resumen.

## Benchmarks, priors y concursos CASMI

- Bushuiev R et al. (2024). MassSpecGym: A benchmark for the discovery and identification of molecules. *NeurIPS 2024*. [arXiv:2410.23326](https://arxiv.org/abs/2410.23326) — solo cifras de los baselines.
- MassSpecGym in the Wild (2026). [arXiv:2606.19624](https://arxiv.org/abs/2606.19624) — ya citado en `docs/RESEARCH.md`; no releído.
- Schymanski EL et al. (2017). Critical Assessment of Small Molecule Identification 2016: automated methods. *Journal of cheminformatics*. [doi:10.1186/s13321-017-0207-1](https://doi.org/10.1186/s13321-017-0207-1) · [PMC5368104](https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104/) — leído.
- Blaženović I et al. (2017). Comprehensive comparison of in silico MS/MS fragmentation tools of the CASMI contest: database boosting is needed to achieve 93% accuracy. *J. Cheminform.* 9, 32. [doi:10.1186/s13321-017-0219-x](https://doi.org/10.1186/s13321-017-0219-x) · [PMC5445034](https://pmc.ncbi.nlm.nih.gov/articles/PMC5445034/) — solo resumen.
- [Resultados de CASMI 2022](https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results), Fiehn Lab.
- Rutz A et al. (2019). Taxonomically Informed Scoring Enhances Confidence in Natural Products Annotation. *Frontiers in plant science*. [doi:10.3389/fpls.2019.01329](https://doi.org/10.3389/fpls.2019.01329) · [PMC6824209](https://pmc.ncbi.nlm.nih.gov/articles/PMC6824209/) — prior taxonómico; leído.
- Schymanski EL et al. (2021). Empowering large chemical knowledge bases for exposomics: PubChemLite meets MetFrag. *Journal of cheminformatics*. [doi:10.1186/s13321-021-00489-0](https://doi.org/10.1186/s13321-021-00489-0) · [PMC7938590](https://pmc.ncbi.nlm.nih.gov/articles/PMC7938590/) — no leído; referencia.
- Blaženović I et al. (2019). Structure Annotation of All Mass Spectra in Untargeted Metabolomics. *Analytical chemistry*. [doi:10.1021/acs.analchem.8b04698](https://doi.org/10.1021/acs.analchem.8b04698) · [PMC11426395](https://pmc.ncbi.nlm.nih.gov/articles/PMC11426395/) — uso real de la búsqueda híbrida de NIST en orina; resumen y cifras.
- Hoffmann MA et al. (2022). High-confidence structural annotation of metabolites absent from spectral libraries. *Nature biotechnology*. [doi:10.1038/s41587-021-01045-9](https://doi.org/10.1038/s41587-021-01045-9) · [PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923/) — no leído; referencia.
- Dührkop K et al. (2021). Systematic classification of unknown metabolites using high-resolution fragmentation mass spectra. *Nature biotechnology*. [doi:10.1038/s41587-020-0740-8](https://doi.org/10.1038/s41587-020-0740-8) — no leído; referencia.
- Scheubert K et al. (2017). Significance estimation for large scale metabolomics annotations by spectral matching. *Nature communications*. [doi:10.1038/s41467-017-01318-5](https://doi.org/10.1038/s41467-017-01318-5) · [PMC5684233](https://pmc.ncbi.nlm.nih.gov/articles/PMC5684233/) — no leído; referencia.
- de Jonge NF et al. (2022). Good practices and recommendations for using and benchmarking computational metabolomics metabolite annotation tools. *Metabolomics : Official journal of the Metabolomic Society*. [doi:10.1007/s11306-022-01963-y](https://doi.org/10.1007/s11306-022-01963-y) · [PMC9722809](https://pmc.ncbi.nlm.nih.gov/articles/PMC9722809/) — no leído; referencia.
- Cormack GV, Clarke CLA, Büttcher S (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR 2009* — citado a través del notebook de Gluzdov.

## Las librerías de `train.parquet`

- Krettler C et al. (2026). Enveda-180: generation of a large open multimodal MS/MS and ion mobility spectral library for drug-like small molecules. *ChemRxiv*. [doi:10.26434/chemrxiv.15004319/v1](https://doi.org/10.26434/chemrxiv.15004319/v1) · [código (MIT)](https://github.com/enveda/enveda-180) · [Zenodo](https://doi.org/10.5281/zenodo.20436851) — se leyó el código, no el preprint.
- Brungs C et al. (2025). MSnLib: efficient generation of open multi-stage fragmentation mass spectral libraries. *Nat. Methods* 22, 2028–2031. [doi:10.1038/s41592-025-02813-0](https://doi.org/10.1038/s41592-025-02813-0) · [PMC12510872](https://pmc.ncbi.nlm.nih.gov/articles/PMC12510872/) — es `pluskal_ms2`; leído.
- Comprehensive Curation and Harmonization of Small-Molecule MS/MS Libraries in Spectraverse (2026). *Anal. Chem.* 98, 3934. [PMC12903054](https://pmc.ncbi.nlm.nih.gov/articles/PMC12903054/) — leído.
- de Jonge NF et al. (2024). Reproducible MS/MS library cleaning pipeline in matchms. *Journal of cheminformatics*. [doi:10.1186/s13321-024-00878-1](https://doi.org/10.1186/s13321-024-00878-1) · [PMC11285329](https://pmc.ncbi.nlm.nih.gov/articles/PMC11285329/) — filtros de limpieza de librerías; leído.
- Chandrasekhar V et al. (2025). COCONUT 2.0: a comprehensive overhaul and curation of the collection of open natural products database. *Nucleic acids research*. [doi:10.1093/nar/gkae1063](https://doi.org/10.1093/nar/gkae1063) · [PMC11701633](https://pmc.ncbi.nlm.nih.gov/articles/PMC11701633/) — referencia.
- Rutz A et al. (2022). The LOTUS initiative for open knowledge management in natural products research. *eLife*. [doi:10.7554/elife.70780](https://doi.org/10.7554/elife.70780) · [PMC9135406](https://pmc.ncbi.nlm.nih.gov/articles/PMC9135406/) — referencia.

## Competencia: foro, notebooks y código

Leídos el 4-oct-2026.

- [Página de la competencia](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) y su leaderboard.
- [Métrica oficial](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) (casmi-mean-reciprocal-rank v13).
- Notebook [wangpenghua/casmi26-v29-fusion-pop-glmh](https://www.kaggle.com/code/wangpenghua/casmi26-v29-fusion-pop-glmh) — la receta de 0.415.
- Notebook [dmitriigluzdov/casmi-26-from-spectra-to-structures](https://www.kaggle.com/code/dmitriigluzdov/casmi-26-from-spectra-to-structures) — auditoría de datos, validación y réplica de la receta.
- Notebook [truthseeking/casmi-2026-progress-report](https://www.kaggle.com/code/truthseeking/casmi-2026-progress-report) — cobertura de bases y fragmentación de un enlace.

Hilos del foro, por número:

- [741359](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741359) — Welcome to CASMI 2026! (host: licencias)
- [741423](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741423) — 10 things the CASMI 2026 data told me
- [741597](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741597) — CV-LB con enveda-np-examples; composición del test
- [741641](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741641) — 230 peaks, 18 that matter
- [741659](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741659) — Incentivo de MRR@25: generar puede restar
- [741745](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741745) — Solución de 4 canales (0.339)
- [741857](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741857) — PubChem como base de candidatos (host)
- [741912](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741912) — COCONUT y CFM-ID (host)
- [742055](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055) — Six variants, one plateau: taxonomía de fallos e intentos fallidos
- [742087](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742087) — Etiquetas de aducto: Enveda limpias, librerías no
- [742088](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742088) — Sondas de envío: techo del top-25
- [742193](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742193) — Reglas sobre pesos abiertos (host)
- [742265](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742265) — Scorer en producción, GPUs, pesos de train.parquet (host)
- [742274](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742274) — Casos borde de la métrica y definición de clases (host)
- [742991](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742991) — Pesos entrenados con MassSpecGym (host)
- [743254](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254) — Lessons from ~30 submissions
- [743368](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743368) — Movilidad iónica / CCS (host)
- [743395](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743395) — Desfase de un electrón en modo positivo
- [743569](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743569) — Release de Enveda-180 en Zenodo (host)
- [743774](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743774) — CFM-ID 4 entrenado con METLIN (host)
- [744011](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744011) — Test 100 % timsTOF, train 46 %
- [744172](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744172) — Artefactos indexados por el test visible
- [744338](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744338) — Pesos GLACIER de MassSpecGym (host)
- [744343](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744343) — Entrenar un predictor SMILES a espectro
- [744417](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744417) — La respuesta no suele estar en la librería
- [744446](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744446) — Espectros idénticos con etiquetas distintas
- [744470](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744470) — NIST no está permitido (host)
- [744893](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744893) — DreaMS: demo de recuperación
- [745029](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745029) — Qué le interesa a Enveda
- [745070](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745070) — Picos, fórmulas de fragmento, estructura
- [745072](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745072) — Datasets de Kaggle con licencia no comercial
- [745134](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745134) — Atlas ICEBERG de PubChem
- [745228](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745228) — Versiones nuevas de GNPS / MassBank / MoNA
- [745468](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745468) — El problema es de isómeros
- [745604](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745604) — DreaMS y la regla de NIST
- [745615](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745615) — Recursos no comerciales y medallas
- [745715](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745715) — Fuga por molecule_id del test visible
