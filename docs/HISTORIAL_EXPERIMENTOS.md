# Qué aprendimos de los experimentos CASMI

La decisión vigente de Arturo es retirar los modelos propios anteriores. Para retomar el proyecto, la referencia es V589. El control que importa es cuánto mejora V589 cuando se añade una señal, contando tanto los rescates como los aciertos que se pierden. [Traspaso](TRASPASO_20261111.md)

| Ensayos | Pregunta y prueba | Resultado que orienta el trabajo |
|---|---|---|
| E1–E11 | Se reprodujo V29 y se añadieron señales de consenso y fragmentación. | Conviene usar la puntuación asociada a cada fecha. La revisión de octubre registra la repuntuación de E9, E10 y E11. Los recibos distinguen los errores de plataforma de los envíos realmente evaluados. |
| R1–R15 | Se estudiaron energías de colisión, fragmentos, motivos y familias. R10 ejecutó la base comunitaria completa sobre un catálogo abierto. | En 133 de 384 casos de confirmación la respuesta estaba fuera de las 25 propuestas. Ningún reordenamiento de esas listas podía recuperarlas. Entre las respuestas presentes abundaban los isómeros de igual fórmula. R10 dejó sin confirmar el aporte de R8. |
| R16–R23 | Se comparó el criterio individual asistido con líderes automáticos y se probó el enfoque maestro–alumno. | En R20 la revisión individual obtuvo 170 primeros puestos frente a 137 de la referencia del piloto, con la respuesta presente en el catálogo por construcción. En Enveda la diferencia fue 62 frente a 60 de 80. R23 encontró coincidencias de biblioteca de al menos 0.87 en 14 de 100 consultas incluso tras enmascarar la clave. Esas condiciones impiden extrapolar el resultado a estructuras inéditas. |
| R24–R31 | Se probaron diferencias entre isómeros, estabilidad de picos y aprendizaje de fragmentos. | En R25, seleccionar los picos más estables perdió frente a conservar todas las intensidades con distancia L1. La prueba refuta ese filtro concreto. Los informes de los pilotos distinguen aprender una propiedad de los fragmentos de identificar la molécula correcta. |
| R32–R39 | Se preentrenó una representación espectral y se probó en recuperación abierta y como complemento de una base fuerte. | R33 redujo la pérdida de masas ocultas de 7.5053 a 5.1793; R35 encontró señal en desarrollo. R37 no alcanzó la mejora mínima prevista al integrarla en la base pública y R39 tampoco demostró un aporte suficiente. Los pesos propios quedan retirados. |
| R40–R52 | Se ensayaron huellas moleculares y formas de escoger o combinar mediciones de una misma molécula. | En R48 el cambio de MRR en las 175 consultas elegibles fue +0.0031, con IC95 de −0.0132 a +0.0140. R50 mostró margen si un oráculo elegía la vista. En R51 el selector aprendido bajó el MRR de 0.5915 a 0.5883 en el panel B, y R52 obtuvo cero recuperaciones nuevas fuera del top 25. |
| R53–R60 | Se auditó el catálogo y la posibilidad de abrir la recuperación de PubChem respetando masa e identidad. | R53 encontró 340 de 512 respuestas en top 25 y 379 en el conjunto ampliado de ese panel. R54 produjo más de 6.7 millones de filas únicas y se detuvo en el límite de tamaño. R56 solo pudo reutilizar directamente 1.464 de 4.096 posiciones de la huella. R57 verificó ese subconjunto para una búsqueda preliminar. Cobertura, equivalencia de identidad y calidad de ranking son tres comprobaciones distintas. |
| R61–R66 | Se midió la dificultad real de los paneles y se entrenaron pilotos con rivales de igual fórmula. | La primera ejecución técnica de R61 duplicó un scorer; se reparó con el segundo checkpoint correcto. En R62 la base dio 92 de 96 top 1 y 96 de 96 top 25 sobre moléculas expuestas a pesos públicos. En R65-E los ajustes empeoraron el ranking general frente al modelo inicial. |
| R67–R70 | Se intentó generar la estructura ausente corrigiendo transformaciones químicas y su diferencia de masa. | R67B produjo un rescate al corregir una descarboxilación. R69 lo volvió a probar con 40 esqueletos distintos: ambos brazos obtuvieron 17 top 1, 22 top 3, 24 top 25 y MRR 0.4979. El rescate anterior no se replicó. R70 terminó con error técnico, sin un resultado evaluable en la bitácora de cierre. |
| R71–R76 | Se revisaron fallos caso a caso, se compararon isómeros a masa fija y se probaron referencias de aminas emparentadas. | La revisión histórica R71 dejó 20 de los 23 fallos iniciales dentro del top 3, incorporando estructuras externas. En R72 los fragmentos pasaron de 22 a 27 aciertos top 3 en 76 casos, con 14 ganancias y 9 pérdidas. En R73 las referencias de otra biblioteca dieron 25 frente a 23 en 64 aminas, cerca del promedio permutado de 24.76. En la repetición sobre V589, R74 se abstuvo en los 40 casos y R75 cambió cuatro listas sin rescates. |
| R77–R78 | R77 generó estructuras a partir de análogos. R78 congeló la regla y midió su aportación a V589 sobre nuevos esqueletos. | R77b acertó en top 25 en 11 de 32 productos naturales al evaluar el módulo por separado. Al integrarlo en V589, R78 añadió 18 candidatas en 7 listas y recuperó 0 de 19 fallos. En 17, el módulo ni siquiera produjo la estructura correcta. La auditoría individual de esos 17 quedó pendiente. |

## Protocolos e informes originales

Cada enlace lleva al protocolo, al resultado o al estado que se conservó para esa variante. Un protocolo solo describe la prueba prevista. La [bitácora](../experiments/STATUS.txt) permite distinguir los fallos técnicos, las pruebas concluyentes y las etapas que permanecieron pendientes. La [revisión independiente de isómeros](../research/claude_parallel_r25_validation/VALIDACION_PROPUESTA.txt) documenta qué identidades pudieron haber visto los modelos comunitarios.


<!-- FUENTES -->

| Ensayo o variante | Evidencia conservada |
|---|---|
| b0 e00 metric key | [Protocolo](../experiments/b0_e00_metric_key/PROTOCOL.txt) · [Resultados](../experiments/b0_e00_metric_key/RESULTS.txt) |
| b0 e01 panels | [Protocolo](../experiments/b0_e01_panels/PROTOCOL.txt) · [Resultados](../experiments/b0_e01_panels/RESULTS.txt) |
| b0 e16 mass window | [Protocolo](../experiments/b0_e16_mass_window/PROTOCOL.txt) · [Resultados](../experiments/b0_e16_mass_window/RESULTS.txt) |
| claude ciego clase3 20261106 | [Protocolo](../experiments/claude_ciego_clase3_20261106/PROTOCOL.txt) · [Resultados](../experiments/claude_ciego_clase3_20261106/RESULTS.txt) |
| claude conjugados aa 20261106 | [Protocolo](../experiments/claude_conjugados_aa_20261106/PROTOCOL.txt) · [Resultados](../experiments/claude_conjugados_aa_20261106/RESULTS.txt) |
| pool depth 0479 | [Protocolo](../experiments/pool_depth_0479/PROTOCOL.txt) |
| r1 energy isomers | [Protocolo](../experiments/r1_energy_isomers/PROTOCOL.txt) · [Resultados](../experiments/r1_energy_isomers/RESULTS.txt) |
| r1b energy confirmation | [Protocolo](../experiments/r1b_energy_confirmation/PROTOCOL.txt) · [Resultados](../experiments/r1b_energy_confirmation/RESULTS.txt) |
| r2 peak evidence gpu | [Protocolo](../experiments/r2_peak_evidence_gpu/PROTOCOL.txt) · [Resultados](../experiments/r2_peak_evidence_gpu/RESULTS.txt) |
| r3 graph residual gpu | [Protocolo](../experiments/r3_graph_residual_gpu/PROTOCOL.txt) · [Fallo técnico](../experiments/r3_graph_residual_gpu/FAILURE.txt) · [Estado de la ejecución](../experiments/r3_graph_residual_gpu/launch_state.json) |
| r4 isomer motifs gpu | [Protocolo](../experiments/r4_isomer_motifs_gpu/PROTOCOL.txt) · [Resultados](../experiments/r4_isomer_motifs_gpu/RESULTS.txt) |
| r5 joint views gpu | [Protocolo](../experiments/r5_joint_views_gpu/PROTOCOL.txt) · [Resultados](../experiments/r5_joint_views_gpu/RESULTS.txt) |
| r6 multiview transfer gpu | [Protocolo](../experiments/r6_multiview_transfer_gpu/PROTOCOL.txt) · [Resultados](../experiments/r6_multiview_transfer_gpu/RESULTS.txt) |
| r7 peak motif residual gpu | [Protocolo](../experiments/r7_peak_motif_residual_gpu/PROTOCOL.txt) · [Resultados](../experiments/r7_peak_motif_residual_gpu/RESULTS.txt) |
| r8 physical evidence gpu | [Protocolo](../experiments/r8_physical_evidence_gpu/PROTOCOL.txt) · [Resultados](../experiments/r8_physical_evidence_gpu/RESULTS.txt) |
| r9 acquisition robustness gpu | [Protocolo](../experiments/r9_acquisition_robustness_gpu/PROTOCOL.txt) · [Resultados](../experiments/r9_acquisition_robustness_gpu/RESULTS.txt) |
| r10 r8 confirmation 0479 gpu | [Protocolo](../experiments/r10_r8_confirmation_0479_gpu/PROTOCOL.txt) · [Resultados](../experiments/r10_r8_confirmation_0479_gpu/RESULTS.txt) |
| r11 physical controls local gpu | [Protocolo](../experiments/r11_physical_controls_local_gpu/PROTOCOL.txt) · [Resultados](../experiments/r11_physical_controls_local_gpu/RESULTS.txt) |
| r13 molecular families local gpu | [Protocolo](../experiments/r13_molecular_families_local_gpu/PROTOCOL.txt) · [Resultados](../experiments/r13_molecular_families_local_gpu/RESULTS.txt) |
| r14 public base families | [Protocolo](../experiments/r14_public_base_families/PROTOCOL.txt) · [Estado de la ejecución](../experiments/r14_public_base_families/launch_state.json) |
| r15 family diagnostic | [Resultados](../experiments/r15_family_diagnostic/RESULTS.txt) |
| r16 blind expert20 | [Protocolo](../experiments/r16_blind_expert20/PROTOCOL.txt) · [Resultados](../experiments/r16_blind_expert20/RESULTS.txt) |
| r17 blind replication20 | [Protocolo](../experiments/r17_blind_replication20/PROTOCOL.txt) · [Resultados](../experiments/r17_blind_replication20/RESULTS.txt) |
| r18 rare elements blind30 | [Protocolo](../experiments/r18_rare_elements_blind30/PROTOCOL.txt) · [Resultados](../experiments/r18_rare_elements_blind30/RESULTS.txt) |
| r19 mixed blind200 | [Protocolo](../experiments/r19_mixed_blind200/PROTOCOL.txt) · [Resultados](../experiments/r19_mixed_blind200/RESULTS.txt) |
| r20 individual blind200 | [Protocolo](../experiments/r20_individual_blind200/PROTOCOL.txt) · [Resultados](../experiments/r20_individual_blind200/RESULTS.txt) |
| r21 connected evidence | [Protocolo](../experiments/r21_connected_evidence/PROTOCOL.txt) · [Resultados](../experiments/r21_connected_evidence/RESULTS.txt) |
| r21 signal confirmation gpu | [Protocolo](../experiments/r21_signal_confirmation_gpu/PROTOCOL.txt) |
| r21 signal confirmation gpu v2 | [Protocolo](../experiments/r21_signal_confirmation_gpu_v2/PROTOCOL.txt) · [Resultados](../experiments/r21_signal_confirmation_gpu_v2/RESULTS.txt) |
| r21 signal confirmation gpu v3 | [Enmienda](../experiments/r21_signal_confirmation_gpu_v3/PROTOCOL_AMENDMENT.txt) · [Resultados](../experiments/r21_signal_confirmation_gpu_v3/RESULTS.txt) |
| r21 signal confirmation gpu v4 | [Enmienda](../experiments/r21_signal_confirmation_gpu_v4/PROTOCOL_AMENDMENT.txt) · [Estado de la ejecución](../experiments/r21_signal_confirmation_gpu_v4/launch_state.json) |
| r22 selective reranker | [Protocolo](../experiments/r22_selective_reranker/PROTOCOL.txt) |
| r22 selective reranker v2 | [Protocolo](../experiments/r22_selective_reranker_v2/PROTOCOL.txt) · [Resultados](../experiments/r22_selective_reranker_v2/RESULTS.txt) |
| r23 teacher student enveda | [Protocolo](../experiments/r23_teacher_student_enveda/PROTOCOL.txt) · [Resultados](../experiments/r23_teacher_student_enveda/RESULTS.txt) |
| r24 isomer information | [Protocolo](../experiments/r24_isomer_information/PROTOCOL.txt) · [Resultados](../experiments/r24_isomer_information/RESULTS.txt) |
| r25 discriminative peak reliability | [Protocolo](../experiments/r25_discriminative_peak_reliability/PROTOCOL.txt) · [Resultados](../experiments/r25_discriminative_peak_reliability/RESULTS.txt) |
| r26 soft uncertainty | [Protocolo](../experiments/r26_soft_uncertainty/PROTOCOL.txt) · [Resultados](../experiments/r26_soft_uncertainty/RESULTS.txt) |
| r27 fragment presence student | [Protocolo](../experiments/r27_fragment_presence_student/PROTOCOL.txt) · [Resultados](../experiments/r27_fragment_presence_student/RESULTS.txt) |
| r28 isomer contrastive | [Protocolo](../experiments/r28_isomer_contrastive/PROTOCOL.txt) · [Resultados](../experiments/r28_isomer_contrastive/RESULTS.txt) |
| r29 held base smoke | [Protocolo](../experiments/r29_held_base_smoke/PROTOCOL.txt) · [Resultados](../experiments/r29_held_base_smoke/RESULTS.txt) |
| r30 cached external transfer | [Protocolo](../experiments/r30_cached_external_transfer/PROTOCOL.txt) · [Resultados](../experiments/r30_cached_external_transfer/RESULTS.txt) |
| r31 spectrum structure pilot | [Protocolo](../experiments/r31_spectrum_structure_pilot/PROTOCOL.txt) · [Resultados](../experiments/r31_spectrum_structure_pilot/RESULTS.txt) |
| r31b learning control | [Protocolo](../experiments/r31b_learning_control/PROTOCOL.txt) · [Resultados](../experiments/r31b_learning_control/RESULTS.txt) |
| r32 representation foundation | [Protocolo](../experiments/r32_representation_foundation/PROTOCOL.txt) · [Resultados](../experiments/r32_representation_foundation/RESULTS.txt) |
| r33 spectral pretraining | [Protocolo](../experiments/r33_spectral_pretraining/PROTOCOL.txt) · [Preentrenamiento](../experiments/r33_spectral_pretraining/RESULTS_PRETRAINING.txt) · [Estado](../experiments/r33_spectral_pretraining/state.json) |
| r33 structural probe | [Protocolo](../experiments/r33_structural_probe/PROTOCOL.txt) · [Resultados](../experiments/r33_structural_probe/RESULTS.txt) |
| r34 structural finetuning | [Protocolo](../experiments/r34_structural_finetuning/PROTOCOL.txt) · [Resultados](../experiments/r34_structural_finetuning/RESULTS.txt) · [Cierre](../experiments/r34_structural_finetuning/COMPLETED_REVIEW.json) |
| r35 open retrieval | [Protocolo](../experiments/r35_open_retrieval/PROTOCOL.txt) · [Resultados](../experiments/r35_open_retrieval/RESULTS.txt) · [Evaluación revisada](../experiments/r35_open_retrieval/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r35_open_retrieval/COMPLETED_REVIEW.json) |
| r36 composition reranking | [Protocolo](../experiments/r36_composition_reranking/PROTOCOL.txt) · [Resultados](../experiments/r36_composition_reranking/RESULTS.txt) · [Evaluación revisada](../experiments/r36_composition_reranking/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r36_composition_reranking/COMPLETED_REVIEW.json) |
| r37 strong base transfer | [Protocolo](../experiments/r37_strong_base_transfer/PROTOCOL.txt) · [Evaluación revisada](../experiments/r37_strong_base_transfer/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r37_strong_base_transfer/COMPLETED_REVIEW.json) · [Decisión](../experiments/r37_strong_base_transfer/DECISION.json) |
| r38 metadata robustness | [Protocolo](../experiments/r38_metadata_robustness/PROTOCOL.txt) · [Evaluación revisada](../experiments/r38_metadata_robustness/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r38_metadata_robustness/COMPLETED_REVIEW.json) |
| r39 condition dropout | [Protocolo](../experiments/r39_condition_dropout/PROTOCOL.txt) · [Evaluación revisada](../experiments/r39_condition_dropout/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r39_condition_dropout/COMPLETED_REVIEW.json) · [Decisión](../experiments/r39_condition_dropout/DECISION.json) |
| r40 evidence leakage audit | [Protocolo](../experiments/r40_evidence_leakage_audit/PROTOCOL.txt) · [Evaluación revisada](../experiments/r40_evidence_leakage_audit/REVIEWED_RESULTS.txt) |
| r41 discriminative fingerprint audit | [Protocolo](../experiments/r41_discriminative_fingerprint_audit/PROTOCOL.txt) · [Evaluación revisada](../experiments/r41_discriminative_fingerprint_audit/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r41_discriminative_fingerprint_audit/COMPLETED_REVIEW.json) |
| r42 isomer discriminative bits | [Protocolo](../experiments/r42_isomer_discriminative_bits/PROTOCOL.txt) · [Evaluación revisada](../experiments/r42_isomer_discriminative_bits/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r42_isomer_discriminative_bits/COMPLETED_REVIEW.json) · [Decisión](../experiments/r42_isomer_discriminative_bits/DECISION.json) |
| r43 fingerprint readout | [Protocolo](../experiments/r43_fingerprint_readout/PROTOCOL.txt) · [Evaluación revisada](../experiments/r43_fingerprint_readout/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r43_fingerprint_readout/COMPLETED_REVIEW.json) |
| r44 multiview information | [Protocolo](../experiments/r44_multiview_information/PROTOCOL.txt) · [Evaluación revisada](../experiments/r44_multiview_information/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r44_multiview_information/COMPLETED_REVIEW.json) |
| r45 multiview replication | [Protocolo](../experiments/r45_multiview_replication/PROTOCOL.txt) · [Evaluación revisada](../experiments/r45_multiview_replication/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r45_multiview_replication/COMPLETED_REVIEW.json) |
| r46 learned multiview | [Evaluación revisada](../experiments/r46_learned_multiview/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r46_learned_multiview/COMPLETED_REVIEW.json) |
| r47 multiview outer | [Protocolo](../experiments/r47_multiview_outer/PROTOCOL.txt) · [Evaluación revisada](../experiments/r47_multiview_outer/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r47_multiview_outer/COMPLETED_REVIEW.json) |
| r48 public base transfer | [Evaluación revisada](../experiments/r48_public_base_transfer/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r48_public_base_transfer/COMPLETED_REVIEW.json) |
| r49 tims public reliability | [Protocolo](../experiments/r49_tims_public_reliability/PROTOCOL.txt) · [Evaluación revisada](../experiments/r49_tims_public_reliability/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r49_tims_public_reliability/COMPLETED_REVIEW.json) |
| r50 public measurement utility | [Protocolo](../experiments/r50_public_measurement_utility/PROTOCOL.txt) · [Cierre](../experiments/r50_public_measurement_utility/COMPLETED_REVIEW.json) · [Mediciones](../experiments/r50_public_measurement_utility/RESULTS.json) · [Estado](../experiments/r50_public_measurement_utility/state.json) |
| r51 destination selector | [Protocolo](../experiments/r51_destination_selector/PROTOCOL.txt) · [Cierre](../experiments/r51_destination_selector/COMPLETED_REVIEW.json) · [Mediciones](../experiments/r51_destination_selector/RESULTS.json) · [Estado](../experiments/r51_destination_selector/state.json) |
| r52 own retrieval transfer | [Protocolo](../experiments/r52_own_retrieval_transfer/PROTOCOL.txt) · [Cierre](../experiments/r52_own_retrieval_transfer/COMPLETED_REVIEW.json) · [Mediciones](../experiments/r52_own_retrieval_transfer/RESULTS.json) · [Estado](../experiments/r52_own_retrieval_transfer/state.json) |
| r53 catalogue coverage | [Protocolo](../experiments/r53_catalogue_coverage/PROTOCOL.txt) · [Evaluación revisada](../experiments/r53_catalogue_coverage/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r53_catalogue_coverage/COMPLETED_REVIEW.json) |
| r54 pubchem open windows | [Protocolo](../experiments/r54_pubchem_open_windows/PROTOCOL.txt) · [Cierre](../experiments/r54_pubchem_open_windows/COMPLETED_REVIEW.json) · [Mediciones](../experiments/r54_pubchem_open_windows/RESULTS.json) · [Estado](../experiments/r54_pubchem_open_windows/state.json) |
| r55 pubchem identity audit | [Protocolo](../experiments/r55_pubchem_identity_audit/PROTOCOL.txt) · [Evaluación revisada](../experiments/r55_pubchem_identity_audit/REVIEWED_RESULTS.txt) · [Cierre](../experiments/r55_pubchem_identity_audit/COMPLETED_REVIEW.json) |
| r56 public fingerprint contract | [Protocolo](../experiments/r56_public_fingerprint_contract/PROTOCOL.txt) · [Cierre](../experiments/r56_public_fingerprint_contract/COMPLETED_REVIEW.json) · [Mediciones](../experiments/r56_public_fingerprint_contract/RESULTS.json) · [Estado](../experiments/r56_public_fingerprint_contract/state.json) |
| r57 stored fingerprint contract | [Protocolo](../experiments/r57_stored_fingerprint_contract/PROTOCOL.txt) · [Cierre](../experiments/r57_stored_fingerprint_contract/COMPLETED_REVIEW.json) · [Mediciones](../experiments/r57_stored_fingerprint_contract/RESULTS.json) · [Estado](../experiments/r57_stored_fingerprint_contract/state.json) |
| r58 two stage pubchem | [Protocolo](../experiments/r58_two_stage_pubchem/PROTOCOL.txt) · [Cierre](../experiments/r58_two_stage_pubchem/COMPLETED_REVIEW.json) · [Mediciones](../experiments/r58_two_stage_pubchem/RESULTS.json) · [Estado](../experiments/r58_two_stage_pubchem/state.json) |
| r59 public retrieval integration | [Protocolo](../experiments/r59_public_retrieval_integration/PROTOCOL.txt) · [Estado](../experiments/r59_public_retrieval_integration/state.json) |
| r59b identity corrected integration | [Protocolo](../experiments/r59b_identity_corrected_integration/PROTOCOL.txt) · [Resultados](../experiments/r59b_identity_corrected_integration/RESULTS.txt) · [Cierre](../experiments/r59b_identity_corrected_integration/COMPLETED_REVIEW.json) |
| r60 identity contract | [Protocolo](../experiments/r60_identity_contract/PROTOCOL.txt) · [Resultados](../experiments/r60_identity_contract/RESULTS.txt) |
| r61 full base bridge96 | [Protocolo](../experiments/r61_full_base_bridge96/PROTOCOL.txt) · [Mediciones](../experiments/r61_full_base_bridge96/RESULTS.json) · [Estado](../experiments/r61_full_base_bridge96/state.json) · [Estado de la ejecución](../experiments/r61_full_base_bridge96/launch_state.json) |
| r61 full base contract | [Protocolo](../experiments/r61_full_base_contract/PROTOCOL.txt) · [Resultados](../experiments/r61_full_base_contract/RESULTS.txt) |
| r62 full base difficulty | [Protocolo](../experiments/r62_full_base_difficulty/PROTOCOL.txt) · [Evaluación revisada](../experiments/r62_full_base_difficulty/REVIEWED_RESULTS.txt) |
| r63 continuation control | [Protocolo](../experiments/r63_continuation_control/PROTOCOL.txt) · [Evaluación revisada](../experiments/r63_continuation_control/REVIEWED_RESULTS.txt) |
| r63 external component audit | [Protocolo](../experiments/r63_external_component_audit/PROTOCOL.txt) · [Evaluación revisada](../experiments/r63_external_component_audit/REVIEWED_RESULTS.txt) |
| r63 matched rivals pilot | [Protocolo](../experiments/r63_matched_rivals_pilot/PROTOCOL.txt) · [Evaluación revisada](../experiments/r63_matched_rivals_pilot/REVIEWED_RESULTS.txt) |
| r65 balanced isomer pilot | [Protocolo](../experiments/r65_balanced_isomer_pilot/PROTOCOL.txt) · [Evaluación revisada](../experiments/r65_balanced_isomer_pilot/REVIEWED_RESULTS.txt) |
| r65 frozen outer control | [Protocolo](../experiments/r65_frozen_outer_control/PROTOCOL.txt) · [Evaluación revisada](../experiments/r65_frozen_outer_control/REVIEWED_RESULTS.txt) |
| r65 local evidence pilot | [Protocolo](../experiments/r65_local_evidence_pilot/PROTOCOL.txt) · [Evaluación revisada](../experiments/r65_local_evidence_pilot/REVIEWED_RESULTS.txt) |
| r65 reciprocal isomer diagnostic | [Protocolo](../experiments/r65_reciprocal_isomer_diagnostic/PROTOCOL.txt) · [Evaluación revisada](../experiments/r65_reciprocal_isomer_diagnostic/REVIEWED_RESULTS.txt) |
| r65 replay preservation | [Protocolo](../experiments/r65_replay_preservation/PROTOCOL.txt) · [Evaluación revisada](../experiments/r65_replay_preservation/REVIEWED_RESULTS.txt) |
| r65 trained prior control | [Protocolo](../experiments/r65_trained_prior_control/PROTOCOL.txt) · [Evaluación revisada](../experiments/r65_trained_prior_control/REVIEWED_RESULTS.txt) |
| r66 rare external baseline | [Protocolo](../experiments/r66_rare_external_baseline/PROTOCOL.txt) · [Estado](../experiments/r66_rare_external_baseline/state.json) |
| r67 class3 generation audit | [Protocolo](../experiments/r67_class3_generation_audit/PROTOCOL.txt) · [Conclusiones](../experiments/r67_class3_generation_audit/RESULTADOS_Y_SIGUIENTE_PASO.txt) · [Estado](../experiments/r67_class3_generation_audit/state.json) |
| r67b generation repairs | [Protocolo](../experiments/r67b_generation_repairs/PROTOCOL.txt) · [Evaluación revisada](../experiments/r67b_generation_repairs/REVIEWED_RESULTS.txt) |
| r67c mass feasible parents | [Bitácora de la campaña](../experiments/STATUS.txt) |
| r68 full mass repair | [Protocolo](../experiments/r68_full_mass_repair/PROTOCOL.txt) · [Estado](../experiments/r68_full_mass_repair/state.json) |
| r69 fresh mass confirmation | [Protocolo](../experiments/r69_fresh_mass_confirmation/PROTOCOL.txt) · [Estado](../experiments/r69_fresh_mass_confirmation/state.json) |
| r70 parent feasibility census | [Protocolo](../experiments/r70_parent_feasibility_census/PROTOCOL.txt) · [Estado](../experiments/r70_parent_feasibility_census/state.json) |
| r71 chemical case review | [Protocolo](../experiments/r71_chemical_case_review/PROTOCOL.txt) · [Estado](../experiments/r71_chemical_case_review/state.json) |
| r72 fixed isomers | [Protocolo](../experiments/r72_fixed_isomers/PROTOCOL.txt) · [Resultados](../experiments/r72_fixed_isomers/RESULTS.txt) |
| r73 amine analogs | [Protocolo](../experiments/r73_amine_analogs/PROTOCOL.txt) · [Resultados](../experiments/r73_amine_analogs/RESULTS.txt) |
| r74 v589 amine transfer | [Protocolo](../experiments/r74_v589_amine_transfer/PROTOCOL.txt) · [Resultados](../experiments/r74_v589_amine_transfer/RESULTS.txt) |
| r75 v589 amine tail | [Protocolo](../experiments/r75_v589_amine_tail/PROTOCOL.txt) |
| r76 v589 case review | [Protocolo](../experiments/r76_v589_case_review/PROTOCOL.txt) |
| r77 spectral analogs | [Informe](../experiments/r77_spectral_analogs/README.md) |
| r78 v589 fresh confirmation | [Protocolo](../experiments/r78_v589_fresh_confirmation/PROTOCOL.txt) · [Resultados](../experiments/r78_v589_fresh_confirmation/RESULTS.txt) · [Mediciones](../experiments/r78_v589_fresh_confirmation/RESULTS.json) |
