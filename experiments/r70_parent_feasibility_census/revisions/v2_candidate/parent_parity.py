"""Exact parent equality, or explicitly audited internal exact-score tie permutation.

No sorting or mutation of the retrieved analogue list. No tolerance/epsilon. The
exception is restricted to all six visited parents, identical selected SIDs,
and no cap150. Thus it cannot forgive a changed membership/cutoff/early stop.
"""
import json


def compare_parents(original, expected, *, max_per_parent=60):
    historical=expected['parents']
    diagnostic={
        'historical':[dict(p) for p in historical],
        'observed_selected':[dict(p) for p in original],
        'historical_accepted_total_cap_reached':expected['accepted_total_cap_reached'],
        'query_id':expected['query_id'],
    }
    def require(condition,reason):
        if not condition:
            raise AssertionError('Historical parent parity: '+reason+' | '+json.dumps(diagnostic,allow_nan=False))
    require(len(historical)<=len(original),'too few observed selected parents')
    require(len({p['sid'] for p in original})==len(original),'duplicate observed SID')
    require([p['parent_rank'] for p in historical]==list(range(1,len(historical)+1)),'invalid historical ranks')
    positional=all(old['sid']==row['sid'] for old,row in zip(historical,original))
    if not positional:
        require(len(historical)==len(original)==6,'tie exception requires all six parents')
        require(expected['accepted_total_cap_reached'] is False,'tie exception forbidden after cap150')
        require({p['sid'] for p in historical}=={p['sid'] for p in original},'selected SID membership changed')
        # A different score at any position means movement across score groups.
        require(all(float(a['similarity'])==float(b['similarity']) for a,b in zip(historical,original)),
                'permutation crosses an exact-score tie group')
    observed={p['sid']:p for p in original}
    for old in historical:
        row=observed.get(old['sid']);require(row is not None,'historical SID absent')
        for field in ('similarity','delta_da','tol_da'):
            require(float(old[field])==float(row[field]),field+' changed')
        # Each observed shift/mass is checked against target independently of tie order.
        require(float(row['shift'])==float(row['delta_da']),'shift differs from delta')
        require(float(expected['target_mass'])-float(row['mass'])==float(old['delta_da']),'parent mass changed')
        require(old['max_steps']==2 and old['max_per_parent']==max_per_parent==60,'generation limits changed')
        if 'matching_combos' in old:require(old['matching_combos']==row['n_matching_combos'],'mass combinations changed')
        if 'parent_smiles' in old:require(old['parent_smiles']==row['parent_smiles'],'parent SMILES changed')
    if len(historical)<len(original):require(expected['accepted_total_cap_reached'] is True,'unexplained short historical prefix')
    return dict(historical_positional_parity=positional,
        historical_tie_equivalence=not positional,
        historical_parity_mode='POSITIONAL_EXACT' if positional else 'EXACT_SCORE_TIE_EQUIVALENT',
        historical_parent_records_verified=len(historical),
        historical_parent_diagnostic=diagnostic)
