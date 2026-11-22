        # -- DOCLEAD (private probe, 2026-11-22): documentation prior at leader level ----------------------------------
        # The public final layer locks the leader and uses the documentation prior on ranks 2-25 only. Here a documented
        # candidate WITHOUT public reference spectra among the first DL_K of the base order may take the lead from a
        # documented leader, when the molecule has no library hit and the fragment check did not move the leader.
        # Score: 1/(3+b) + 0.25/(3+n) + DL_MU*pop/20 (the consensus leader rule plus the prior). The old leader goes to
        # rank 2. Any error leaves the public order untouched.
        try:
            if DL_MU > 0 and p[0] == v[0] and cinfo and not lib_hit and leader in cinfo and cinfo[leader][2] in pop_map:
                def _dl(_s):
                    _br, _nr, _k = cinfo[_s]
                    return 1.0 / (3.0 + _br) + 0.25 / (3.0 + _nr) + DL_MU * float(pop_map.get(_k, 0.0)) / 20.0
                _cands = [_s for _s in rest if _s in cinfo and cinfo[_s][0] <= DL_K and cinfo[_s][2] in pop_map
                          and not float(spec_map.get(cinfo[_s][2], 0.0)) > 0.0]
                if _cands:
                    _best = max(_cands, key=_dl)
                    if _dl(_best) > _dl(leader):
                        rest = [leader] + [_x for _x in rest if _x != _best]
                        leader = _best
                        counts['doclead_moves'] = counts.get('doclead_moves', 0) + 1
                        counts.setdefault('doclead_ids', []).append(mid)
                counts['doclead_eligible'] = counts.get('doclead_eligible', 0) + 1
        except Exception as _dl_exc:
            counts['doclead_errors'] = counts.get('doclead_errors', 0) + 1
