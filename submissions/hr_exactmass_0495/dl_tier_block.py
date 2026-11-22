    # -- DOCLEAD tier (private probe, 2026-11-22) --------------------------------------------------------------------
    # The pool table knows the documentation of pool structures only, so PubChem-channel candidates count as
    # undocumented. For the candidate keys it does not know, read the same two counts (log1p substances + log1p
    # PubMed) and the spectral-library source flag from the public PubChem tier arrays. Any error keeps the maps as
    # they were.
    DL_TIER_INFO = dict(status='off')
    if DL_TIER:
        try:
            import time as _dl_time
            _dl_t0 = _dl_time.time()
            _dl_need = sorted({_k for _ci in evidence_by_mid.values() for (_b, _n, _k) in _ci.values()
                               if isinstance(_k, str) and len(_k) == 14 and _k not in pop_map})
            _dl_hit = sorted(INPUT.rglob('pc_ik14.npy'))
            DL_TIER_INFO = dict(status='no tier arrays' if not _dl_hit else 'nothing to look up', wanted=len(_dl_need))
            if _dl_need and _dl_hit:
                _dl_dir = _dl_hit[0].parent
                _dl_ik = np.load(_dl_dir / 'pc_ik14.npy', mmap_mode='r')
                _dl_ls = np.load(_dl_dir / 'pc_lsid.npy', mmap_mode='r')
                _dl_lp = np.load(_dl_dir / 'pc_lpmid.npy', mmap_mode='r')
                _dl_sm = np.load(_dl_dir / 'pc_src_mask.npy', mmap_mode='r')
                assert len(_dl_ik) == len(_dl_ls) == len(_dl_lp) == len(_dl_sm)
                _dl_want = np.array(_dl_need, dtype=_dl_ik.dtype)
                _dl_pop, _dl_spec = {}, {}
                for _s0 in range(0, len(_dl_ik), 4000000):
                    _blk = np.asarray(_dl_ik[_s0:_s0 + 4000000])
                    _idx = np.flatnonzero(np.isin(_blk, _dl_want))
                    if len(_idx):
                        _pp = (np.asarray(_dl_ls[_s0:_s0 + 4000000])[_idx].astype(np.float64)
                               + np.asarray(_dl_lp[_s0:_s0 + 4000000])[_idx].astype(np.float64))
                        _ff = np.asarray(_dl_sm[_s0:_s0 + 4000000])[_idx].astype(np.int64) & 1   # bit 0: spectral library
                        for _k, _v, _f in zip(_blk[_idx], _pp, _ff):
                            _k = _k.decode() if isinstance(_k, bytes) else str(_k)
                            if _v > _dl_pop.get(_k, -1.0):
                                _dl_pop[_k] = float(_v)
                            _dl_spec[_k] = max(int(_f), _dl_spec.get(_k, 0))
                pop_map = dict(pop_map)
                spec_map = dict(spec_map)
                for _k, _v in _dl_pop.items():
                    if _k not in pop_map and np.isfinite(_v):
                        pop_map[_k] = _v
                        spec_map[_k] = _dl_spec.get(_k, 0)
                DL_TIER_INFO = dict(status='applied', wanted=len(_dl_need), found=len(_dl_pop), seconds=round(_dl_time.time() - _dl_t0, 1))
            print('DOCLEAD tier:', DL_TIER_INFO)
        except Exception as _dl_exc:
            DL_TIER_INFO = dict(status='failed', error=repr(_dl_exc)[:300])
            print('DOCLEAD tier failed; pool-only documentation is kept.', DL_TIER_INFO['error'])
    rep['doclead_tier'] = DL_TIER_INFO
