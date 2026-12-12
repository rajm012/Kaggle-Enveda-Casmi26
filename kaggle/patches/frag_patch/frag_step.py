        # ==== OUR ADDITION: fragmentation score as a 7th fusion member (lam 0.5, rank 1 still kept) ====
        # Scores ranks 2-25 of the lists step 6 fuses, [M+H]+ / [M-H]- spectra only; other lists/adducts unscored.
        # Own time budget; any failure in the rerun leaves _frag_out empty (= the 0.531's 6-member fusion).
        _frag_out = {}
        _audit['n_frag_scored'] = 0
        _audit['frag_status'] = 'not run'
        try:
            _fr_t0 = _ig_time.time()
            _left_f = (8.75 * 3600.0 - (_fr_t0 - float(_nb_t0)) - 300.0) if isinstance(_nb_t0, (int, float)) else 3600.0
            _fr_bgt = min(900.0, max(0.0, (_left_f - 2400.0) * 0.3)) if _is_rerun else 600.0
            _fr_jobs = []
            for _mid in _ice_cands_by_mid:
                _cs = [s for s in _fc_cands_by_mid.get(_mid, [])[1:25] if s]
                if len(_cs) < 2:
                    continue
                _specs = []
                for _r in _qrows.get(_mid, []):
                    _ad = str(getattr(_r, 'adduct', '') or '')
                    if _ad not in _FR_ION:
                        continue
                    _p = _fr_prep(_v6k.array_value(_r.ms2_mzs), _v6k.array_value(_r.ms2_normalized_intensities), float(_r.precursor_mz))
                    if _p is not None:
                        _specs.append((_p[0], _p[1], _FR_ION[_ad]))
                if _specs:
                    _fr_jobs.append((_mid, _specs, _cs))
            _audit['frag_jobs'] = len(_fr_jobs)
            if _fr_jobs and _fr_bgt >= 60.0:
                import multiprocessing as _fr_mp
                _fr_pool = _fr_mp.get_context('fork').Pool(max(1, min(8, _ig_os.cpu_count() or 2)))
                try:
                    for _fmid, _fo in _fr_pool.imap_unordered(_fr_job, _fr_jobs, chunksize=2):
                        if len(_fo) >= 2:
                            _frag_out[_fmid] = _fo
                        if _ig_time.time() - _fr_t0 > _fr_bgt:
                            _audit['frag_status'] = 'budget hit'
                            break
                finally:
                    _fr_pool.terminate()
                if _audit['frag_status'] == 'not run':
                    _audit['frag_status'] = 'ok'
            else:
                _audit['frag_status'] = f'skipped (jobs {len(_fr_jobs)}, budget {_fr_bgt:.0f}s)'
            _audit['n_frag_scored'] = len(_frag_out)
            _audit['frag_s'] = round(_ig_time.time() - _fr_t0, 1)
        except Exception as _fr_e:
            _frag_out = {}
            _audit['frag_status'] = 'error: ' + repr(_fr_e)[:200]
            if not _is_rerun:
                raise
        print('[FRAG]', _ig_json.dumps({k: _audit.get(k) for k in ('frag_status', 'frag_jobs', 'n_frag_scored', 'frag_s')}), flush=True)
        # ==================================================================================================

