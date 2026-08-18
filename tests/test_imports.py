def test_core_imports_without_optional_cosmology_packages():
    import marg_fast_slow as mfs

    assert mfs.FastProblem is not None
    assert mfs.LaplaceISIntegrator is not None

