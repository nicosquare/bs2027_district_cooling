def test_package_and_library_import():
    import dclib
    import bs2027_district_cooling  # noqa: F401
    assert dclib.__name__ == "dclib"
