from demo import retrieve


def test_retrieval():
    assert retrieve("bearing vibration")[0][0] == 0


def test_abstention():
    assert retrieve("xyzzy") == []
