from abx.eval.niche_runner import exact_match, f1_score


def test_exact_match_normalization() -> None:
    assert exact_match("The Orion capsule", "Orion capsule") == 1.0
    assert exact_match("5 meters", "5 m") == 0.0


def test_f1_score_partial_overlap() -> None:
    score = f1_score("Near Rectilinear Halo Orbit", "Near Rectilinear Halo Orbit")
    assert score == 1.0
    partial = f1_score("Rectilinear Halo Orbit", "Near Rectilinear Halo Orbit")
    assert 0.5 < partial < 1.0
