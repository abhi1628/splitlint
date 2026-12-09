import json

from splitlint.cli import main

LEAKY = "X = StandardScaler().fit_transform(X)\nX_tr, X_te, y_tr, y_te = train_test_split(X, y)\n"


def test_exit_codes(tmp_path, capsys):
    leaky = tmp_path / "leaky.py"
    leaky.write_text(LEAKY)
    clean = tmp_path / "clean.py"
    clean.write_text("x = 1\n")
    assert main(["check", str(leaky)]) == 1
    assert main(["check", str(clean)]) == 0
    assert main(["check", str(leaky), "--ignore", "SL1"]) == 0
    assert main(["check", str(tmp_path / "missing.py")]) == 2
    capsys.readouterr()


def test_json_output(tmp_path, capsys):
    leaky = tmp_path / "leaky.py"
    leaky.write_text(LEAKY)
    main(["check", str(leaky), "--format", "json"])
    payload = json.loads(capsys.readouterr().out)
    finding = payload["findings"][0]
    assert finding["code"] == "SL101"
    assert finding["rule"] == "preprocessing-before-split"
    assert finding["line"] == 1
    assert finding["category"] == "preprocessing"
    assert finding["scope"] == "test"


def test_github_annotations(tmp_path, capsys):
    leaky = tmp_path / "leaky.py"
    leaky.write_text(LEAKY)
    main(["check", str(leaky), "--format", "github"])
    out = capsys.readouterr().out
    assert out.startswith(f"::warning file={leaky},line=1,col=5,title=SL101")


def test_rules_lists_every_rule(capsys):
    assert main(["rules"]) == 0
    out = capsys.readouterr().out
    for code in ["SL101", "SL102", "SL103", "SL104", "SL201", "SL202", "SL301", "SL302"]:
        assert code in out
