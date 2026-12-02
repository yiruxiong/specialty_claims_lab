import pandas as pd
import pytest
from pydantic import ValidationError

from specialty_claims_lab.core.config import LabConfig, SyntheticConfig, dump_config, load_config
from specialty_claims_lab.core.contracts import Column, ContractViolation, TableSchema, validate


def test_contract_detects_violations():
    schema = TableSchema(
        "t",
        (
            Column("a", "int", min=0),
            Column("b", "category", allowed=("x", "y")),
            Column("c", "float", nullable=True),
        ),
        primary_key=("a",),
    )
    ok = pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [None, 1.0]})
    assert validate(ok, schema).ok
    bad = pd.DataFrame({"a": [1, 1, -1], "b": ["x", "z", "y"], "c": [1.0, 2.0, 3.0]})
    rep = validate(bad, schema, raise_on_error=False)
    joined = " ".join(rep.errors)
    assert "below" in joined and "disallowed" in joined and "primary key" in joined
    with pytest.raises(ContractViolation):
        validate(bad, schema)
    with pytest.raises(ContractViolation):
        validate(ok.drop(columns="b"), schema)


def test_config_roundtrip_and_overrides(tmp_path):
    cfg = load_config(overrides={"synthetic.seed": 3, "synthetic.n_policies": 100})
    assert isinstance(cfg, LabConfig) and cfg.synthetic.seed == 3
    dump_config(cfg, tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml").synthetic.n_policies == 100
    with pytest.raises(ValidationError):
        SyntheticConfig(nonexistent_field=1)
