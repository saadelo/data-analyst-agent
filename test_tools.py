import pytest

from main import agent
from tools import (
    DATASETS,
    Filter,
    Metric,
    describe_columns,
    filter_rows,
    group_aggregate,
    load_csv,
)

CSV = """region,produit,quantite,prix_unitaire,date
Nord,Pomme,10,2.5,2024-01-15
Sud,Pomme,4,2.5,2024-01-16
Nord,Poire,7,3.0,2024-01-17
Est,Pomme,0,2.5,2024-01-18
Sud,Poire,12,3.0,2024-01-19
Nord,Pomme,5,2.5,2024-01-20
"""


@pytest.fixture(autouse=True)
def clean_store():
    DATASETS.clear()
    yield
    DATASETS.clear()


def test_load_csv_returns_structure():
    result = load_csv(csv_text=CSV)
    assert result == {
        "dataset": "dataset",
        "rows": 6,
        "columns": ["region", "produit", "quantite", "prix_unitaire", "date"],
    }


def test_load_csv_rejects_invalid_content():
    with pytest.raises(Exception, match="Analyse CSV impossible"):
        load_csv(csv_text="not;a;valid\n\"unclosed")


def test_load_csv_rejects_empty():
    with pytest.raises(Exception, match="vide"):
        load_csv(csv_text="  \n ")


def test_describe_columns_numeric_and_categorical():
    load_csv(csv_text=CSV)
    result = describe_columns()
    by_name = {c["name"]: c for c in result["columns"]}
    assert by_name["quantite"]["min"] == 0
    assert by_name["quantite"]["max"] == 12
    assert by_name["quantite"]["mean"] == pytest.approx(6.333333)
    assert by_name["region"]["unique"] == 3
    assert by_name["region"]["missing"] == 0
    assert {"value": "Pomme", "count": 4} in by_name["produit"]["top_values"]


def test_describe_unknown_dataset():
    with pytest.raises(Exception, match="introuvable"):
        describe_columns(dataset_name="autre")


def test_filter_rows_operators():
    load_csv(csv_text=CSV)
    result = filter_rows(conditions=[Filter(column="region", operator="eq", value="Nord")])
    assert result["matched_rows"] == 3
    assert result["total_rows"] == 6

    result = filter_rows(
        conditions=[Filter(column="quantite", operator="gt", value="5")],
    )
    assert result["matched_rows"] == 3

    result = filter_rows(
        conditions=[
            Filter(column="produit", operator="eq", value="Pomme"),
            Filter(column="quantite", operator="between", value=4, value_max=10),
        ],
    )
    assert result["matched_rows"] == 3

    result = filter_rows(conditions=[Filter(column="date", operator="lt", value="2024-01-18")])
    assert result["matched_rows"] == 3

    result = filter_rows(conditions=[Filter(column="region", operator="in", value=["Sud", "Est"])])
    assert result["matched_rows"] == 3


def test_filter_rows_all_rows_when_no_conditions():
    load_csv(csv_text=CSV)
    result = filter_rows(conditions=[])
    assert result["matched_rows"] == 6
    assert result["returned_rows"] == 6


def test_filter_rows_unknown_column():
    load_csv(csv_text=CSV)
    with pytest.raises(Exception, match="Colonne 'ville' introuvable"):
        filter_rows(conditions=[Filter(column="ville", operator="eq", value="Paris")])


def test_group_aggregate_sum_and_mean():
    load_csv(csv_text=CSV)
    result = group_aggregate(
        group_by=["region"],
        metrics=[
            Metric(column="*", function="count"),
            Metric(column="quantite", function="sum"),
            Metric(column="prix_unitaire", function="mean"),
        ],
        order_by="quantite_sum",
    )
    assert result["rows_used"] == 6
    assert result["groups"] == 3
    rows = {r["region"]: r for r in result["rows"]}
    assert rows["Nord"]["count"] == 3
    assert rows["Nord"]["quantite_sum"] == 22
    assert rows["Sud"]["quantite_sum"] == 16
    assert rows["Est"]["quantite_sum"] == 0
    assert result["rows"][0]["region"] == "Nord"


def test_group_aggregate_with_filters_and_nunique():
    load_csv(csv_text=CSV)
    result = group_aggregate(
        group_by=["produit"],
        metrics=[Metric(column="region", function="nunique")],
        filters=[Filter(column="quantite", operator="ge", value=5)],
    )
    rows = {r["produit"]: r for r in result["rows"]}
    assert rows["Pomme"]["region_nunique"] == 1
    assert rows["Poire"]["region_nunique"] == 2


def test_group_aggregate_rejects_non_numeric_sum():
    load_csv(csv_text=CSV)
    with pytest.raises(Exception, match="exige une colonne numérique"):
        group_aggregate(group_by=["region"], metrics=[Metric(column="produit", function="sum")])


def test_group_aggregate_rejects_empty_group_by():
    load_csv(csv_text=CSV)
    with pytest.raises(Exception, match="au moins une colonne"):
        group_aggregate(group_by=[], metrics=[Metric(column="*", function="count")])


def test_agent_definition():
    assert agent.name == "data-analyst"
    tool_names = {tool.name for tool in agent._tool_objects()}
    assert tool_names == {"load_csv", "describe_columns", "filter_rows", "group_aggregate"}
