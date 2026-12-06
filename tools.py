"""Outils d'analyse à périmètre fixe pour l'agent analyste de données.

Le modèle ne peut appeler que ces opérations (pandas) : aucune exécution de
code arbitraire n'est possible. Les jeux de données sont gardés en mémoire
par session, clé = identifiant de session.
"""

from __future__ import annotations

import io
import math
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from mistralai import agents

MAX_CSV_CHARS = 20_000_000
MAX_ROWS_OUT = 50
MAX_CELL_CHARS = 200

DATASETS: dict[str, dict[str, pd.DataFrame]] = {}

FilterOperator = Literal[
    "eq",
    "ne",
    "gt",
    "ge",
    "lt",
    "le",
    "contains",
    "startswith",
    "endswith",
    "in",
    "between",
    "is_null",
    "not_null",
]

AggregateFunction = Literal[
    "count",
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "nunique",
    "std",
]


class Filter(BaseModel):
    """Une condition de filtrage sur une colonne."""

    column: str = Field(description="Nom exact de la colonne.")
    operator: FilterOperator = Field(description="Opérateur de comparaison.")
    value: Any = Field(
        default=None,
        description="Valeur de comparaison (ou borne inférieure pour 'between', liste pour 'in').",
    )
    value_max: Any = Field(default=None, description="Borne supérieure pour 'between'.")


class Metric(BaseModel):
    """Un agrégat à calculer par groupe."""

    column: str = Field(description="Colonne à agréger ; '*' compte les lignes du groupe.")
    function: AggregateFunction = Field(description="Fonction d'agrégation.")


def _session_datasets(session_id: str) -> dict[str, pd.DataFrame]:
    return DATASETS.setdefault(session_id, {})


def _get_frame(session_id: str, name: str) -> pd.DataFrame:
    datasets = DATASETS.get(session_id, {})
    if name not in datasets:
        known = ", ".join(sorted(datasets)) if datasets else "aucun"
        raise agents.ToolError(
            f"Jeu de données '{name}' introuvable pour cette session (chargés : {known}). "
            "Rechargez d'abord le fichier CSV avec load_csv."
        )
    return datasets[name]


def _coerce_value(series: pd.Series, value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            converted = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
            if pd.isna(converted):
                raise agents.ToolError(
                    f"Valeur '{value}' non convertible en nombre pour la colonne numérique '{series.name}'."
                )
            return converted
        if pd.api.types.is_datetime64_any_dtype(series):
            converted = pd.to_datetime(pd.Series([value]), errors="coerce").iloc[0]
            if pd.isna(converted):
                raise agents.ToolError(
                    f"Valeur '{value}' non convertible en date pour la colonne '{series.name}'."
                )
            return converted
    return value


def _column_or_error(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise agents.ToolError(
            f"Colonne '{column}' introuvable. Colonnes disponibles : {', '.join(map(str, df.columns))}."
        )
    return df[column]


def _apply_filters(df: pd.DataFrame, filters: list[Filter]) -> pd.DataFrame:
    result = df
    for f in filters:
        series = _column_or_error(result, f.column)
        op = f.operator
        if op == "is_null":
            mask = series.isna()
        elif op == "not_null":
            mask = series.notna()
        elif op == "between":
            low = _coerce_value(series, f.value)
            high = _coerce_value(series, f.value_max)
            mask = (series >= low) & (series <= high)
        elif op == "in":
            values = [_coerce_value(series, v) for v in (f.value or [])]
            mask = series.isin(values)
        else:
            compared = _coerce_value(series, f.value)
            if op == "eq":
                mask = series == compared
            elif op == "ne":
                mask = series != compared
            elif op == "gt":
                mask = series > compared
            elif op == "ge":
                mask = series >= compared
            elif op == "lt":
                mask = series < compared
            elif op == "le":
                mask = series <= compared
            elif op == "contains":
                mask = series.astype("string").str.contains(str(compared), case=False, na=False)
            elif op == "startswith":
                mask = series.astype("string").str.startswith(str(compared), na=False)
            else:
                mask = series.astype("string").str.endswith(str(compared), na=False)
        result = result[mask]
    return result


def _clean_cell(value: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if pd.isna(value):
        return None
    if isinstance(value, float):
        rounded = round(value, 6)
        return int(rounded) if rounded.is_integer() and abs(rounded) < 1e15 else rounded
    if hasattr(value, "isoformat"):
        return value.isoformat()
    text = str(value)
    if len(text) > MAX_CELL_CHARS:
        return text[: MAX_CELL_CHARS - 1] + "…"
    return value


def _records(df: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    sliced = df.head(limit)
    return [
        {str(k): _clean_cell(v) for k, v in row.items()}
        for row in sliced.to_dict(orient="records")
    ]


@agents.tool
def load_csv(
    ctx: agents.ToolCallbackContext,
    /,
    csv_text: Annotated[str, Field(description="Contenu brut du fichier CSV, encodé en texte.")],
    dataset_name: Annotated[str, Field(description="Nom sous lequel garder le jeu de données.")] = "dataset",
) -> dict[str, Any]:
    """Charge un contenu CSV en mémoire pour la session et renvoie sa structure.

    Appelle cet outil avec le texte complet du fichier CSV récupéré depuis
    Google Drive. Renvoie le nom, le nombre de lignes et la liste des colonnes.
    """
    if not csv_text.strip():
        raise agents.ToolError("Le contenu CSV reçu est vide. Vérifiez le fichier et réessayez.")
    if len(csv_text) > MAX_CSV_CHARS:
        raise agents.ToolError(
            f"Fichier trop volumineux ({len(csv_text)} caractères, limite {MAX_CSV_CHARS}). "
            "Utilisez un extrait ou un fichier plus petit."
        )
    try:
        frame = pd.read_csv(io.StringIO(csv_text))
    except Exception as error:
        raise agents.ToolError(
            f"Analyse CSV impossible : {error}. Vérifiez que le contenu récupéré est bien un CSV complet."
        ) from error
    if frame.empty:
        raise agents.ToolError("Le CSV ne contient aucune ligne de données.")
    frame.columns = [str(c) for c in frame.columns]
    _session_datasets(ctx.session.id)[dataset_name] = frame
    return {
        "dataset": dataset_name,
        "rows": int(len(frame)),
        "columns": list(frame.columns),
    }


@agents.tool
def describe_columns(
    ctx: agents.ToolCallbackContext,
    /,
    dataset_name: Annotated[str, Field(description="Nom du jeu de données chargé.")] = "dataset",
) -> dict[str, Any]:
    """Décrit les colonnes du jeu de données : types, valeurs manquantes, statistiques.

    Renvoie, pour chaque colonne : type, valeurs non nulles, manquantes, uniques,
    et pour les colonnes numériques min/max/moyenne/médiane/écart-type, sinon les
    valeurs les plus fréquentes.
    """
    frame = _get_frame(ctx.session.id, dataset_name)
    columns: list[dict[str, Any]] = []
    for name in frame.columns:
        series = frame[name]
        info: dict[str, Any] = {
            "name": name,
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "missing": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
        }
        is_numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        if is_numeric:
            info.update(
                {
                    "min": _clean_cell(series.min()),
                    "max": _clean_cell(series.max()),
                    "mean": _clean_cell(series.mean()),
                    "median": _clean_cell(series.median()),
                    "std": _clean_cell(series.std()),
                }
            )
        else:
            counts = series.value_counts(dropna=True).head(5)
            info["top_values"] = [
                {"value": _clean_cell(value), "count": int(count)} for value, count in counts.items()
            ]
        columns.append(info)
    return {"dataset": dataset_name, "rows": int(len(frame)), "columns": columns}


@agents.tool
def filter_rows(
    ctx: agents.ToolCallbackContext,
    /,
    conditions: Annotated[list[Filter], Field(description="Conditions appliquées (ET logique). Liste vide = toutes les lignes.")],
    dataset_name: Annotated[str, Field(description="Nom du jeu de données chargé.")] = "dataset",
    limit: Annotated[int, Field(ge=1, le=MAX_ROWS_OUT, description="Nombre maximal de lignes renvoyées.")] = 20,
) -> dict[str, Any]:
    """Filtre les lignes selon des conditions fixes et renvoie un échantillon.

    Opérateurs disponibles : eq, ne, gt, ge, lt, le, contains, startswith,
    endswith, in, between, is_null, not_null. Renvoie le nombre de lignes
    correspondantes et les premières lignes (jusqu'à 'limit').
    """
    frame = _get_frame(ctx.session.id, dataset_name)
    matched = _apply_filters(frame, conditions)
    return {
        "dataset": dataset_name,
        "total_rows": int(len(frame)),
        "matched_rows": int(len(matched)),
        "returned_rows": int(min(len(matched), limit)),
        "rows": _records(matched, limit),
    }


@agents.tool
def group_aggregate(
    ctx: agents.ToolCallbackContext,
    /,
    group_by: Annotated[list[str], Field(description="Colonnes de regroupement (au moins une).")],
    metrics: Annotated[list[Metric], Field(description="Agrégats à calculer par groupe.")],
    dataset_name: Annotated[str, Field(description="Nom du jeu de données chargé.")] = "dataset",
    filters: Annotated[list[Filter], Field(description="Filtres appliqués avant le regroupement (ET logique).")] = [],
    order_by: Annotated[str | None, Field(description="Colonne de résultat pour trier (ex. 'chiffre_affaires_sum').")] = None,
    ascending: bool = False,
    limit: Annotated[int, Field(ge=1, le=MAX_ROWS_OUT, description="Nombre maximal de groupes renvoyés.")] = 20,
) -> dict[str, Any]:
    """Calcule des agrégats par groupe : comptage, somme, moyenne, médiane, min, max, nunique, écart-type.

    Regroupe les lignes (après filtres optionnels) par les colonnes 'group_by',
    calcule chaque métrique, trie si 'order_by' est fourni et renvoie les
    premiers groupes. Fonctions : count, sum, mean, median, min, max, nunique, std.
    """
    frame = _get_frame(ctx.session.id, dataset_name)
    if not group_by:
        raise agents.ToolError("Fournissez au moins une colonne dans 'group_by'.")
    if not metrics:
        raise agents.ToolError("Fournissez au moins une métrique dans 'metrics'.")
    for group_column in group_by:
        _column_or_error(frame, group_column)
    data = _apply_filters(frame, filters)
    grouped = data.groupby(group_by, dropna=False, observed=True)
    result = pd.DataFrame(index=grouped.size().index)
    result["count"] = grouped.size()
    for metric in metrics:
        fn = metric.function
        if fn == "count":
            column = "count" if metric.column == "*" else f"{metric.column}_count"
            result[column] = grouped.size() if metric.column == "*" else grouped[metric.column].count()
            continue
        if metric.column == "*":
            raise agents.ToolError(
                f"La colonne '*' ne supporte que la fonction 'count' (reçu : '{fn}')."
            )
        series = _column_or_error(frame, metric.column)
        if fn in {"sum", "mean", "median", "std"} and not (
            pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series)
        ):
            raise agents.ToolError(
                f"La fonction '{fn}' exige une colonne numérique ; '{metric.column}' est de type {series.dtype}."
            )
        output_name = f"{metric.column}_{fn}"
        result[output_name] = getattr(grouped[metric.column], fn)()
    result = result.reset_index()
    if order_by:
        if order_by not in result.columns:
            raise agents.ToolError(
                f"Colonne de tri '{order_by}' introuvable. Colonnes de résultat : {', '.join(map(str, result.columns))}."
            )
        result = result.sort_values(order_by, ascending=ascending)
    return {
        "dataset": dataset_name,
        "rows_used": int(len(data)),
        "groups": int(len(result)),
        "returned_groups": int(min(len(result), limit)),
        "rows": _records(result, limit),
    }
