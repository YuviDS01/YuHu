import re
import pandas as pd


MIN_MATCH_COVERAGE = 0.50


def normalize_column_name(name):
    """Normalize column names for relationship detection."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def normalize_key(series):
    """Convert keys to comparable strings without treating nulls as values."""
    values = series.astype("string").str.strip()
    return values.replace("", pd.NA)


def inspect_relationship(left_df, right_df, left_name, right_name):
    """Detect and validate possible joins, including subset relationships."""

    left_columns = {
        normalize_column_name(col): col for col in left_df.columns
    }
    right_columns = {
        normalize_column_name(col): col for col in right_df.columns
    }

    common = set(left_columns) & set(right_columns)
    candidates = []

    for normalized_name in common:
        left_col = left_columns[normalized_name]
        right_col = right_columns[normalized_name]

        left_keys = normalize_key(left_df[left_col]).dropna()
        right_keys = normalize_key(right_df[right_col]).dropna()

        if left_keys.empty or right_keys.empty:
            continue

        left_unique = left_keys.is_unique
        right_unique = right_keys.is_unique

        left_set = set(left_keys.unique())
        right_set = set(right_keys.unique())

        matched_values = left_set & right_set

        left_coverage = len(matched_values) / len(left_set)
        right_coverage = len(matched_values) / len(right_set)

        if left_unique and right_unique:
            relation = "One-to-One"
        elif left_unique and not right_unique:
            relation = "One-to-Many"
        elif not left_unique and right_unique:
            relation = "Many-to-One"
        else:
            relation = "Many-to-Many"

        # For a left join, the right-side key must be unique.
        # A subset on the right is acceptable when its values
        # are reliably found in the left dataset.
        if not right_unique:
            safe = False
            reason = "Right-side key is not unique; join may multiply rows."

        elif left_coverage >= MIN_MATCH_COVERAGE:
            safe = True
            reason = "Sufficient left-side matching coverage."

        elif right_coverage >= 0.95:
            safe = True
            reason = "Right dataset is a well-matched subset of the left dataset."

        else:
            safe = False
            reason = "Insufficient matching coverage."

        confidence = (
            0.60 * max(left_coverage, right_coverage)
            + 0.20 * float(left_unique)
            + 0.20 * float(right_unique)
        )

        candidates.append({
            "Left Dataset": left_name,
            "Right Dataset": right_name,
            "Left Key": left_col,
            "Right Key": right_col,
            "Relationship": relation,
            "Match Coverage (%)": round(left_coverage * 100, 2),
            "Reverse Coverage (%)": round(right_coverage * 100, 2),
            "Left Unique": left_unique,
            "Right Unique": right_unique,
            "Confidence (%)": round(confidence * 100, 2),
            "Status": "Safe candidate" if safe else "Review required",
            "Reason": reason,
            "_safe": safe,
            "_score": confidence,
        })

    return sorted(
        candidates,
        key=lambda item: item["_score"],
        reverse=True
    )


def detect_all_relationships(datasets):
    """Inspect every uploaded dataset pair."""
    names = list(datasets)
    results = []

    for i, left_name in enumerate(names):
        for right_name in names[i + 1:]:
            results.extend(
                inspect_relationship(
                    datasets[left_name],
                    datasets[right_name],
                    left_name,
                    right_name
                )
            )

    return results

def remove_redundant_columns(
    merged,
    left_columns,
    right_columns,
    suffix,
    matched_mask
):
    """Remove duplicate right-side columns only when matched values agree."""

    removed_columns = []
    conflicting_columns = []

    common_columns = set(left_columns) & set(right_columns)

    for column in common_columns:
        right_column = f"{column}{suffix}"

        if column not in merged.columns or right_column not in merged.columns:
            continue

        # Do not make a decision if no rows matched.
        if not matched_mask.any():
            continue

        left_values = merged.loc[matched_mask, column]
        right_values = merged.loc[matched_mask, right_column]

        # Compare numeric values numerically; compare other values as trimmed text.
        if (
            pd.api.types.is_numeric_dtype(left_values)
            and pd.api.types.is_numeric_dtype(right_values)
        ):
            equal = left_values.eq(right_values) | (
                left_values.isna() & right_values.isna()
            )
        else:
            left_text = left_values.astype("string").str.strip()
            right_text = right_values.astype("string").str.strip()

            equal = left_text.eq(right_text) | (
                left_text.isna() & right_text.isna()
            )

        if equal.all():
            merged = merged.drop(columns=[right_column])
            removed_columns.append(right_column)
        else:
            conflicting_columns.append(right_column)

    return merged, removed_columns, conflicting_columns

def integrate_uploaded_datasets(datasets):
    """
    Integrate compatible uploaded datasets.

    Starts with the largest dataset and adds datasets when a safe,
    sufficiently matched relationship is available.
    """
    if not datasets:
        raise ValueError("No valid datasets were supplied.")

    relationships = detect_all_relationships(datasets)

    # Start with the largest dataset to reduce the chance of losing records.
    ordered_names = sorted(
        datasets,
        key=lambda name: len(datasets[name]),
        reverse=True
    )

    base_name = ordered_names[0]
    integrated = datasets[base_name].copy()
    integrated_sources = [base_name]
    pending = ordered_names[1:]
    report = []

    while pending:
        best_match = None

        for right_name in pending:
            candidates = inspect_relationship(
                integrated,
                datasets[right_name],
                "Integrated Dataset",
                right_name
            )

            safe_candidates = [
                item for item in candidates if item["_safe"]
            ]

            if safe_candidates:
                candidate = safe_candidates[0]

                if best_match is None or candidate["_score"] > best_match["_score"]:
                    best_match = candidate
                    best_match["right_name"] = right_name

        if best_match is None:
            break

        right_name = best_match["right_name"]
        left_key = best_match["Left Key"]
        right_key = best_match["Right Key"]

        left_unique = normalize_key(integrated[left_key]).dropna().is_unique
        right_unique = normalize_key(datasets[right_name][right_key]).dropna().is_unique

        if left_unique and right_unique:
            validation = "one_to_one"
        elif right_unique:
            validation = "many_to_one"
        else:
            validation = "one_to_many"

        before_rows = len(integrated)
        right_df = datasets[right_name].copy()

        # Use temporary normalized keys to support different source dtypes.
        left_temp = "__integration_key_left"
        right_temp = "__integration_key_right"

        while left_temp in integrated.columns or right_temp in integrated.columns:
            left_temp += "_"
            right_temp += "_"

        left_work = integrated.copy()
        right_work = right_df.copy()

        left_work[left_temp] = normalize_key(left_work[left_key])
        right_work[right_temp] = normalize_key(right_work[right_key])

        # Remove the duplicate original join key from the right dataset.
        right_work = right_work.drop(columns=[right_key])

        # Prevent null keys from matching each other.
        right_work = right_work[right_work[right_temp].notna()]

        try:
            right_suffix = f"_{len(integrated_sources) + 1}"

            left_columns = integrated.columns.tolist()
            right_columns = right_df.columns.tolist()

            merged = pd.merge(
               left_work,
               right_work,
               left_on=left_temp,
               right_on=right_temp,
               how="left",
               validate=validation,
               suffixes=("", right_suffix)
         )

        # Identify rows that actually matched.
            matched_mask = merged[right_temp].notna()

        # Remove redundant overlapping columns.
            merged, removed_columns, conflicting_columns = (
                remove_redundant_columns(
                   merged,
                   left_columns,
                   right_columns,
                   right_suffix,
                   matched_mask
            )
        )
        except pd.errors.MergeError as error:
            report.append({
                "Dataset": right_name,
                "Join Key": left_key,
                "Relationship": best_match["Relationship"],
                "Status": f"Skipped: validation failed ({error})",
                "Rows Before": before_rows,
                "Rows After": before_rows,
                "Matched Rows": 0,
                "Unmatched Rows": 0,
            })
            pending.remove(right_name)
            continue

        left_temp_col = left_temp
        right_temp_col = right_temp

        merged = merged.drop(
            columns=[left_temp_col, right_temp_col],
            errors="ignore"
        )

        # Count matching left-side records efficiently.
        right_key_set = set(
             normalize_key(datasets[right_name][right_key]).dropna()
        )

        left_key_values = normalize_key(integrated[left_key])

        matched_rows = int(
        left_key_values.isin(right_key_set).sum()
        )

        integrated = merged
        integrated_sources.append(right_name)
        pending.remove(right_name)

        report.append({
            "Dataset": right_name,
            "Join Key": f"{left_key} = {right_key}",
            "Relationship": best_match["Relationship"],
            "Status": "Integrated",
            "Rows Before": before_rows,
            "Rows After": len(integrated),
            "Matched Rows": matched_rows,
            "Unmatched Rows": max(before_rows - matched_rows, 0),
            "Duplicate Columns Removed": ", ".join(removed_columns) or "None",
            "Conflicting Columns Retained": ", ".join(conflicting_columns) or "None",
        })


    # Record datasets that could not be safely integrated.
    for name in pending:
        report.append({
            "Dataset": name,
            "Join Key": "Not found",
            "Relationship": "Unknown",
            "Status": "Not integrated: no safe relationship found",
            "Rows Before": len(integrated),
            "Rows After": len(integrated),
            "Matched Rows": 0,
            "Unmatched Rows": 0,
        })

    return integrated, pd.DataFrame(report), pd.DataFrame([
        {key: value for key, value in item.items() if not key.startswith("_")}
        for item in relationships
    ])