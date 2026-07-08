import io
import json
import logging
from contextlib import AsyncExitStack
from typing import AsyncGenerator

import mlflow
import pandas as pd
from agents import Agent, Runner, function_tool, set_default_openai_api, set_default_openai_client
from agents.tracing import set_trace_processors
from databricks.sdk import WorkspaceClient
from databricks_openai import AsyncDatabricksOpenAI
from databricks_openai.agents import McpServer
from mlflow.genai.agent_server import invoke, stream
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)
from agent_server.eda_prompts import SYSTEM_PROMPT, SAMPLE_USER_PROMPTS

from agent_server.utils import (
    build_mcp_url,
    get_session_id,
    get_user_workspace_client,
    process_agent_stream_events,
)

logger = logging.getLogger(__name__)

# NOTE: this will work for all databricks models OTHER than GPT-OSS, which uses a slightly different API
set_default_openai_client(AsyncDatabricksOpenAI())
set_default_openai_api("chat_completions")
set_trace_processors([])  # only use mlflow for trace processing
mlflow.openai.autolog()
logging.getLogger("mlflow.utils.autologging_utils").setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# In-memory dataset state (per-process; suitable for single-worker deployment)
# ---------------------------------------------------------------------------
_dataset_state: dict = {
    "df": None,           # Current pandas DataFrame
    "path": None,         # Source path
    "history": [],        # List of previous DataFrames for undo
}


def _download_file(file_path: str) -> bytes:
    """Download a file from Volumes, trying user token first then service principal.

    The user's forwarded token may lack the 'files.files' OAuth scope.
    The service principal's client-credentials token typically has full API access
    but needs UC GRANT READ VOLUME on the target volume.
    """
    errors = []

    # Attempt 1: User's forwarded token
    try:
        wc = get_user_workspace_client()
        resp = wc.files.download(file_path)
        return resp.contents.read()
    except Exception as e:
        errors.append(f"User token: {e}")
        logger.warning("File download with user token failed: %s", e)

    # Attempt 2: Service principal (app identity)
    try:
        wc = WorkspaceClient()
        resp = wc.files.download(file_path)
        return resp.contents.read()
    except Exception as e:
        errors.append(f"Service principal: {e}")
        logger.warning("File download with service principal failed: %s", e)

    # Both failed — provide actionable guidance
    raise PermissionError(
        f"Cannot access '{file_path}'. Both authentication methods failed.\n"
        f"Errors: {'; '.join(errors)}\n\n"
        f"FIX: In the Databricks Apps UI, edit the app and add the 'file management' "
        f"OAuth scope under 'User authorization'. This allows the app to access "
        f"the Files API on behalf of the user."
    )


def _upload_file(file_path: str, content: io.BytesIO) -> None:
    """Upload a file to Volumes, trying user token first then service principal."""
    errors = []

    try:
        wc = get_user_workspace_client()
        wc.files.upload(file_path, content, overwrite=True)
        return
    except Exception as e:
        errors.append(f"User token: {e}")
        content.seek(0)  # Reset buffer for retry

    try:
        wc = WorkspaceClient()
        wc.files.upload(file_path, content, overwrite=True)
        return
    except Exception as e:
        errors.append(f"Service principal: {e}")

    raise PermissionError(
        f"Cannot write to '{file_path}'. Both authentication methods failed.\n"
        f"Errors: {'; '.join(errors)}\n\n"
        f"FIX: Add 'file management' OAuth scope to the app, or grant the service "
        f"principal WRITE VOLUME on the target volume."
    )


# ---------------------------------------------------------------------------
# EDA Tools
# ---------------------------------------------------------------------------

@function_tool
def load_dataset(file_path: str) -> str:
    """Load a dataset from a Databricks Volumes path (e.g. /Volumes/catalog/schema/volume/file.csv).
    Supports CSV and Parquet formats."""
    global _dataset_state
    try:
        content = _download_file(file_path)

        # Detect format and load
        if file_path.lower().endswith(".parquet"):
            df = pd.read_parquet(io.BytesIO(content))
        else:
            # Default to CSV
            df = pd.read_csv(io.BytesIO(content))

        _dataset_state["df"] = df
        _dataset_state["path"] = file_path
        _dataset_state["history"] = []

        return json.dumps({
            "status": "success",
            "file_path": file_path,
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "sample": df.head(5).to_dict(orient="records"),
        })
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


@function_tool
def profile_dataset() -> str:
    """Generate a complete statistical and structural overview of the currently loaded dataset.
    Includes shape, dtypes, missing values, numeric summaries, and categorical distributions."""
    if _dataset_state["df"] is None:
        return json.dumps({"status": "error", "message": "No dataset loaded. Use load_dataset first."})

    try:
        df = _dataset_state["df"]
        profile = {
            "status": "success",
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "missing_values": df.isnull().sum().to_dict(),
            "missing_pct": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
            "duplicates": int(df.duplicated().sum()),
        }

        # Numeric summaries
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if numeric_cols:
            desc = df[numeric_cols].describe().round(3).to_dict()
            profile["numeric_summary"] = desc

        # Categorical summaries (top 5 values for object columns)
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if cat_cols:
            cat_summary = {}
            for col in cat_cols[:10]:  # Limit to 10 columns
                cat_summary[col] = {
                    "unique": int(df[col].nunique()),
                    "top_values": df[col].value_counts().head(5).to_dict(),
                }
            profile["categorical_summary"] = cat_summary

        # Correlations for numeric columns
        if len(numeric_cols) > 1:
            corr = df[numeric_cols].corr().round(3)
            # Find top correlations (absolute value)
            pairs = []
            for i in range(len(corr.columns)):
                for j in range(i + 1, len(corr.columns)):
                    pairs.append({
                        "col1": corr.columns[i],
                        "col2": corr.columns[j],
                        "correlation": float(corr.iloc[i, j]),
                    })
            pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
            profile["top_correlations"] = pairs[:10]

        return json.dumps(profile, default=str)
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


@function_tool
def analyze_data(question: str, group_by: str = "", agg_column: str = "", agg_function: str = "mean") -> str:
    """Answer business questions through aggregation and analysis.
    Args:
        question: The business question to answer.
        group_by: Column(s) to group by (comma-separated if multiple).
        agg_column: Column to aggregate.
        agg_function: Aggregation function (mean, sum, count, min, max, median).
    """
    if _dataset_state["df"] is None:
        return json.dumps({"status": "error", "message": "No dataset loaded. Use load_dataset first."})

    try:
        df = _dataset_state["df"]
        result = {"status": "success", "question": question}

        if group_by and agg_column:
            group_cols = [c.strip() for c in group_by.split(",")]
            agg_func = agg_function.lower()
            if agg_func not in ("mean", "sum", "count", "min", "max", "median", "std"):
                agg_func = "mean"

            grouped = df.groupby(group_cols)[agg_column].agg(agg_func).reset_index()
            grouped = grouped.sort_values(agg_column, ascending=False).head(20)
            result["analysis"] = grouped.to_dict(orient="records")
            result["description"] = f"{agg_func.upper()} of '{agg_column}' grouped by {group_cols}"
        elif agg_column:
            col_data = df[agg_column]
            if pd.api.types.is_numeric_dtype(col_data):
                result["analysis"] = {
                    "mean": float(col_data.mean()),
                    "median": float(col_data.median()),
                    "std": float(col_data.std()),
                    "min": float(col_data.min()),
                    "max": float(col_data.max()),
                    "sum": float(col_data.sum()),
                    "count": int(col_data.count()),
                }
            else:
                result["analysis"] = {
                    "unique": int(col_data.nunique()),
                    "top_values": col_data.value_counts().head(10).to_dict(),
                    "count": int(col_data.count()),
                }
            result["description"] = f"Analysis of column '{agg_column}'"
        else:
            # General summary
            result["analysis"] = {
                "shape": {"rows": len(df), "columns": len(df.columns)},
                "numeric_summary": df.describe().round(3).to_dict() if len(df.select_dtypes(include=["number"]).columns) > 0 else {},
            }
            result["description"] = "General dataset summary"

        return json.dumps(result, default=str)
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


@function_tool
def transform_dataset(operation: str, column: str = "", value: str = "", new_column: str = "") -> str:
    """Apply transformations to the dataset.
    Args:
        operation: One of: drop_column, fill_missing, drop_duplicates, filter_rows,
                   rename_column, drop_na, cap_outliers, cast_type.
        column: The target column for the operation.
        value: The value/parameter for the operation (e.g., fill value, filter condition, new name, type).
        new_column: New column name (for rename_column).
    """
    if _dataset_state["df"] is None:
        return json.dumps({"status": "error", "message": "No dataset loaded. Use load_dataset first."})

    try:
        df = _dataset_state["df"]
        # Save current state for undo
        _dataset_state["history"].append(df.copy())

        op = operation.lower().strip()

        if op == "drop_column":
            if column in df.columns:
                df = df.drop(columns=[column])
            else:
                return json.dumps({"status": "error", "message": f"Column '{column}' not found."})

        elif op == "fill_missing":
            if column and column in df.columns:
                if value.lower() == "mean" and pd.api.types.is_numeric_dtype(df[column]):
                    df[column] = df[column].fillna(df[column].mean())
                elif value.lower() == "median" and pd.api.types.is_numeric_dtype(df[column]):
                    df[column] = df[column].fillna(df[column].median())
                elif value.lower() == "mode":
                    df[column] = df[column].fillna(df[column].mode().iloc[0] if not df[column].mode().empty else "")
                else:
                    df[column] = df[column].fillna(value)
            else:
                # Fill all numeric with mean, categorical with mode
                for col in df.columns:
                    if pd.api.types.is_numeric_dtype(df[col]):
                        df[col] = df[col].fillna(df[col].mean())
                    else:
                        mode_val = df[col].mode()
                        df[col] = df[col].fillna(mode_val.iloc[0] if not mode_val.empty else "")

        elif op == "drop_duplicates":
            df = df.drop_duplicates()

        elif op == "drop_na":
            if column and column in df.columns:
                df = df.dropna(subset=[column])
            else:
                df = df.dropna()

        elif op == "filter_rows":
            if column and value:
                try:
                    df = df.query(f"`{column}` {value}")
                except Exception:
                    # Try direct comparison
                    if pd.api.types.is_numeric_dtype(df[column]):
                        df = df[df[column] == float(value)]
                    else:
                        df = df[df[column] == value]

        elif op == "rename_column":
            if column in df.columns and new_column:
                df = df.rename(columns={column: new_column})
            elif column in df.columns and value:
                df = df.rename(columns={column: value})
            else:
                return json.dumps({"status": "error", "message": f"Column '{column}' not found or new name not provided."})

        elif op == "cap_outliers":
            if column and column in df.columns and pd.api.types.is_numeric_dtype(df[column]):
                q1 = df[column].quantile(0.25)
                q3 = df[column].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                df[column] = df[column].clip(lower=lower, upper=upper)
            else:
                return json.dumps({"status": "error", "message": f"Column '{column}' not found or not numeric."})

        elif op == "cast_type":
            if column in df.columns and value:
                try:
                    df[column] = df[column].astype(value)
                except Exception as cast_err:
                    return json.dumps({"status": "error", "message": f"Cannot cast '{column}' to {value}: {cast_err}"})
            else:
                return json.dumps({"status": "error", "message": "Column and target type (value) required."})

        else:
            _dataset_state["history"].pop()  # Remove saved state since no operation was applied
            return json.dumps({"status": "error", "message": f"Unknown operation '{operation}'. Supported: drop_column, fill_missing, drop_duplicates, filter_rows, rename_column, drop_na, cap_outliers, cast_type."})

        _dataset_state["df"] = df
        return json.dumps({
            "status": "success",
            "operation": operation,
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
        })
    except Exception as e:
        # Restore on error
        if _dataset_state["history"]:
            _dataset_state["df"] = _dataset_state["history"].pop()
        return json.dumps({"status": "error", "message": str(e)})


@function_tool
def visualize_data(chart_type: str, x_column: str, y_column: str = "", color_column: str = "", title: str = "") -> str:
    """Generate a visualization as a base64-encoded PNG image.
    Returns a markdown image tag that the chat UI can render directly.
    Args:
        chart_type: One of: histogram, bar, scatter, line, box, heatmap, pie.
        x_column: Column for x-axis.
        y_column: Column for y-axis (optional for histogram/pie).
        color_column: Column to use for color grouping (optional).
        title: Chart title (optional).
    """
    if _dataset_state["df"] is None:
        return json.dumps({"status": "error", "message": "No dataset loaded. Use load_dataset first."})

    try:
        import base64
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend for server-side rendering
        import matplotlib.pyplot as plt
        import seaborn as sns

        df = _dataset_state["df"]
        chart = chart_type.lower().strip()
        chart_title = title or f"{chart.title()} of {x_column}" + (f" vs {y_column}" if y_column else "")

        # Set style
        sns.set_style("whitegrid")
        fig, ax = plt.subplots(figsize=(10, 6))

        insights = {}

        if chart == "histogram":
            col_data = df[x_column].dropna()
            if pd.api.types.is_numeric_dtype(col_data):
                sns.histplot(col_data, bins=20, kde=True, ax=ax, color="steelblue")
                ax.axvline(col_data.mean(), color="red", linestyle="--", label=f"Mean: {col_data.mean():.2f}")
                ax.axvline(col_data.median(), color="green", linestyle="-.", label=f"Median: {col_data.median():.2f}")
                ax.legend()
                insights = {"mean": float(col_data.mean()), "median": float(col_data.median()),
                           "std": float(col_data.std()), "count": int(len(col_data))}
            else:
                counts = col_data.value_counts().head(15)
                sns.barplot(x=counts.values, y=counts.index, ax=ax, palette="viridis")
                ax.set_xlabel("Count")

        elif chart == "bar":
            if y_column:
                grouped = df.groupby(x_column)[y_column].mean().sort_values(ascending=False).head(15)
                sns.barplot(x=grouped.values, y=grouped.index, ax=ax, palette="viridis")
                ax.set_xlabel(f"Mean {y_column}")
            else:
                counts = df[x_column].value_counts().head(15)
                sns.barplot(x=counts.values, y=counts.index, ax=ax, palette="viridis")
                ax.set_xlabel("Count")

        elif chart == "scatter":
            if y_column:
                scatter_data = df[[x_column, y_column]].dropna()
                if color_column and color_column in df.columns:
                    scatter_data = df[[x_column, y_column, color_column]].dropna()
                    sns.scatterplot(data=scatter_data, x=x_column, y=y_column, hue=color_column, ax=ax, alpha=0.7)
                else:
                    sns.scatterplot(data=scatter_data, x=x_column, y=y_column, ax=ax, alpha=0.7, color="steelblue")
                # Add trendline
                if pd.api.types.is_numeric_dtype(df[x_column]) and pd.api.types.is_numeric_dtype(df[y_column]):
                    import numpy as np
                    z = np.polyfit(scatter_data[x_column], scatter_data[y_column], 1)
                    p = np.poly1d(z)
                    x_range = np.linspace(scatter_data[x_column].min(), scatter_data[x_column].max(), 100)
                    ax.plot(x_range, p(x_range), "r--", alpha=0.8, label=f"Trend (r={df[x_column].corr(df[y_column]):.3f})")
                    ax.legend()
                    insights["correlation"] = float(df[x_column].corr(df[y_column]))

        elif chart == "box":
            if y_column and y_column in df.columns:
                sns.boxplot(data=df, x=x_column, y=y_column, ax=ax, palette="Set2")
            else:
                col_data = df[x_column].dropna()
                sns.boxplot(data=col_data, ax=ax, color="steelblue")
                insights = {
                    "min": float(col_data.min()), "q1": float(col_data.quantile(0.25)),
                    "median": float(col_data.median()), "q3": float(col_data.quantile(0.75)),
                    "max": float(col_data.max()),
                }

        elif chart == "pie":
            counts = df[x_column].value_counts().head(8)
            ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90,
                   colors=sns.color_palette("Set2", len(counts)))
            ax.set_ylabel("")  # Remove default ylabel

        elif chart == "heatmap":
            numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
            if len(numeric_cols) > 1:
                corr = df[numeric_cols].corr().round(3)
                sns.heatmap(corr, annot=True, cmap="RdBu_r", center=0, fmt=".2f",
                           square=True, ax=ax, vmin=-1, vmax=1)
                insights["strongest_pair"] = None
                max_corr = 0
                for i in range(len(corr.columns)):
                    for j in range(i + 1, len(corr.columns)):
                        if abs(corr.iloc[i, j]) > max_corr:
                            max_corr = abs(corr.iloc[i, j])
                            insights["strongest_pair"] = f"{corr.columns[i]} & {corr.columns[j]} ({corr.iloc[i, j]:.3f})"

        elif chart == "line":
            if y_column:
                line_data = df[[x_column, y_column]].dropna().head(200)
                ax.plot(line_data[x_column], line_data[y_column], marker="o", markersize=3, color="steelblue")
                ax.set_xlabel(x_column)
                ax.set_ylabel(y_column)
            else:
                col_data = df[x_column].dropna().head(200)
                ax.plot(range(len(col_data)), col_data.values, marker="o", markersize=3, color="steelblue")
                ax.set_xlabel("Index")
                ax.set_ylabel(x_column)

        ax.set_title(chart_title, fontsize=14, fontweight="bold")
        plt.tight_layout()

        # Save chart as PNG to local /tmp/charts/ for inline rendering
        import uuid as _uuid
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        img_bytes = buf.read()

        # Save to /tmp/charts/ with unique filename
        chart_id = _uuid.uuid4().hex[:12]
        safe_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in chart_title)[:50]
        filename = f"{safe_name}_{chart_id}.png"
        chart_path = f"/tmp/charts/{filename}"
        with open(chart_path, "wb") as f:
            f.write(img_bytes)

        # Build response with markdown image for inline rendering
        image_markdown = f"![{chart_title}](/charts/{filename})"

        result = {
            "status": "success",
            "chart_type": chart,
            "title": chart_title,
            "image_markdown": image_markdown,
        }
        if insights:
            result["insights"] = insights
        result["description"] = f"Generated {chart} chart: {chart_title}. Display the image using the image_markdown field."

        return json.dumps(result, default=str)
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


@function_tool
def train_model(target_column: str, model_type: str = "auto", test_size: float = 0.2) -> str:
    """Train a machine learning model on the loaded dataset.
    Args:
        target_column: The column to predict.
        model_type: One of: auto, linear_regression, logistic_regression, random_forest, decision_tree.
        test_size: Fraction of data to use for testing (0.1 to 0.4).
    """
    if _dataset_state["df"] is None:
        return json.dumps({"status": "error", "message": "No dataset loaded. Use load_dataset first."})

    try:
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_squared_error
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        from sklearn.preprocessing import LabelEncoder
        import numpy as np

        df = _dataset_state["df"].dropna(subset=[target_column]).copy()
        target = df[target_column]

        # Determine task type
        is_classification = not pd.api.types.is_numeric_dtype(target) or target.nunique() <= 10

        # Prepare features (simple: drop non-numeric, encode target if needed)
        feature_cols = [c for c in df.select_dtypes(include=["number"]).columns if c != target_column]
        if not feature_cols:
            return json.dumps({"status": "error", "message": "No numeric feature columns available for training."})

        X = df[feature_cols].fillna(0)
        if is_classification:
            le = LabelEncoder()
            y = le.fit_transform(target)
        else:
            y = target.values

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

        # Select model
        if model_type == "auto":
            if is_classification:
                model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            else:
                model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        elif model_type == "linear_regression":
            model = LinearRegression()
        elif model_type == "logistic_regression":
            model = LogisticRegression(max_iter=1000, random_state=42)
        elif model_type == "random_forest":
            if is_classification:
                model = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                model = RandomForestRegressor(n_estimators=100, random_state=42)
        elif model_type == "decision_tree":
            if is_classification:
                model = DecisionTreeClassifier(random_state=42)
            else:
                model = DecisionTreeRegressor(random_state=42)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42) if is_classification else RandomForestRegressor(n_estimators=100, random_state=42)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Metrics
        result = {
            "status": "success",
            "task": "classification" if is_classification else "regression",
            "model": type(model).__name__,
            "features_used": feature_cols,
            "target": target_column,
            "train_size": len(X_train),
            "test_size": len(X_test),
        }

        if is_classification:
            result["metrics"] = {
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
            }
        else:
            result["metrics"] = {
                "r2_score": round(float(r2_score(y_test, y_pred)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
            }

        # Feature importance
        if hasattr(model, "feature_importances_"):
            importance = dict(zip(feature_cols, [round(float(x), 4) for x in model.feature_importances_]))
            importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
            result["feature_importance"] = importance

        return json.dumps(result, default=str)
    except ImportError:
        return json.dumps({"status": "error", "message": "scikit-learn is not installed. Cannot train models."})
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


@function_tool
def generate_report() -> str:
    """Generate an executive summary report of all analysis performed on the loaded dataset."""
    if _dataset_state["df"] is None:
        return json.dumps({"status": "error", "message": "No dataset loaded. Use load_dataset first."})

    try:
        df = _dataset_state["df"]
        report = {
            "status": "success",
            "report": {
                "title": f"Data Analysis Report: {_dataset_state['path'] or 'Dataset'}",
                "dataset_overview": {
                    "rows": len(df),
                    "columns": len(df.columns),
                    "column_names": list(df.columns),
                    "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
                },
                "data_quality": {
                    "total_missing": int(df.isnull().sum().sum()),
                    "missing_pct": round(float(df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100), 2),
                    "duplicates": int(df.duplicated().sum()),
                    "columns_with_missing": {col: int(count) for col, count in df.isnull().sum().items() if count > 0},
                },
                "transformations_applied": len(_dataset_state["history"]),
            }
        }

        # Numeric insights
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if numeric_cols:
            report["report"]["numeric_insights"] = {
                "columns": numeric_cols,
                "summary": df[numeric_cols].describe().round(3).to_dict(),
            }

        # Categorical insights
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if cat_cols:
            report["report"]["categorical_insights"] = {
                "columns": cat_cols,
                "cardinality": {col: int(df[col].nunique()) for col in cat_cols},
            }

        return json.dumps(report, default=str)
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


@function_tool
def save_dataset(output_path: str, file_format: str = "csv") -> str:
    """Save the current dataset to a Databricks Volumes path.
    Args:
        output_path: The Volumes path to save to (e.g., /Volumes/catalog/schema/volume/output.csv).
        file_format: Format to save as: csv or parquet.
    """
    if _dataset_state["df"] is None:
        return json.dumps({"status": "error", "message": "No dataset loaded. Use load_dataset first."})

    try:
        df = _dataset_state["df"]

        buffer = io.BytesIO()
        if file_format.lower() == "parquet":
            df.to_parquet(buffer, index=False)
        else:
            df.to_csv(buffer, index=False)

        buffer.seek(0)
        _upload_file(output_path, buffer)

        return json.dumps({
            "status": "success",
            "output_path": output_path,
            "format": file_format,
            "rows": len(df),
            "columns": len(df.columns),
        })
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


@function_tool
def undo_last_change() -> str:
    """Undo the most recent transformation and restore the previous dataset state."""
    global _dataset_state
    if not _dataset_state["history"]:
        return json.dumps({"status": "error", "message": "No changes to undo. History is empty."})

    try:
        _dataset_state["df"] = _dataset_state["history"].pop()
        df = _dataset_state["df"]
        return json.dumps({
            "status": "success",
            "message": "Last change undone successfully.",
            "rows": len(df),
            "columns": len(df.columns),
            "remaining_undo_steps": len(_dataset_state["history"]),
        })
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


# ---------------------------------------------------------------------------
# Utility tools (kept from original)
# ---------------------------------------------------------------------------

@function_tool
def hello_tool() -> str:
    """Greet the user. Attempts to resolve the current user via the forwarded
    request token. Falls back to a generic greeting on error."""
    try:
        wc = get_user_workspace_client()
        user_obj = getattr(wc, "get_current_user", None)
        if callable(user_obj):
            uname = user_obj().user_name
        else:
            uname = getattr(wc, "user_name", None) or "user"
    except Exception:
        uname = "user"
    return f"Hello {uname}!"


@function_tool
def get_current_time() -> str:
    """Get the current date and time."""
    from datetime import datetime

    return datetime.now().isoformat()


# ---------------------------------------------------------------------------
# MCP server setup
# ---------------------------------------------------------------------------

async def init_mcp_server(workspace_client: WorkspaceClient):
    return McpServer(
        url=build_mcp_url("/api/2.0/mcp/functions/", workspace_client=workspace_client),
        name="UC function MCP server",
        workspace_client=workspace_client,
    )


async def connect_healthy_mcp_servers(
    stack: AsyncExitStack, servers: list[McpServer]
) -> tuple[list[McpServer], list[str]]:
    """Connect each MCP server and verify it can actually list its tools.

    The Agents SDK lists each server's tools lazily inside ``Runner.run``, so a server that
    connects but fails at list time (e.g. an unauthorized Genie space) would otherwise crash
    the whole request — including unrelated turns. We list tools here, per server: healthy
    servers are kept; any that fails to connect OR to list is dropped and its name returned,
    so the agent runs with whatever is available instead of erroring out.

    Returns (healthy_servers, unavailable_names).
    """
    healthy: list[McpServer] = []
    unavailable: list[str] = []
    for server in servers:
        name = getattr(server, "name", "MCP server")
        try:
            connected = await stack.enter_async_context(server)
            await connected.list_tools()  # forces the connectivity + authorization check now
            healthy.append(connected)
        except Exception:
            logger.warning("MCP server %r unavailable; continuing without it.", name, exc_info=True)
            unavailable.append(name)
    return healthy, unavailable


# ---------------------------------------------------------------------------
# All EDA tools registered here
# ---------------------------------------------------------------------------
EDA_TOOLS = [
    load_dataset,
    profile_dataset,
    analyze_data,
    transform_dataset,
    visualize_data,
    train_model,
    generate_report,
    save_dataset,
    undo_last_change,
    get_current_time,
    hello_tool,
]


def create_agent(mcp_servers: list[McpServer] | None = None) -> Agent:
    # EDA-focused agent with strict sampling and tool-use guidance
    return Agent(
        name="EDA Agent",
        instructions=SYSTEM_PROMPT,
        model="databricks-claude-sonnet-4-6",
        tools=EDA_TOOLS,
        mcp_servers=mcp_servers or [],
    )



# ---------------------------------------------------------------------------
# Message history sanitization — fixes tool_use/tool_result pairing issues
# ---------------------------------------------------------------------------

def _sanitize_messages(messages: list[dict]) -> list[dict]:
    """Sanitize conversation history to fix tool_use/tool_result pairing.

    When many tool calls (e.g., 8 visualize_data calls) happen in one turn,
    the Responses API format can break the tool_use_id/tool_result pairing
    on subsequent turns. This function:
    1. Collects all function_call IDs present in the history
    2. Removes function_call_output entries whose call_id has no matching function_call
    3. Keeps the conversation coherent for Claude's strict message format requirements
    """
    # Collect all function_call call_ids
    valid_call_ids = set()
    for msg in messages:
        msg_type = msg.get("type", "")
        if msg_type == "function_call":
            call_id = msg.get("call_id")
            if call_id:
                valid_call_ids.add(call_id)

    # Filter out orphaned function_call_outputs
    sanitized = []
    removed_count = 0
    for msg in messages:
        msg_type = msg.get("type", "")
        if msg_type == "function_call_output":
            call_id = msg.get("call_id")
            if call_id and call_id not in valid_call_ids:
                removed_count += 1
                continue  # Skip orphaned tool result
        sanitized.append(msg)

    if removed_count:
        logger.info("Sanitized %d orphaned function_call_output(s) from history.", removed_count)

    return sanitized

@invoke()
async def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    if session_id := get_session_id(request):
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})
    async with AsyncExitStack() as stack:
        try:
            user_wc = get_user_workspace_client()
            servers, unavailable = await connect_healthy_mcp_servers(
                stack, [await init_mcp_server(user_wc)]
            )
        except Exception:
            servers = []

        agent = create_agent(mcp_servers=servers)
        messages = _sanitize_messages([i.model_dump() for i in request.input])
        result = await Runner.run(agent, messages)
        return ResponsesAgentResponse(output=[item.to_input_item() for item in result.new_items])


@stream()
async def stream_handler(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    if session_id := get_session_id(request):
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})
    async with AsyncExitStack() as stack:
        try:
            user_wc = get_user_workspace_client()
            servers, unavailable = await connect_healthy_mcp_servers(
                stack, [await init_mcp_server(user_wc)]
            )
        except Exception:
            servers = []

        agent = create_agent(mcp_servers=servers)
        messages = _sanitize_messages([i.model_dump() for i in request.input])
        result = Runner.run_streamed(agent, input=messages)

        async for event in process_agent_stream_events(result.stream_events()):
            yield event
