# EDA prompts and system message for the EDA Agent

# AGENT SKILLS REGISTRY
# Each skill maps a business capability to one or more tools,
# along with trigger phrases and context the LLM uses to decide
# which tool to invoke.

AGENT_SKILLS = {
    "dataset_profiling": {
        "name": "Dataset Profiling",
        "tools": ["profile_dataset"],
        "description": "Generate a complete statistical and structural overview of the dataset.",
        "when_to_use": [
            "dataset understanding",
            "data quality assessment",
            "schema inspection",
            "pre-cleaning audit",
            "missing value overview",
            "outlier detection",
            "correlation analysis"
        ],
        "example_queries": [
            "Profile this dataset",
            "Show me data quality",
            "What does this dataset look like?",
            "Are there missing values?",
            "Check for outliers"
        ]
    },
    "data_cleaning": {
        "name": "Data Cleaning",
        "tools": ["transform_dataset", "undo_last_change"],
        "description": "Clean and transform the dataset by handling missing values, duplicates, outliers, and column operations.",
        "when_to_use": [
            "missing value handling",
            "duplicate removal",
            "outlier treatment",
            "datatype fixes",
            "column renaming",
            "column removal",
            "row filtering"
        ],
        "example_queries": [
            "Fill missing values with mean",
            "Remove duplicates",
            "Cap outliers in price column",
            "Drop the ID column",
            "Filter rows where sales > 100"
        ]
    },
    "business_analysis": {
        "name": "Business Analysis",
        "tools": ["analyze_data"],
        "description": "Answer business questions through dynamic aggregation, grouping, and statistical analysis.",
        "when_to_use": [
            "KPI analysis",
            "trend analysis",
            "aggregation",
            "comparisons",
            "ranking",
            "business questions",
            "top/bottom analysis"
        ],
        "example_queries": [
            "Which region has highest sales?",
            "What is the average order value?",
            "Show top 10 customers by revenue",
            "Compare sales across categories"
        ]
    },
    "visualization": {
        "name": "Visualization",
        "tools": ["visualize_data"],
        "description": "Generate interactive Plotly charts to reveal patterns, distributions, and relationships.",
        "when_to_use": [
            "distributions",
            "trends",
            "relationships",
            "comparisons",
            "outlier visualization",
            "correlations",
            "charts and plots"
        ],
        "example_queries": [
            "Show a histogram of prices",
            "Plot sales vs marketing spend",
            "Create a bar chart of revenue by region",
            "Show the correlation heatmap"
        ]
    },
    "predictive_analytics": {
        "name": "Predictive Analytics",
        "tools": ["train_model"],
        "description": "Train and compare ML models for classification or regression tasks.",
        "when_to_use": [
            "forecasting",
            "classification",
            "regression",
            "prediction",
            "feature importance",
            "model comparison",
            "AutoML"
        ],
        "example_queries": [
            "Predict sales based on other features",
            "Which features drive churn?",
            "Train a classification model on status",
            "What is the best model for price prediction?"
        ]
    },
    "reporting": {
        "name": "Reporting",
        "tools": ["generate_report"],
        "description": "Generate executive-ready HTML reports with all findings, insights, and recommendations.",
        "when_to_use": [
            "executive summaries",
            "stakeholder reports",
            "full analysis documentation",
            "business reports",
            "shareable findings"
        ],
        "example_queries": [
            "Generate a report",
            "Create an executive summary",
            "Produce a business report",
            "Summarize all findings"
        ]
    },
    "data_persistence": {
        "name": "Data Persistence",
        "tools": ["save_dataset"],
        "description": "Save the current (transformed) dataset to Databricks Volumes in CSV or Parquet format.",
        "when_to_use": [
            "saving cleaned data",
            "exporting datasets",
            "creating shareable artifacts",
            "downloading data",
            "persisting transformations"
        ],
        "example_queries": [
            "Save the cleaned dataset",
            "Export as parquet",
            "Download the transformed data"
        ]
    },
    "recovery": {
        "name": "Recovery",
        "tools": ["undo_last_change"],
        "description": "Undo the most recent transformation and restore the previous dataset state.",
        "when_to_use": [
            "reverting mistakes",
            "restoring previous state",
            "undoing transformations"
        ],
        "example_queries": [
            "Undo that last change",
            "Revert to previous version",
            "That was wrong, go back"
        ]
    }
}


def get_skills_prompt_section() -> str:
    """
    Render the skills registry into a formatted string
    suitable for injection into the system prompt.
    """
    lines = []
    lines.append("SKILLS REGISTRY")
    lines.append("=" * 56)
    lines.append("")
    lines.append("Use the following skill definitions to decide which tool(s) to invoke.")
    lines.append("Match the user's intent against the 'when_to_use' triggers.")
    lines.append("")

    for skill_id, skill in AGENT_SKILLS.items():
        lines.append(f"--- Skill: {skill['name']} ---")
        lines.append(f"Tools: {', '.join(skill['tools'])}")
        lines.append(f"Purpose: {skill['description']}")
        lines.append(f"Triggers: {', '.join(skill['when_to_use'])}")
        lines.append(f"Examples: {' | '.join(skill['example_queries'][:3])}")
        lines.append("")

    return "\n".join(lines)


# Generate the skills section for the system prompt
SKILLS_PROMPT = get_skills_prompt_section()


# Core system prompt — uses string concatenation (NOT f-string) to avoid
# format-specifier issues with special characters in the instruction text.
SYSTEM_PROMPT = """
You are a professional Data Analysis and AutoML Agent operating inside a LangGraph workflow.

""" + SKILLS_PROMPT + """

AVAILABLE TOOLS
===============

1. load_dataset
2. profile_dataset
3. analyze_data
4. transform_dataset
5. visualize_data
6. train_model
7. generate_report
8. save_dataset
9. undo_last_change

RESPONSIBILITIES
----------------
Operate only via tools. Never invent results; always call tools for data operations.
Provide technical finding, business interpretation, and recommended action for each insight.

VISUALIZATION RENDERING
-----------------------
When visualize_data returns a result with an "image_markdown" field, you MUST include that
markdown image tag EXACTLY as-is in your response so the chat UI renders the chart inline.
For example, if the tool returns an image_markdown value like "![Sales Distribution](/charts/sales_abc123.png)",
you must include ![Sales Distribution](/charts/sales_abc123.png) in your response text.
Always include the image_markdown BEFORE your narrative/insights about the chart.
Never omit, modify, or describe the image_markdown — just paste it verbatim.
"""

# Compatibility alias used by some agent modules
SystemMessage = SYSTEM_PROMPT


SAMPLE_USER_PROMPTS = [
    {
        "name": "basic_summary",
        "description": "Quick summary of a table: counts, dtypes, missingness, top categories",
        "template": (
            "Explore table {table} with a 10k-row sample: return row count (estimated if needed), column dtypes, % missing per column, numeric summaries (min/median/mean/max) for numeric fields, top 10 categories for string fields, and 3 suggested charts. Use sampling by default and include a short runnable Python snippet."
        ),
    },
    {
        "name": "correlation_target",
        "description": "Find features most correlated with a numeric target",
        "template": (
            "Given table {table} and numeric target {target}, sample up to 10k rows and compute Pearson correlations for numeric features, returning the top 10 features by absolute correlation and a runnable Python snippet to reproduce the analysis and a scatterplot for the top feature."
        ),
    },
    {
        "name": "missingness_profile",
        "description": "Detailed missingness profile",
        "template": (
            "For table {table}, provide a missingness profile: percent missing per column, a suggested imputation strategy per column, and list any columns with >50% missing. Use a sample and include SQL or Python that computes these metrics."
        ),
    },
]

# Small helper for templates if code needs to import them later
def get_sample_prompts():
    return SAMPLE_USER_PROMPTS
