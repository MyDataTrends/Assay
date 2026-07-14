"""Golden query set for the planner eval harness.

Each entry is labelled with what a reasonable user would EXPECT to
happen — not with what the system currently does. When the two
disagree, that is a finding, not a harness bug. A few entries are
deliberate "probes" for known-ambiguous phrasings; they document gaps
we want to close.

Datasets referenced here are the ones tracked in datasets/, so the
harness works on a fresh clone with no downloads.
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass(frozen=True)
class GoldenQuery:
    id: str
    query: str
    dataset: str                      # filename under datasets/
    expected_intent: str              # Intent enum value
    expected_tool: Optional[str] = None   # must appear in the plan, if set
    checks: Tuple[str, ...] = field(default_factory=tuple)
    requires_network: bool = False    # skipped unless --network
    notes: str = ""


SAMPLE_SALES = "sample_sales_data.csv"
TRANSACTIONS = "transactions.csv"
OIL = "oil.csv"
TELCO = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


GOLDEN_QUERIES = [
    # ---- Describe -----------------------------------------------------
    GoldenQuery("ss_describe_1", "Describe the dataset", SAMPLE_SALES,
                "describe_data", expected_tool="data_profiler"),
    GoldenQuery("ss_describe_2", "Give me an overview of the data", SAMPLE_SALES,
                "describe_data"),
    GoldenQuery("tx_describe", "Describe the transactions data", TRANSACTIONS,
                "describe_data"),
    GoldenQuery("tc_describe_missing", "Which columns have missing values?", TELCO,
                "describe_data",
                notes="Probe: 'missing' keyword may misroute to TRANSFORM."),

    # ---- Filter -------------------------------------------------------
    GoldenQuery("ss_filter_num_gt", "Filter rows where Sales greater than 5000", SAMPLE_SALES,
                "filter", expected_tool="filter_rows", checks=("filter_reduces_rows",)),
    GoldenQuery("ss_filter_symbolic", "Show rows where Units_Sold > 50", SAMPLE_SALES,
                "filter", expected_tool="filter_rows", checks=("filter_reduces_rows",)),
    GoldenQuery("ss_filter_lt", "Keep only rows where Profit less than 100", SAMPLE_SALES,
                "filter", expected_tool="filter_rows", checks=("filter_reduces_rows",)),
    GoldenQuery("ss_filter_str", "Filter rows where Region contains North", SAMPLE_SALES,
                "filter", expected_tool="filter_rows",
                notes="Probe: string-valued filter; value inference is numeric-biased."),
    GoldenQuery("tx_filter", "Filter rows where transactions greater than 2000", TRANSACTIONS,
                "filter", expected_tool="filter_rows", checks=("filter_reduces_rows",)),
    GoldenQuery("tc_filter", "Filter rows where tenure greater than 24", TELCO,
                "filter", expected_tool="filter_rows", checks=("filter_reduces_rows",)),

    # ---- Visualize ----------------------------------------------------
    GoldenQuery("ss_viz_line", "Plot Sales over time", SAMPLE_SALES,
                "visualize", expected_tool="chart_generator"),
    GoldenQuery("ss_viz_bar", "Show me a bar chart of Sales by Region", SAMPLE_SALES,
                "visualize", expected_tool="chart_generator"),
    GoldenQuery("ss_viz_hist", "Create a histogram of Customer_Age", SAMPLE_SALES,
                "visualize", expected_tool="chart_generator"),
    GoldenQuery("tx_viz", "Plot transactions over time", TRANSACTIONS,
                "visualize", expected_tool="chart_generator"),
    GoldenQuery("oil_viz", "Show a line chart of dcoilwtico over time", OIL,
                "visualize", expected_tool="chart_generator"),
    GoldenQuery("tc_viz", "Show a histogram of MonthlyCharges", TELCO,
                "visualize", expected_tool="chart_generator"),

    # ---- Aggregate ----------------------------------------------------
    GoldenQuery("ss_agg_avg", "Average Sales by Region", SAMPLE_SALES,
                "aggregate", expected_tool="group_by"),
    GoldenQuery("ss_agg_sum", "Total Profit by Product", SAMPLE_SALES,
                "aggregate", expected_tool="group_by"),
    GoldenQuery("ss_agg_group", "Group by Region and sum Units_Sold", SAMPLE_SALES,
                "aggregate", expected_tool="group_by"),
    GoldenQuery("tx_agg", "Average transactions by store_nbr", TRANSACTIONS,
                "aggregate", expected_tool="group_by"),
    GoldenQuery("tc_agg", "Average MonthlyCharges by Contract", TELCO,
                "aggregate", expected_tool="group_by"),

    # ---- Transform ----------------------------------------------------
    GoldenQuery("ss_transform_fill", "Fill missing values in the data", SAMPLE_SALES,
                "transform"),
    GoldenQuery("oil_fill", "Fill missing values in dcoilwtico", OIL,
                "transform"),
    GoldenQuery("ss_transform_sort", "Sort the data by Sales descending", SAMPLE_SALES,
                "transform",
                notes="Probe: no intent pattern covers 'sort' despite sort_data tool."),

    # ---- Enrich (network) ----------------------------------------------
    GoldenQuery("nw_gdp", "Fetch data for US GDP", SAMPLE_SALES,
                "enrich_data", expected_tool="api_fetch", requires_network=True),
    GoldenQuery("nw_unemp", "Download US unemployment data", SAMPLE_SALES,
                "enrich_data", expected_tool="api_fetch", requires_network=True),
]
