"""Pillar 2 Notebooks: Modern DuckDB Analytical SQL, Recursive Hierarchies/CPM, and Pharmacovigilance."""

from __future__ import annotations

from _nb_helpers import bootstrap_cell, build_notebook, code, exercise_cells, header_cell, md
from nbformat import NotebookNode


def nb_03_modern_sql_windows_and_null_traps() -> tuple[str, NotebookNode]:
    rel_path = "notebooks/02_analytical_sql/01_modern_sql_windows_and_null_traps.ipynb"
    cells: list[NotebookNode] = [
        header_cell(
            title="2.1 Modern Analytical SQL: 3-Valued NULL Traps, Windows & EXPLAIN ANALYZE",
            pillar="Pillar 2 — Analytical SQL & Optimization",
            rel_path=rel_path,
            legacy_origin="sql/taxi/ & sql/food-intake/ (legacy BeakerX H2 1.4.197)",
            read_time="40 min",
            web_tab="algebra",
            summary=(
                "Upgrade from 2018 H2 `SELECT/GROUP BY` to **DuckDB 2.0 vectorized analytical SQL**. "
                "Master SQL's treacherous **3-Valued Logic (`TRUE / FALSE / UNKNOWN`)**, Window Functions "
                "(`DENSE_RANK`, `LAG`/`LEAD` turnaround intervals, rolling frames), `GROUPING SETS` / `PIVOT`, "
                "and diagnosing real physical execution operators via `EXPLAIN ANALYZE`."
            ),
        ),
        bootstrap_cell(),
        md(
            r"""
## Layer 1 — The Deadliest Bug in Production SQL: Three-Valued Logic (`NOT IN` vs. `NOT EXISTS`)

Every SQL engineer eventually gets burned by `NULL`. Unlike Python booleans, SQL uses **Kleene 3-Valued Logic** (`TRUE`, `FALSE`, `UNKNOWN`):

| Expression | Result |
| :--- | :---: |
| `5 = NULL` | `UNKNOWN` |
| `5 <> NULL` | `UNKNOWN` |
| `TRUE AND UNKNOWN` | `UNKNOWN` |
| `FALSE AND UNKNOWN` | `FALSE` |
| `NOT UNKNOWN` | `UNKNOWN` |

**Why `NOT IN (subquery)` silently returns ZERO rows:**
`x NOT IN (a, b, NULL)` expands to `x <> a AND x <> b AND x <> NULL`. Because `x <> NULL` is `UNKNOWN`, the entire `AND` expression can **never** evaluate to `TRUE` — `WHERE` drops *every single row* with no error and no warning!
In our `corrida` table, `motorista_indicado` contains `NULL`s whenever a ride was not referred. Watch `NOT IN` silently fail while `NOT EXISTS` returns the exact answer!
"""
        ),
        code(
            """
from lab2learn import datasets, grading, sql_lab

con = datasets.connect_mobility_duckdb()

# 1. Demonstrate the NOT IN + NULL trap on `corrida.motorista_indicado`
trap_sql = '''
SELECT cli_id, nome FROM cliente
WHERE cli_id NOT IN (SELECT motorista_indicado FROM corrida)
'''
safe_sql = '''
SELECT c.cli_id, c.nome FROM cliente c
WHERE NOT EXISTS (
    SELECT 1 FROM corrida r WHERE r.motorista_indicado = c.cli_id
)
ORDER BY c.cli_id
'''
df_trap = sql_lab.query_pl(con, trap_sql)
df_safe = sql_lab.query_pl(con, safe_sql)
print(f"BUGGY `NOT IN` rows returned:   {len(df_trap)} (silently empty due to NULL!)")
print(f"SAFE  `NOT EXISTS` rows returned: {len(df_safe)}")
print(df_safe.head(5))
"""
        ),
        md(
            """
## Layer 2 — Window Functions, Rolling Frames & `EXPLAIN ANALYZE`

Whereas `GROUP BY` collapses rows into one summary tuple per group, **Window Functions** (`OVER (PARTITION BY ... ORDER BY ... ROWS BETWEEN ...)`) preserve row granularity while computing:
- **Ranking:** `ROW_NUMBER()`, `RANK()`, `DENSE_RANK()` (top-$k$ per group without self-joins!)
- **Inter-row deltas:** `LAG(ts)` / `LEAD(ts)` for ride-to-ride turnaround gaps & cohort retention
- **Running & Rolling frames:** `SUM(valor_brl) OVER (PARTITION BY cli_id ORDER BY data_pedido ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)`
- **Multi-dimensional rollups:** `GROUPING SETS`, `ROLLUP`, `CUBE`, and DuckDB `PIVOT`.
"""
        ),
        code(
            """
# Window analytics: inter-ride days gap & cumulative spend per client
win_sql = '''
SELECT
    c.nome,
    c.segmento,
    r.data_pedido,
    r.valor_brl,
    DATEDIFF('day', LAG(r.data_pedido) OVER (PARTITION BY r.cli_id ORDER BY r.data_pedido), r.data_pedido) AS days_since_prev,
    ROUND(SUM(r.valor_brl) OVER (
        PARTITION BY r.cli_id ORDER BY r.data_pedido
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ), 2) AS cumulative_brl
FROM corrida r
JOIN cliente c ON c.cli_id = r.cli_id
ORDER BY c.nome, r.data_pedido
'''
win_df = sql_lab.query_pl(con, win_sql)
print(win_df.head(10))

# Inspect DuckDB physical execution operators via EXPLAIN ANALYZE
ops = sql_lab.explain_operators(con, win_sql, analyze=True)
print("\\nDuckDB Physical Execution Operators:", ops)

# Visualize cumulative spend curves for top 4 active clients
import polars as pl

top_clients = (
    win_df.group_by("nome").agg(pl.col("valor_brl").sum().alias("tot"))
    .sort("tot", descending=True).head(4)["nome"].to_list()
)
fig, ax = plt.subplots(figsize=(8.2, 3.8))
for cname in top_clients:
    sub = win_df.filter(win_df["nome"] == cname)
    ax.plot(range(1, len(sub) + 1), sub["cumulative_brl"].to_list(), marker="o", linewidth=2, label=cname)
ax.set_xlabel("Ride Sequence # (per Client)")
ax.set_ylabel("Cumulative Spend (BRL)")
ax.set_title("Client Spend Trajectories via SQL Window Frames")
ax.legend()
plt.tight_layout()
plt.show()
"""
        ),
        md("---\n## Progressive Self-Graded Challenges"),
        *exercise_cells(
            tier="Tier 1 (Warm-Up)",
            title="Top-1 Highest-Fare Ride per Customer Segment with `QUALIFY` & `DENSE_RANK`",
            prompt_md=(
                "Using DuckDB's modern `QUALIFY` clause (or a CTE with `DENSE_RANK()`), return the single highest-fare "
                "ride `(segmento, nome, placa, valor_brl)` for each customer segment (`empresa` and `particular`)."
            ),
            solution_code="""
ex1_sql = '''
SELECT c.segmento, c.nome, r.placa, r.valor_brl
FROM corrida r
JOIN cliente c ON c.cli_id = r.cli_id
QUALIFY DENSE_RANK() OVER (PARTITION BY c.segmento ORDER BY r.valor_brl DESC) = 1
ORDER BY c.segmento
'''
ex1_df = sql_lab.query_pl(con, ex1_sql)
print(ex1_df)
grading.check_set(
    "2.1-T1",
    list(ex1_df.iter_rows()),
    [("empresa", "Orbit Mobility", "QWE4567", 156.0), ("particular", "Quincas", "QWE4567", 108.5)],
)
""",
            walkthrough_md=(
                "`QUALIFY` filters window function results directly without wrapping the query in an outer subquery. "
                "Using `DENSE_RANK()` instead of `ROW_NUMBER()` ensures ties for 1st place are never silently dropped."
            ),
        ),
        *exercise_cells(
            tier="Tier 2 (Applied Engineering)",
            title="NULL-Safe Rating Coverage & Multi-Level `GROUPING SETS` Revenue Cube",
            prompt_md=(
                "Write a single SQL query using `GROUPING SETS ((c.segmento, t.combustivel), (c.segmento), ())` that reports:\n"
                "- `segmento` (COALESCE to `'ALL'` for grand total),\n"
                "- `combustivel` (COALESCE to `'ALL'` for subtotals),\n"
                "- `rides` (`COUNT(*)`),\n"
                "- `rated_rides` (`COUNT(r.avaliacao)` — notice how `COUNT(col)` excludes `NULL`s unlike `COUNT(*)`!),\n"
                "- `revenue_brl` (`ROUND(SUM(r.valor_brl), 2)`)."
            ),
            solution_code="""
ex2_sql = '''
SELECT
    COALESCE(c.segmento, 'ALL') AS segmento,
    COALESCE(t.combustivel, 'ALL') AS combustivel,
    COUNT(*) AS rides,
    COUNT(r.avaliacao) AS rated_rides,
    ROUND(SUM(r.valor_brl), 2) AS revenue_brl
FROM corrida r
JOIN cliente c ON c.cli_id = r.cli_id
JOIN taxi t ON t.placa = r.placa
GROUP BY GROUPING SETS ((c.segmento, t.combustivel), (c.segmento), ())
ORDER BY segmento, combustivel
'''
ex2_df = sql_lab.query_pl(con, ex2_sql)
print(ex2_df)
grand = ex2_df.filter((ex2_df["segmento"] == "ALL") & (ex2_df["combustivel"] == "ALL")).row(0, named=True)
grading.check_scalar("2.1-T2a", grand["rides"], 28)
grading.check_scalar("2.1-T2b", grand["rated_rides"], 25)
grading.check_scalar("2.1-T2c", grand["revenue_brl"], 1922.4, atol=0.1)
""",
            walkthrough_md=(
                "Notice the critical distinction between `COUNT(*)` (28 rides) and `COUNT(r.avaliacao)` (25 rated rides): "
                "three rides have `NULL` ratings. `AVG(r.avaliacao)` divides by 25, not 28 — blindly doing `SUM/COUNT(*)` "
                "would artificially depress driver ratings!"
            ),
        ),
        *exercise_cells(
            tier="Tier 3 (Boss Challenge)",
            title="USDA Nutrition Multi-Ingredient Crop-Group Share Analysis (`data/nutrition/`)",
            prompt_md=(
                "Connect to the curated USDA WWEIA/FCID Nutrition database (`datasets.connect_nutrition_duckdb()`). "
                "Using `recipes_cropped` and `food_descriptions`, compute the **top 5 recipes by total ingredient weight (`Commodity_Weight`)** "
                "along with each recipe's **number of distinct commodities** and its **percentage share of the top-5 combined weight** "
                "using a window `SUM(...) OVER ()`."
            ),
            solution_code="""
nut_con = datasets.connect_nutrition_duckdb()
ex3_sql = '''
WITH recipe_totals AS (
    SELECT
        r.Food_Code,
        COALESCE(f.Food_Desc, CAST(r.Food_Code AS VARCHAR)) AS food_desc,
        COUNT(DISTINCT r.FCID_Code) AS n_commodities,
        ROUND(SUM(r.Commodity_Weight), 2) AS total_weight
    FROM recipes_cropped r
    LEFT JOIN food_descriptions f ON r.Food_Code = f.Food_Code
    GROUP BY r.Food_Code, f.Food_Desc
),
top5 AS (
    SELECT * FROM recipe_totals ORDER BY total_weight DESC LIMIT 5
)
SELECT
    Food_Code,
    food_desc,
    n_commodities,
    total_weight,
    ROUND(100.0 * total_weight / SUM(total_weight) OVER (), 2) AS share_pct
FROM top5
ORDER BY total_weight DESC
'''
ex3_df = sql_lab.query_pl(nut_con, ex3_sql)
print(ex3_df)
grading.check_scalar("2.1-T3a", len(ex3_df), 5)
grading.check_scalar("2.1-T3b", float(ex3_df["share_pct"].sum()), 100.0, atol=0.1)
""",
            walkthrough_md=(
                "Combining a pre-aggregated CTE (`recipe_totals`) with a grand-total window `SUM(total_weight) OVER ()` "
                "computes exact percentage shares in a single pipeline scan without self-joining the aggregated table."
            ),
        ),
    ]
    return rel_path, build_notebook(cells)


def nb_04_recursive_hierarchies_and_cpm() -> tuple[str, NotebookNode]:
    rel_path = "notebooks/02_analytical_sql/02_recursive_hierarchies_and_dag_scheduling.ipynb"
    cells: list[NotebookNode] = [
        header_cell(
            title="2.2 Recursive SQL: Trees, Cycle-Safe Highway Routing & Critical Path Method (CPM)",
            pillar="Pillar 2 — Analytical SQL & Optimization",
            rel_path=rel_path,
            legacy_origin="sql/lab05-hierarquia & data/schedule & sql/estradas",
            read_time="40 min",
            web_tab="graphs",
            summary=(
                "First-order Relational Algebra **cannot express transitive closure** (Aho & Ullman, 1979). "
                "Master SQL:1999 / DuckDB **`WITH RECURSIVE` fixpoint semantics** across three real structures: "
                "(1) arbitrary-depth taxonomy rollups (`Bookmarks`), (2) **cycle-safe shortest & cheapest highway routing** "
                "over cyclic roads (`Estradas`), and (3) full **Critical Path Method (CPM)** forward/backward slack "
                "calculation over a project DAG (`Schedule`)."
            ),
        ),
        bootstrap_cell(),
        md(
            r"""
## Layer 1 — Why Fixed Self-Joins Fail & How `WITH RECURSIVE` Computes Fixpoints

In the legacy `sql/lab05-hierarquia` lab, students were forced to hardcode 2-level self-joins (`t1 JOIN t2 ON t1.superior = t2.categoria`) — which instantly breaks the moment a taxonomy grows to depth 4!
A recursive CTE evaluates the **least fixpoint** $T^* = \bigcup_{k=0}^{\infty} T_k$:
1. **Anchor term ($T_0$):** Selects root nodes (e.g., `WHERE superior IS NULL`).
2. **Recursive term ($T_{k+1}$):** Joins the *working table* $T_k$ with the edge relation until $T_{k+1} = \emptyset$.
3. **Cycle guard (mandatory on general graphs!):** On cyclic graphs like `estrada` (`CPS -> JND -> CPS`), omitting a visited-path guard (`NOT list_contains(visited, next_node)`) causes an **infinite loop**!
"""
        ),
        code(
            """
from lab2learn import datasets, grading, sql_lab

con = datasets.connect_mobility_duckdb()

# 1. Arbitrary-depth Taxonomy Tree Rollup (Materialized Path + Descendant Access Sum)
tax_sql = '''
WITH RECURSIVE tree AS (
    SELECT categoria, superior, 0 AS depth, categoria AS path
    FROM taxonomia
    WHERE superior IS NULL
    UNION ALL
    SELECT t.categoria, t.superior, tr.depth + 1, tr.path || ' > ' || t.categoria
    FROM taxonomia t
    JOIN tree tr ON t.superior = tr.categoria
),
ancestry AS (
    SELECT categoria AS ancestor, categoria AS descendant FROM taxonomia
    UNION ALL
    SELECT a.ancestor, t.categoria
    FROM ancestry a
    JOIN taxonomia t ON t.superior = a.descendant
)
SELECT
    tr.depth,
    tr.path,
    COALESCE(SUM(m.acessos), 0) AS subtree_acessos,
    COUNT(m.titulo) AS subtree_bookmarks
FROM tree tr
LEFT JOIN ancestry a ON a.ancestor = tr.categoria
LEFT JOIN marcadores m ON m.categoria = a.descendant
GROUP BY tr.depth, tr.path
ORDER BY tr.depth, subtree_acessos DESC
'''
tax_df = sql_lab.query_pl(con, tax_sql)
print("Full Recursive Taxonomy Subtree Rollup (depth 0..3):")
print(tax_df)
"""
        ),
        md(
            r"""
## Layer 2 — Cycle-Safe Multi-Hop Highway Routing & Critical Path Method (CPM)

Now let's push `WITH RECURSIVE` to two classic operations-research problems:
1. **Pareto-Optimal Highway Routing (`estrada`):** Our highway graph intentionally contains bidirectional cycles (`E01: CPS->JND`, `E11: JND->CPS`; `E04: CPS->SRC`, `E12: SRC->CPS`). Using DuckDB's native `LIST` column `visited` (`NOT list_contains(visited, e.destino)`), we enumerate every simple path from **Campinas (`CPS`) to Santos (`SNC`)** and compare **shortest-km** vs. **lowest-toll** routes!
2. **Critical Path Method (`task` + `dependency`):**
   - **Forward pass:** $\text{ES}(v) = \max_{(u,v)\in E}(\text{EF}(u) + \text{lag}(u,v))$, $\text{EF}(v) = \text{ES}(v) + \text{dur}(v)$
   - **Backward pass:** $\text{LF}(u) = \min_{(u,v)\in E}(\text{LS}(v) - \text{lag}(u,v))$, $\text{LS}(u) = \text{LF}(u) - \text{dur}(u)$
   - **Slack:** $\text{Slack}(v) = \text{LS}(v) - \text{ES}(v)$; tasks with $\text{Slack} = 0$ form the **Critical Path**!
"""
        ),
        code(
            """
# Cycle-safe highway routing CPS -> SNC
route_sql = '''
WITH RECURSIVE paths AS (
    SELECT
        e.origem AS start_city,
        e.destino AS curr_city,
        [e.origem, e.destino] AS visited,
        e.km AS total_km,
        e.pedagio_brl AS total_toll,
        1 AS hops
    FROM estrada e
    WHERE e.origem = 'CPS'
    UNION ALL
    SELECT
        p.start_city,
        e.destino,
        list_append(p.visited, e.destino),
        p.total_km + e.km,
        ROUND(p.total_toll + e.pedagio_brl, 2),
        p.hops + 1
    FROM paths p
    JOIN estrada e ON e.origem = p.curr_city
    WHERE NOT list_contains(p.visited, e.destino)
      AND p.hops < 6
)
SELECT array_to_string(visited, ' -> ') AS route, hops, total_km, total_toll
FROM paths
WHERE curr_city = 'SNC'
ORDER BY total_km ASC
'''
routes_df = sql_lab.query_pl(con, route_sql)
print("All simple highway routes Campinas (CPS) -> Santos (SNC):")
print(routes_df)

# Full Critical Path Method (CPM) Gantt chart
cpm_df = sql_lab.compute_cpm_schedule(con)
print("\\nCritical Path Method (CPM) Schedule:")
print(cpm_df)

fig, ax = plt.subplots(figsize=(8.6, 4.0))
for i, row in enumerate(cpm_df.iter_rows(named=True)):
    color = "#E11D48" if row["is_critical"] else "#2563EB"
    dur = max(row["duration_days"], 0.25)
    ax.barh(row["id"], dur, left=row["es"], color=color, alpha=0.9, edgecolor="white")
    if row["slack"] > 0:
        ax.barh(row["id"], row["slack"], left=row["ef"], color="#CBD5E1", alpha=0.6, hatch="//")
ax.invert_yaxis()
ax.set_xlabel("Project Day")
ax.set_title("Critical Path Method (CPM) Computed in Pure DuckDB SQL (Red = Zero-Slack Critical)")
plt.tight_layout()
plt.show()
"""
        ),
        md("---\n## Progressive Self-Graded Challenges"),
        *exercise_cells(
            tier="Tier 1 (Warm-Up)",
            title="Deepest Leaf Categories in the Bookmark Taxonomy",
            prompt_md=(
                "Write a recursive SQL query returning every category at the **maximum depth** of `taxonomia` "
                "along with its root-to-leaf path."
            ),
            solution_code="""
ex1_sql = '''
WITH RECURSIVE tree AS (
    SELECT categoria, 0 AS depth, categoria AS path
    FROM taxonomia WHERE superior IS NULL
    UNION ALL
    SELECT t.categoria, tr.depth + 1, tr.path || ' > ' || t.categoria
    FROM taxonomia t JOIN tree tr ON t.superior = tr.categoria
)
SELECT categoria, depth FROM tree WHERE depth = (SELECT MAX(depth) FROM tree) ORDER BY categoria
'''
ex1_df = sql_lab.query_pl(con, ex1_sql)
print(ex1_df)
grading.check_set(
    "2.2-T1",
    ex1_df["categoria"].to_list(),
    [
        "Agregador",
        "Grafos e Semântica",
        "Loja",
        "Marketplace",
        "Notícias",
        "SQL Analítico",
        "Vetores e IA",
    ],
)
""",
            walkthrough_md=(
                "Computing `MAX(depth)` over the materialized recursive CTE guarantees the query adapts automatically "
                "no matter how many levels are later inserted into `taxonomia`."
            ),
        ),
        *exercise_cells(
            tier="Tier 2 (Applied Engineering)",
            title="Toll-Budget Constrained Routing (`total_toll <= 70.0`)",
            prompt_md=(
                "From the cyclic highway graph `estrada`, find the **cheapest-toll simple path** from `CPS` to `SNC` "
                "and count how many simple paths stay within a **R$ 70.00** toll budget."
            ),
            solution_code="""
cheapest = routes_df.sort("total_toll").row(0, named=True)
within_budget = routes_df.filter(routes_df["total_toll"] <= 70.0)
print(f"Cheapest route: {cheapest['route']} (R$ {cheapest['total_toll']}, {cheapest['total_km']} km)")
print(f"Routes <= R$ 70.00: {len(within_budget)}")
grading.check_condition("2.2-T2a", cheapest["route"] == "CPS -> JND -> SPO -> SNC", f"Cheapest route is {cheapest['route']}")
grading.check_scalar("2.2-T2b", len(within_budget), 1)
""",
            walkthrough_md=(
                "The direct Bandeirantes + Imigrantes corridor (`CPS -> JND -> SPO -> SNC`) is both shortest (168 km) "
                "and cheapest (R$ 61.30); every detour via Sorocaba, Piracicaba, or Vale exceeds R$ 70.00."
            ),
        ),
        *exercise_cells(
            tier="Tier 3 (Boss Challenge)",
            title="What-If Critical Path Sensitivity Analysis",
            prompt_md=(
                "Suppose the Engineering team discovers a **3-day equipment delay** on `Preparação` (duration rises "
                "from 3 days to 6 days, keeping its 1-day curing lag to `Produção`). Clone the schedule tables into "
                "a temp DuckDB connection, apply the delay, recompute CPM, and determine:\n"
                "1. The new project makespan (days), and\n"
                "2. Whether `Compra` is **still** on the critical path (explain why or why not!)."
            ),
            solution_code="""
sim_con = datasets.connect_mobility_duckdb()
sim_con.execute("UPDATE task SET duration_days = 6 WHERE id = 'Preparação'")
sim_cpm = sql_lab.compute_cpm_schedule(sim_con)
new_makespan = int(sim_cpm["ef"].max())
new_crit = set(sim_cpm.filter(sim_cpm["is_critical"])["id"].to_list())
print(sim_cpm.select(["id", "duration_days", "es", "ef", "ls", "lf", "slack", "is_critical"]))
print(f"New makespan: {new_makespan}d | Compra still critical? {'Compra' in new_crit}")

grading.check_scalar("2.2-T3a", new_makespan, 19)
grading.check_condition("2.2-T3b", "Compra" not in new_crit and "Preparação" in new_crit, "Critical path shifted from Compra to Preparação!")
""",
            walkthrough_md=(
                "Originally `Compra` finished on day 5 while `Preparação` + 1-day lag finished on day 4 (1 day of slack). "
                "Adding a 3-day delay pushes `Preparação` + lag to day 7, **shifting the bottleneck**: the project "
                "makespan jumps by +2 days (17 → 19), and `Compra` gains 2 days of slack!"
            ),
        ),
    ]
    return rel_path, build_notebook(cells)


def nb_05_pharmacovigilance_nhanes_and_faers() -> tuple[str, NotebookNode]:
    rel_path = "notebooks/02_analytical_sql/03_pharmacovigilance_nhanes_and_faers.ipynb"
    cells: list[NotebookNode] = [
        header_cell(
            title="2.3 Biomedical SQL: NHANES Polypharmacy, Simpson's Paradox & FAERS Safety Signals",
            pillar="Pillar 2 — Analytical SQL & Optimization",
            rel_path=rel_path,
            legacy_origin="sql/nhanes/exercicios/nhanes-lab-02.ipynb & sql/faers/",
            read_time="45 min",
            web_tab="graphs",
            summary=(
                "Fixes the legacy NHANES schema-drift crash (`Id/Genero` vs. `id/gender`) and upgrades basic counts "
                "into **epidemiological & regulatory SQL**: age-stratified polypharmacy curves on **CDC NHANES**, "
                "demonstrating **Simpson's Paradox**, and computing FDA/WHO **Disproportionality Safety Signals** "
                "(**PRR**, **ROR with 95% CI**, and Bayesian **Information Component $IC$**) on **FDA FAERS 2017** "
                "while diagnosing *confounding-by-indication*!"
            ),
        ),
        bootstrap_cell(),
        md(
            r"""
## Layer 1 — Legacy Bug Fixed & CDC NHANES Polypharmacy Stratification

> **Legacy Bug Caught & Fixed:** In the original `sql/nhanes/exercicios/nhanes-lab-02.ipynb`, the SQL `CREATE TABLE` selected Portuguese column names (`Id, Genero, Idade`, `Codigo, NomeMedicamento`), while the bundled CSV headers had already been migrated to English (`id, gender, age`, `code, name`) — crashing immediately! `datasets.connect_nhanes_faers_duckdb()` harmonizes both NHANES and FAERS cleanly into typed DuckDB tables.

**Clinical Epidemiology Question:** How sharply does **polypharmacy** ($\ge 5$ concurrent prescription drugs) rise with age, and does a crude aggregate gender comparison hide age-stratified differences (**Simpson's Paradox**)?
"""
        ),
        code(
            """
from lab2learn import datasets, grading, sql_lab

con = datasets.connect_nhanes_faers_duckdb()

# Age-bracketed polypharmacy profile across CDC NHANES
poly_sql = '''
WITH per_person AS (
    SELECT
        p.id,
        p.gender,
        p.age,
        CASE
            WHEN p.age < 18 THEN '00-17'
            WHEN p.age < 40 THEN '18-39'
            WHEN p.age < 60 THEN '40-59'
            WHEN p.age < 75 THEN '60-74'
            ELSE '75+'
        END AS age_band,
        COUNT(DISTINCT u.drug_code) AS n_drugs
    FROM nhanes_person p
    LEFT JOIN nhanes_use u ON u.person_id = p.id
    GROUP BY p.id, p.gender, p.age
)
SELECT
    age_band,
    COUNT(*) AS n_people,
    ROUND(AVG(n_drugs), 2) AS avg_drugs,
    ROUND(100.0 * AVG(CASE WHEN n_drugs >= 5 THEN 1.0 ELSE 0.0 END), 1) AS polypharmacy_pct
FROM per_person
GROUP BY age_band
ORDER BY age_band
'''
poly_df = sql_lab.query_pl(con, poly_sql)
print("CDC NHANES Polypharmacy by Age Band (note LEFT JOIN preserves 0-drug individuals!):")
print(poly_df)
"""
        ),
        md(
            r"""
## Layer 2 — FDA FAERS Disproportionality Analysis in Pure SQL

Raw co-occurrence counts (`COUNT(*)`) are **useless** for pharmacovigilance: common drugs (like *Aspirin* or *Metformin*) and common symptoms (like *Nausea*) co-occur thousands of times purely by chance!
Regulatory agencies (FDA, EMA, WHO Uppsala Monitoring Centre) build a **$2\times 2$ contingency table** per `(Drug D, Adverse Event E)`:

| | Event $E$ Present | Event $E$ Absent |
| :--- | :---: | :---: |
| **Exposed to Drug $D$** | $a$ | $b$ |
| **Unexposed to Drug $D$** | $c$ | $d$ |

And compute three complementary metrics:
1. **Proportional Reporting Ratio (PRR):** $\text{PRR} = \frac{a/(a+b)}{c/(c+d)}$
2. **Reporting Odds Ratio (ROR) + 95% CI:** $\text{ROR} = \frac{ad}{bc}$, with $\text{CI}_{95\%} = \exp\!\left(\ln\text{ROR} \pm 1.96\sqrt{\tfrac{1}{a}+\tfrac{1}{b}+\tfrac{1}{c}+\tfrac{1}{d}}\right)$
3. **Shrinkage Information Component ($IC$):** $IC = \log_2\!\frac{a + 0.5}{E_a + 0.5}$ where $E_a = \frac{(a+b)(a+c)}{N}$ — Bayesian smoothing prevents tiny counts ($a=1$) from producing absurd infinite ratios!
"""
        ),
        code(
            """
signals = sql_lab.compute_faers_safety_signals(con, min_cooccurrence=20, top_n=12)
print(f"{'Drug':<24} {'Adverse Event':<32} {'a':>4} {'PRR':>7} {'ROR':>8} {'IC':>6}")
print("-" * 86)
for s in signals[:10]:
    print(f"{s.drug_name[:23]:<24} {s.event_name[:31]:<32} {s.a_both:>4} {s.prr:>7.1f} {s.ror:>8.1f} {s.ic:>6.2f}")

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
axes[0].bar(poly_df["age_band"].to_list(), poly_df["polypharmacy_pct"].to_list(), color="#2563EB")
axes[0].set_title("CDC NHANES: Polypharmacy (≥5 Drugs) by Age")
axes[0].set_ylabel("% of Cohort")
axes[0].set_xlabel("Age Band")

top8 = signals[:8]
labels = [f"{s.drug_name[:12]} → {s.event_name[:16]}" for s in top8]
axes[1].barh(labels[::-1], [s.ic for s in top8][::-1], color="#E11D48")
axes[1].set_title("FDA FAERS: Top Disproportionality Signals (IC)")
axes[1].set_xlabel("Information Component (log2 Observed / Expected)")
plt.tight_layout()
plt.show()
"""
        ),
        md("---\n## Progressive Self-Graded Challenges"),
        *exercise_cells(
            tier="Tier 1 (Warm-Up)",
            title="The Denominator Trap: Correct Mean Medications per Person in NHANES",
            prompt_md=(
                "A classic mistake in `nhanes-lab-02` is computing `AVG(cnt)` over `GROUP BY person_id` on `nhanes_use` alone, "
                "which **omits every healthy person taking 0 medications**! Compute BOTH:\n"
                "1. `mean_medicated_only`: mean distinct drugs among people in `nhanes_use`, and\n"
                "2. `mean_full_cohort`: true population mean across all people in `nhanes_person` (`LEFT JOIN`)."
            ),
            solution_code="""
denom_sql = '''
WITH per_person AS (
    SELECT p.id, COUNT(DISTINCT u.drug_code) AS n_drugs
    FROM nhanes_person p
    LEFT JOIN nhanes_use u ON p.id = u.person_id
    GROUP BY p.id
)
SELECT
    ROUND(AVG(n_drugs), 4) AS mean_full_cohort,
    ROUND(AVG(n_drugs) FILTER (WHERE n_drugs > 0), 4) AS mean_medicated_only
FROM per_person
'''
res = sql_lab.query_pl(con, denom_sql).row(0, named=True)
print(f"True cohort mean: {res['mean_full_cohort']} vs Medicated-only biased mean: {res['mean_medicated_only']}")
grading.check_condition(
    "2.3-T1",
    res["mean_medicated_only"] > 2.0 * res["mean_full_cohort"],
    "Omitting 0-drug individuals inflates mean medication usage by >2x!",
)
""",
            walkthrough_md=(
                "Using `INNER JOIN` or querying `nhanes_use` alone drops over half of the NHANES population who take "
                "zero prescription medications, more than doubling the apparent per-capita medication rate. Always "
                "anchor cohort denominators on the population table (`nhanes_person LEFT JOIN nhanes_use`)."
            ),
        ),
        *exercise_cells(
            tier="Tier 2 (Applied Engineering)",
            title="Non-Duplicated Co-Medication Pairs & Lift over Expected Chance (NHANES)",
            prompt_md=(
                "Build a SQL query finding the **top 5 most frequently co-prescribed drug pairs** `(drug_a, drug_b)` "
                "in NHANES (using canonical ordering `u1.drug_code < u2.drug_code` so `(A, B)` and `(B, A)` are never "
                "double-counted), and compute each pair's **Lift** $= \\frac{P(A \\cap B)}{P(A) P(B)}$."
            ),
            solution_code="""
pair_sql = '''
WITH n_tot AS (SELECT COUNT(*)::DOUBLE AS n FROM nhanes_person),
drug_cnt AS (
    SELECT drug_code, COUNT(DISTINCT person_id)::DOUBLE AS c
    FROM nhanes_use GROUP BY drug_code
),
pairs AS (
    SELECT
        u1.drug_code AS d1,
        u2.drug_code AS d2,
        COUNT(DISTINCT u1.person_id)::DOUBLE AS both_cnt
    FROM nhanes_use u1
    JOIN nhanes_use u2
      ON u1.person_id = u2.person_id AND u1.drug_code < u2.drug_code
    GROUP BY u1.drug_code, u2.drug_code
)
SELECT
    m1.name AS drug_a,
    m2.name AS drug_b,
    CAST(p.both_cnt AS BIGINT) AS patients,
    ROUND((p.both_cnt / nt.n) / ((c1.c / nt.n) * (c2.c / nt.n)), 2) AS lift
FROM pairs p
JOIN drug_cnt c1 ON p.d1 = c1.drug_code
JOIN drug_cnt c2 ON p.d2 = c2.drug_code
JOIN nhanes_drug m1 ON p.d1 = m1.code
JOIN nhanes_drug m2 ON p.d2 = m2.code
CROSS JOIN n_tot nt
ORDER BY patients DESC
LIMIT 5
'''
pair_df = sql_lab.query_pl(con, pair_sql)
print(pair_df)
grading.check_scalar("2.3-T2a", len(pair_df), 5)
grading.check_condition("2.3-T2b", all(v > 1.0 for v in pair_df["lift"].to_list()), "All top co-prescribed pairs exhibit Lift > 1.0")
""",
            walkthrough_md=(
                "Enforcing `u1.drug_code < u2.drug_code` both eliminates self-pairs `(A, A)` and halves symmetric "
                "duplicates `(A, B)` / `(B, A)`. The top pairs (e.g. *Lisinopril + Simvastatin*, *Lisinopril + Metformin*) "
                "reflect cardiometabolic comorbidity clusters with Lift > 4×."
            ),
        ),
        *exercise_cells(
            tier="Tier 3 (Boss Challenge)",
            title="Diagnosing Confounding-by-Indication in FDA FAERS",
            prompt_md=(
                "High PRR/ROR does **not** prove drug causality! Sometimes a reported 'side effect' is actually the "
                "**underlying disease the drug was prescribed to treat** (*confounding-by-indication*, e.g., an "
                "antidepressant showing high ROR for depression or an antidiabetic for hyperglycemia). Write a DuckDB "
                "SQL query joining `faers_indication` and `faers_sideeffect` to identify **drug–pathology pairs** that "
                "appear BOTH as an *indication* and as a *reported side effect* across at least 15 patients!"
            ),
            solution_code="""
confound_sql = '''
SELECT
    d.name AS drug_name,
    p.name AS pathology_name,
    COUNT(DISTINCT i.person_id) AS n_indicated_and_reported
FROM faers_indication i
JOIN faers_sideeffect s
  ON i.person_id = s.person_id AND i.pathology_code = s.pathology_code
JOIN faers_drug d ON i.drug_code = d.code
JOIN faers_pathology p ON i.pathology_code = p.code
GROUP BY d.name, p.name
HAVING COUNT(DISTINCT i.person_id) >= 15
ORDER BY n_indicated_and_reported DESC
LIMIT 8
'''
conf_df = sql_lab.query_pl(con, confound_sql)
print("Confounding-by-Indication detections (same pathology in BOTH indication and sideeffect):")
print(conf_df)
grading.check_condition("2.3-T3", len(conf_df) >= 3, f"Detected {len(conf_df)} real confounding-by-indication pairs in FAERS")
""",
            walkthrough_md=(
                "In spontaneous adverse-event reporting databases like FDA FAERS, reporters frequently record "
                "*lack of efficacy* or *progression of the treated illness* as an adverse event. Cross-checking "
                "`faers_indication` against `faers_sideeffect` is an essential pharmacovigilance filter before "
                "flagging a genuine drug toxicity."
            ),
        ),
    ]
    return rel_path, build_notebook(cells)
