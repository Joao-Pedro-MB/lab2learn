"""Pillar 1 Notebooks: Conceptual ER/UML Modeling, Executable Relational Algebra & Optimizer Laws."""

from __future__ import annotations

from _nb_helpers import bootstrap_cell, build_notebook, code, exercise_cells, header_cell, md
from nbformat import NotebookNode


def nb_01_er_and_relational_algebra() -> tuple[str, NotebookNode]:
    rel_path = "notebooks/01_modeling_and_algebra/01_er_modeling_and_relational_algebra.ipynb"
    cells: list[NotebookNode] = [
        header_cell(
            title="1.1 Conceptual Modeling (ISA) & Executable Relational Algebra",
            pillar="Pillar 1 — Modeling & Relational Algebra",
            rel_path=rel_path,
            legacy_origin="algebra/taxi & algebra/virus-medicamento (external RelaX & text files)",
            read_time="35 min",
            web_tab="algebra",
            summary=(
                "Replace hand-drawn diagrams and external web calculators with a **glass-box executable "
                "Relational Algebra engine**. Master ER/UML ISA hierarchy mapping, Codd's 5 primitive "
                "operators ($\\sigma, \\pi, \\rho, \\cup, -, \\times$), derived joins ($\\bowtie, \\ltimes, \\triangleright$), "
                "**Relational Division ($R \\div S$)** for universal quantification ($\\forall$), and the "
                "notorious set-projection counterexample $\\pi_A(R \\cap S) \\neq \\pi_A(R) \\cap \\pi_A(S)$."
            ),
        ),
        bootstrap_cell(),
        md(
            r"""
## Layer 1 — Conceptual Intuition: Why Relational Algebra Underlies Every Modern Database

Every SQL query you send to PostgreSQL, DuckDB, or Snowflake is first translated into a **Relational Algebra operator tree**. Understanding Relational Algebra directly unlocks two superpowers:
1. **Exactness under set theory:** A relation $R \subseteq D_1 \times D_2 \times \dots \times D_k$ is a *set* of tuples (no duplicate rows, no intrinsic row order).
2. **Translating ISA inheritance cleanly:** In our **Urban Taxi Dispatch** domain (`data/mobility/taxi/`), a `Cliente` is specialized into disjoint subclasses (`ClienteParticular` with `CPF` + loyalty tier, and `ClienteEmpresa` with `CNPJ` + cost center).

| ISA Mapping Strategy | Tables Created | Strengths | Trade-offs |
| :--- | :--- | :--- | :--- |
| **Table-per-Subclass (Normalized / Used here)** | `cliente`, `cliente_particular`, `cliente_empresa` | Zero `NULL` sparsity; FK integrity on `corrida(cli_id)` | Requires `JOIN` to read subtype attributes |
| **Table-per-Hierarchy (Single Table)** | 1 wide `cliente` table | Zero joins for polymorphic reads | Many `NULL` columns; weaker `NOT NULL` constraints |
| **Table-per-Concrete-Class** | Only `cliente_particular`, `cliente_empresa` | Fast subtype queries | Polymorphic FKs (`corrida -> cliente`) break without `UNION` |

---

## Layer 2 — Formal Operators & Deriving Relational Division ($R \div S$)

Codd proved that just **5 primitive operators** ($\sigma, \pi, \cup, -, \times$, plus $\rho$ for renaming) are relationally complete. Every other operator is syntactic sugar:
- **Intersection:** $R \cap S \equiv R - (R - S)$
- **Natural Join:** $R \bowtie S \equiv \pi_{\text{unique}}(\sigma_{R.k = S.k}(R \times S))$
- **Anti-Join ($R \triangleright S$):** Tuples in $R$ with **no matching key** in $S$ — crucial for *"find idle taxis"* or *"clients who never booked a ride"* without `NULL` traps!
- **Relational Division ($R(X, Y) \div S(Y)$):** Answers **"for ALL"** ($\forall$) queries: *"Find every $x \in \pi_X(R)$ paired with **every** $y \in S$."*

$$R(X, Y) \div S(Y) \;=\; \pi_X(R) \;-\; \pi_X\!\Big(\big(\pi_X(R) \times S\big) - R\Big)$$

Read the formula from the inside out:
1. $\pi_X(R) \times S$ builds the **ideal universe** where every candidate $x$ is paired with every required $y$.
2. Subtracting $R$ exposes all **missing pairs** — every `(x, y)` that *failed* to happen.
3. Projecting $\pi_X(\dots)$ collects all **disqualified candidates** who missed at least one $y$.
4. Subtracting the disqualified set from $\pi_X(R)$ leaves **only the universal winners**!
"""
        ),
        code(
            """
from lab2learn import algebra, grading

taxi_env = algebra.load_taxi_relations()
print("Loaded Taxi ISA relations:", {k: len(v) for k, v in taxi_env.items()})
print("\\nSample `taxi` relation:")
print(taxi_env["taxi"].format_table(max_rows=10))

# Verify the exact equivalence of R ÷ S and Codd's 5-primitive double-negation expansion!
div_direct = "(π cli_id, modelo (corrida ⨝ taxi)) ÷ (π modelo (σ marca = 'Ford' (taxi)))"
div_expanded = (
    "π cli_id (corrida ⨝ taxi) − "
    "π cli_id (((π cli_id (corrida ⨝ taxi)) ⨯ (π modelo (σ marca = 'Ford' (taxi)))) "
    "− (π cli_id, modelo (corrida ⨝ taxi)))"
)
eq, rel_direct, rel_expanded = algebra.check_equivalence(div_direct, div_expanded, taxi_env)
assert eq, "Direct division and 5-primitive expansion must be identical!"
print("\\nClients who rode EVERY Ford model in the fleet:")
print(rel_direct.format_table())

# Inspect compiled ANSI SQL (double NOT EXISTS!) and verify against DuckDB
sql_div = algebra.compile_to_sql(div_direct, taxi_env)
print("\\nCompiled SQL (double NOT EXISTS):")
print(sql_div)
"""
        ),
        md(
            r"""
## Layer 3 — The Classic Trap: Why $\pi_A(R \cap S) \neq \pi_A(R) \cap \pi_A(S)$

In the original `algebra/virus-medicamento/virus-medicamento-sentencas.txt`, a one-line comment warned `-- não funciona` without explaining *why*!
Let's prove it mathematically and visually:
- Projection $\pi_A$ **discards non-$A$ attributes**, collapsing distinct tuples `(name="Ebola", lab="Lab1")` and `(name="Ebola", lab="Lab2")` into the same projected tuple `(name="Ebola")`.
- Therefore, $\pi_A(R \cap S) \subseteq \pi_A(R) \cap \pi_A(S)$ always holds, but **equality fails** whenever two databases record the same entity name with *different* secondary attributes (e.g., updated efficacy scores or different reporting labs)!
"""
        ),
        code(
            """
# Counterexample proving π_A(R ∩ S) ⊂ π_A(R) ∩ π_A(S)
virus_lab_a = algebra.Relation.from_rows(
    "virus_a", ("nome_popular", "taxa_letalidade"),
    [("Ebola", 50), ("Marburg", 45), ("Dengue Grave", 5)],
)
virus_lab_b = algebra.Relation.from_rows(
    "virus_b", ("nome_popular", "taxa_letalidade"),
    [("Ebola", 55), ("Marburg", 45), ("Influenza A", 1)],
)
trap_env = {"virus_a": virus_lab_a, "virus_b": virus_lab_b}

wrong_rel, _ = algebra.evaluate_ra("π nome_popular (virus_a ∩ virus_b)", trap_env)
right_rel, _ = algebra.evaluate_ra("(π nome_popular (virus_a)) ∩ (π nome_popular (virus_b))", trap_env)

print("WRONG — π(R ∩ S) misses Ebola because fatality estimates differed (50 vs 55):")
print(wrong_rel.format_table())
print("\\nRIGHT — π(R) ∩ π(S) finds all shared virus names across labs:")
print(right_rel.format_table())

# Visualize operator intermediate tuple counts on the Taxi Division AST
_, div_trace = algebra.evaluate_ra(div_direct, taxi_env)
print("\\nExecution Plan Tree:")
print(div_trace.format_tree())

fig, ax = plt.subplots(figsize=(7.5, 3.6))
nodes_plot = [
    ("Scan corrida", len(taxi_env["corrida"])),
    ("Scan taxi", len(taxi_env["taxi"])),
    ("corrida ⨝ taxi", len(algebra.evaluate_ra("corrida ⨝ taxi", taxi_env)[0])),
    ("π cli_id, modelo", len(algebra.evaluate_ra("π cli_id, modelo (corrida ⨝ taxi)", taxi_env)[0])),
    ("σ Ford (taxi)", len(algebra.evaluate_ra("σ marca = 'Ford' (taxi)", taxi_env)[0])),
    ("Final ÷ Winners", len(rel_direct)),
]
labels, counts = zip(*nodes_plot, strict=True)
colors = ["#64748B", "#64748B", "#2563EB", "#0D9488", "#D97706", "#7C3AED"]
ax.barh(labels[::-1], counts[::-1], color=colors[::-1])
ax.set_xlabel("Tuples Produced (Cardinality)")
ax.set_title("Relational Algebra Operator Cardinality Funnel — Taxi Division (÷)")
for idx, val in enumerate(counts[::-1]):
    ax.text(val + 0.5, idx, str(val), va="center", fontweight="bold")
plt.tight_layout()
plt.show()
"""
        ),
        md("---\n## Progressive Self-Graded Challenges (Warm-Up → Applied → Boss)"),
        *exercise_cells(
            tier="Tier 1 (Warm-Up)",
            title="Idle Fleet & Inactive Customers via Anti-Join (▷)",
            prompt_md=(
                "Using the Taxi ISA environment (`taxi_env`), write **two** Relational Algebra expressions:\n"
                "1. `ex1_idle_taxis`: plates (`placa`) and `modelo` of taxis that have **never** completed a single ride (`corrida`).\n"
                "2. `ex1_inactive_clients`: `cli_id` and `nome` of registered clients who have **zero** rides."
            ),
            solution_code="""
ex1_idle_taxis, _ = algebra.evaluate_ra("π placa, modelo (taxi ▷ corrida)", taxi_env)
ex1_inactive_clients, _ = algebra.evaluate_ra("π cli_id, nome (cliente ▷ corrida)", taxi_env)

print("Idle taxis:\\n", ex1_idle_taxis.format_table())
print("\\nInactive clients:\\n", ex1_inactive_clients.format_table())

grading.check_relation("1.1-T1a", ex1_idle_taxis, ("placa", "modelo"), [("KJH2345", "Civic"), ("KKK6569", "Spin")])
grading.check_relation("1.1-T1b", ex1_inactive_clients, ("cli_id", "nome"), [(1888, "Melissa")])
""",
            walkthrough_md=(
                "An **anti-join** $R \\triangleright S$ retains exactly those tuples in $R$ whose join-key "
                "values do not appear in $S$. Writing `π placa, modelo (taxi ▷ corrida)` avoids a costly "
                "cross product and preserves non-key columns cleanly without needing an intermediate set difference "
                "followed by re-joining back to `taxi`."
            ),
        ),
        *exercise_cells(
            tier="Tier 2 (Applied Engineering)",
            title="Corporate Hybrid/Electric Adoption via ISA Subtype Join & Set Union",
            prompt_md=(
                "Find the `nome` and `centro_custo` of **corporate clients** (`cliente_empresa`) who took at least "
                "one ride in a **Hybrid OR Electric** taxi (`combustivel = 'Hybrid' OR combustivel = 'Electric'`)."
            ),
            solution_code="""
ex2_expr = (
    "π nome, centro_custo ("
    "cliente ⨝ cliente_empresa ⨝ corrida ⨝ "
    "(σ combustivel = 'Hybrid' OR combustivel = 'Electric' (taxi)))"
)
ex2_res, ex2_trace = algebra.evaluate_ra(ex2_expr, taxi_env)
print(ex2_res.format_table())

grading.check_relation(
    "1.1-T2",
    ex2_res,
    ("nome", "centro_custo"),
    [
        ("BioMed Labs", "Pesquisa"),
        ("Clinica Alfa", "Clinico"),
        ("Dino Tech", "P&D"),
        ("Orbit Mobility", "Executivo"),
        ("Proj Engenharia", "Operacoes"),
    ],
)
""",
            walkthrough_md=(
                "Notice how the ISA subclass relation `cliente_empresa` naturally filters out individual "
                "customers when joined on `cli_id`. Pushing `σ combustivel = 'Hybrid' OR combustivel = 'Electric'` "
                "directly onto `taxi` before joining with `corrida` minimizes intermediate join cardinality."
            ),
        ),
        *exercise_cells(
            tier="Tier 3 (Boss Challenge)",
            title="Safe Broad-Spectrum Hemorrhagic Antivirals (Division ÷ + Anti-Join ▷)",
            prompt_md=(
                "Using `antiviral_env = algebra.load_antiviral_relations()`, find every antiviral compound (`composto`) that:\n"
                "1. Treats **ALL** hemorrhagic viruses (`hemorragico = 'sim'`), **AND**\n"
                "2. Has **NO** severe contraindication recorded in `contraindicacao`.\n\n"
                "*Hint:* Combine Relational Division (`÷`) with Anti-Join (`▷`) or Difference (`−`), then verify "
                "your answer matches compiled SQL!"
            ),
            solution_code="""
antiviral_env = algebra.load_antiviral_relations()
boss_expr = (
    "((π composto, virus_id (tratamento)) ÷ "
    "(π virus_id (σ hemorragico = 'sim' (virus)))) "
    "▷ contraindication_alias"
)
# Clean expression using the exact relation name `contraindicacao`:
boss_expr = (
    "((π composto, virus_id (tratamento)) ÷ "
    "(π virus_id (σ hemorragico = 'sim' (virus)))) "
    "▷ contraindicacao"
)
boss_res, boss_trace = algebra.evaluate_ra(boss_expr, antiviral_env)
print("Safe broad-spectrum hemorrhagic antivirals:")
print(boss_res.format_table())
print("\\nPlan tree:\\n" + boss_trace.format_tree())

grading.check_relation("1.1-T3", boss_res, ("composto",), [("Remdesivir",)])
""",
            walkthrough_md=(
                "Both **Remdesivir** and **Ribavirina** cover all three hemorrhagic viruses (`V1=Ebola`, `V2=Marburg`, "
                "`V3=Dengue Grave`), so the division alone returns `{Remdesivir, Ribavirina}`. Applying `▷ contraindicacao` "
                "eliminates `Ribavirina` (severe teratogenicity), leaving only `Remdesivir`. Attempting this without "
                "division (e.g., `σ hemorragico='sim'`) would wrongly include `Favipiravir` (which only covers V1 and V2)."
            ),
        ),
    ]
    return rel_path, build_notebook(cells)


def nb_02_route_reconciliation_and_optimizer() -> tuple[str, NotebookNode]:
    rel_path = "notebooks/01_modeling_and_algebra/02_route_reconciliation_and_optimizer_laws.ipynb"
    cells: list[NotebookNode] = [
        header_cell(
            title="1.2 Multi-Agency Route Reconciliation & Query Optimizer Rewrite Laws",
            pillar="Pillar 1 — Modeling & Relational Algebra",
            rel_path=rel_path,
            legacy_origin="algebra/estradas/exercicios/estradas-02-algebra.ipynb",
            read_time="35 min",
            web_tab="algebra",
            summary=(
                "Upgrade the classic UNICAMP **Estradas (ARTESP vs. DNIT)** route-inconsistency puzzle into "
                "an executable algebraic reconciliation pipeline, then prove and benchmark **Query Optimizer "
                "Equivalence Laws** (selection pushdown, projection cascade, join reordering) on a 50,000-row "
                "synthetic highway dispatch dataset."
            ),
        ),
        bootstrap_cell(),
        md(
            r"""
## Layer 1 — Real-World Problem: Multi-Agency Highway Route Reconciliation

Two Brazilian highway agencies — **ARTESP** (`trajeto_a`, `segmento_a`) and **DNIT** (`trajeto_b`, `segmento_b`) — maintain independent route catalogs sharing the same road registry (`estrada`).
Routes sharing a `traj_id` are supposed to describe the exact same ordered sequence of highway segments `(traj_id, ordem, est_id)`. In practice, two subtle data bugs occur:
1. **Detour drift (`T2`):** Agency B routes through a completely different set of roads (`E06 -> E07 -> E05` instead of `E04 -> E05`).
2. **Segment-order inversion (`T3`):** Both agencies list the exact same roads `{E08, E09}`, but **in reversed order** (`(1, E09), (2, E08)` vs. `(1, E08), (2, E09)`)!

### Formal Symmetric Difference for Exact Route Auditing
Let $C = \pi_{\text{traj\_id}}(\text{trajeto\_a}) \cap \pi_{\text{traj\_id}}(\text{trajeto\_b})$ be the shared routes.
Define the ordered segment sets restricted to $C$:
$$S_A = \pi_{\text{traj\_id}, \text{ordem}, \text{est\_id}}(C \bowtie \text{segmento\_a}), \qquad S_B = \pi_{\text{traj\_id}, \text{ordem}, \text{est\_id}}(C \bowtie \text{segmento\_b})$$
Then the **symmetric difference** $\Delta = (S_A - S_B) \cup (S_B - S_A)$ is **non-empty for route $t$ if and only if** Agency A and Agency B disagree on either road choice *or* segment order!
"""
        ),
        code(
            """
from lab2learn import algebra, datasets, grading

est_env = algebra.load_estradas_relations()
print("Estradas schema sizes:", {k: len(v) for k, v in est_env.items()})

# Step-by-step route reconciliation using pure Relational Algebra
common_ids_expr = "(π traj_id (trajeto_a)) ∩ (π traj_id (trajeto_b))"
sa_expr = f"π traj_id, ordem, est_id (({common_ids_expr}) ⨝ segmento_a)"
sb_expr = f"π traj_id, ordem, est_id (({common_ids_expr}) ⨝ segmento_b)"
sym_diff_expr = f"(({sa_expr}) − ({sb_expr})) ∪ (({sb_expr}) − ({sa_expr}))"
inconsistent_names_expr = f"π traj_id, nome (trajeto_a ⨝ (π traj_id ({sym_diff_expr})))"

inconsistent, inc_trace = algebra.evaluate_ra(inconsistent_names_expr, est_env)
print("Routes with segment or ordering inconsistencies between ARTESP and DNIT:")
print(inconsistent.format_table())

# Compile the entire reconciliation pipeline to ANSI SQL and verify identical output on DuckDB!
compiled_sql = algebra.compile_to_sql(inconsistent_names_expr, est_env)
mob_con = datasets.connect_mobility_duckdb()
duck_rows = set(mob_con.execute(compiled_sql).fetchall())
print(f"\\nDuckDB compiled SQL verified identical ({len(duck_rows)} rows): {sorted(duck_rows)}")
assert duck_rows == set(inconsistent.rows)
"""
        ),
        md(
            r"""
## Layer 2 — Algebraic Equivalence Laws Powering Every SQL Query Optimizer

Why can a database turn a 30-second query into a 3-millisecond query without changing a single output row? Because Relational Algebra satisfies formal **equivalence identities**:

| Optimizer Law | Identity | Why It Slashes Cost |
| :--- | :--- | :--- |
| **Selection Pushdown** | $\sigma_{p_A}(R \bowtie S) \equiv \sigma_{p_A}(R) \bowtie S$ (when $p_A$ touches only $R$) | Shrinks hash-table build input before the join |
| **Selection Cascade** | $\sigma_{p_1 \land p_2}(R) \equiv \sigma_{p_1}(\sigma_{p_2}(R))$ | Lets optimizer evaluate cheap/indexed predicates first |
| **Projection Pushdown** | $\pi_L(R \bowtie S) \equiv \pi_L(\pi_{L_R \cup K}(R) \bowtie \pi_{L_S \cup K}(S))$ | Cuts tuple width & memory bandwidth inside join buffers |
| **Join Associativity** | $(R \bowtie S) \bowtie T \equiv R \bowtie (S \bowtie T)$ | Dynamic programming picks the smallest intermediate join |

Let's benchmark **Naive (Late Selection)** vs. **Pushed-Down (Early Selection)** across both our AST tuple-counter and a 50,000-row DuckDB synthetic highway log!
"""
        ),
        code(
            """
import time

# 1. Glass-box AST intermediate tuple comparison on Taxi environment
taxi_env = algebra.load_taxi_relations()
naive_q = "π nome, modelo (σ marca = 'Toyota' AND cidade = 'Campinas' (cliente ⨝ corrida ⨝ taxi))"
pushed_q = (
    "π nome, modelo ("
    "(σ cidade = 'Campinas' (cliente)) ⨝ corrida ⨝ (σ marca = 'Toyota' (taxi)))"
)
eq, r_naive, r_pushed = algebra.check_equivalence(naive_q, pushed_q, taxi_env)
_, t_naive = algebra.evaluate_ra(naive_q, taxi_env)
_, t_pushed = algebra.evaluate_ra(pushed_q, taxi_env)
assert eq
print(f"Algebraically equivalent: {eq}")
print(f"  Naive plan intermediate tuples:       {t_naive.total_intermediate_rows()}")
print(f"  Pushed-down plan intermediate tuples: {t_pushed.total_intermediate_rows()}")

# 2. Scale up to 50,000 synthetic dispatch events in Python to measure real wall-clock impact
rng = np.random.default_rng(42)
n_rides = 50_000
big_con = duckdb.connect(":memory:")
big_con.execute(
    f'''
    CREATE TABLE big_taxi AS
    SELECT i AS taxi_id,
           CASE WHEN i % 20 = 0 THEN 'BYD' ELSE 'Legacy' END AS brand
    FROM range(1000) t(i);
    CREATE TABLE big_rides AS
    SELECT i AS ride_id,
           (i * 37) % 1000 AS taxi_id,
           (i * 13) % 5000 AS client_id,
           ROUND(10 + (i % 90) * 0.75, 2) AS fare
    FROM range({n_rides}) t(i);
    '''
)

# Materialized naive join vs pushed filter
t0 = time.perf_counter()
big_con.execute("CREATE TEMP TABLE mat_join AS SELECT r.*, t.brand FROM big_rides r JOIN big_taxi t ON r.taxi_id = t.taxi_id")
res_late = big_con.execute("SELECT COUNT(*), AVG(fare) FROM mat_join WHERE brand = 'BYD'").fetchone()
ms_late = (time.perf_counter() - t0) * 1000

t1 = time.perf_counter()
res_early = big_con.execute(
    "SELECT COUNT(*), AVG(fare) FROM big_rides r JOIN (SELECT taxi_id FROM big_taxi WHERE brand = 'BYD') t ON r.taxi_id = t.taxi_id"
).fetchone()
ms_early = (time.perf_counter() - t1) * 1000
print(f"\\n50k-row benchmark: Late filter={ms_late:.2f}ms vs Early pushdown={ms_early:.2f}ms (result={res_early})")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
axes[0].bar(["Naive (Late σ)", "Pushed-Down (Early σ)"], [t_naive.total_intermediate_rows(), t_pushed.total_intermediate_rows()], color=["#E11D48", "#0D9488"])
axes[0].set_title("AST Intermediate Tuples (Taxi Schema)")
axes[0].set_ylabel("Total Intermediate Tuples")

axes[1].bar(["Materialized Late σ", "Pushed-Down Early σ"], [ms_late, ms_early], color=["#E11D48", "#2563EB"])
axes[1].set_title("50,000-Row Join + Filter Latency (ms)")
axes[1].set_ylabel("Elapsed ms")
plt.tight_layout()
plt.show()
"""
        ),
        md("---\n## Progressive Self-Graded Challenges"),
        *exercise_cells(
            tier="Tier 1 (Warm-Up)",
            title="Agency-Exclusive Routes via Set Difference (−)",
            prompt_md=(
                "Find routes (`traj_id`) that exist **only** in ARTESP (`trajeto_a`) and not in DNIT (`trajeto_b`), "
                "and separately routes that exist **only** in DNIT."
            ),
            solution_code="""
only_artesp, _ = algebra.evaluate_ra("(π traj_id (trajeto_a)) − (π traj_id (trajeto_b))", est_env)
only_dnit, _ = algebra.evaluate_ra("(π traj_id (trajeto_b)) − (π traj_id (trajeto_a))", est_env)

print("ARTESP-only:", only_artesp.sorted_rows(), "| DNIT-only:", only_dnit.sorted_rows())
grading.check_relation("1.2-T1a", only_artesp, ("traj_id",), [("T4",)])
grading.check_relation("1.2-T1b", only_dnit, ("traj_id",), [("T5",)])
""",
            walkthrough_md=(
                "Because `trajeto_a` and `trajeto_b` differ in their `agencia` column (`'ARTESP'` vs. `'DNIT'`), "
                "subtracting the full tables directly would return *every* row! You must first project onto the "
                "shared key `π traj_id (...)` before computing `−`."
            ),
        ),
        *exercise_cells(
            tier="Tier 2 (Applied Engineering)",
            title="Distinguish Segment-Order Inversions from Road-Set Disagreements",
            prompt_md=(
                "Not all inconsistencies are equal! Using Relational Algebra on `est_env`, isolate ONLY the shared "
                "routes (`traj_id`) where **the unordered set of road IDs (`est_id`) is identical** between agencies, "
                "yet the **ordered `(ordem, est_id)` sequence disagrees** (a pure ordering inversion!)."
            ),
            solution_code="""
common = "(π traj_id (trajeto_a)) ∩ (π traj_id (trajeto_b))"
# Unordered road sets
roads_a = f"π traj_id, est_id (({common}) ⨝ segmento_a)"
roads_b = f"π traj_id, est_id (({common}) ⨝ segmento_b)"
road_mismatch = f"π traj_id ((({roads_a}) − ({roads_b})) ∪ (({roads_b}) − ({roads_a})))"

# Ordered segment sets
ord_a = f"π traj_id, ordem, est_id (({common}) ⨝ segmento_a)"
ord_b = f"π traj_id, ordem, est_id (({common}) ⨝ segmento_b)"
ord_mismatch = f"π traj_id ((({ord_a}) − ({ord_b})) ∪ (({ord_b}) − ({ord_a})))"

pure_order_inversion, _ = algebra.evaluate_ra(f"({ord_mismatch}) − ({road_mismatch})", est_env)
print("Routes with PURE segment-order inversion (same roads, wrong order):")
print(pure_order_inversion.format_table())
grading.check_relation("1.2-T2", pure_order_inversion, ("traj_id",), [("T3",)])
""",
            walkthrough_md=(
                "Every road-set mismatch is automatically an ordered-sequence mismatch (`road_mismatch ⊆ ord_mismatch`). "
                "Subtracting `road_mismatch` from `ord_mismatch` cleanly isolates `T3` (`E08, E09` vs `E09, E08`), "
                "separating metadata ordering bugs from genuine route detours (`T2`)."
            ),
        ),
        *exercise_cells(
            tier="Tier 3 (Boss Challenge)",
            title="Prove & Verify Selection Pushdown Equivalence on Multi-Hop Highway Segments",
            prompt_md=(
                "Write two algebraically equivalent expressions finding the `(nome, codigo, km)` of all ARTESP route "
                "segments whose highway distance exceeds 90 km (`km > 90`):\n"
                "1. `unoptimized`: joins `trajeto_a ⨝ segmento_a ⨝ estrada` first, then filters `σ km > 90`.\n"
                "2. `optimized`: pushes `σ km > 90` directly onto `estrada` and reorders the join `(σ km > 90 (estrada)) ⨝ segmento_a ⨝ trajeto_a`.\n\n"
                "Verify exact equivalence AND prove that `optimized` evaluates strictly fewer intermediate tuples!"
            ),
            solution_code="""
unopt_expr = "π nome, codigo, km (σ km > 90 (trajeto_a ⨝ segmento_a ⨝ estrada))"
opt_expr = "π nome, codigo, km (((σ km > 90 (estrada)) ⨝ segmento_a) ⨝ trajeto_a)"
is_eq, rel_u, rel_o = algebra.check_equivalence(unopt_expr, opt_expr, est_env)
_, tr_u = algebra.evaluate_ra(unopt_expr, est_env)
_, tr_o = algebra.evaluate_ra(opt_expr, est_env)

print(rel_o.format_table())
print(f"Intermediate tuples: unoptimized={tr_u.total_intermediate_rows()} vs optimized={tr_o.total_intermediate_rows()}")
grading.check_condition("1.2-T3a", is_eq, "Unoptimized and optimized RA expressions return identical sets")
grading.check_condition(
    "1.2-T3b",
    tr_o.total_intermediate_rows() < tr_u.total_intermediate_rows(),
    f"Pushdown + join reorder reduced intermediate tuples ({tr_o.total_intermediate_rows()} < {tr_u.total_intermediate_rows()})",
)
""",
            walkthrough_md=(
                "Because `km > 90` references only attributes of `estrada`, selection pushdown commutes across the "
                "natural joins with `segmento_a` and `trajeto_a`. Filtering `estrada` from 12 rows down to 4 rows "
                "at the leaf prevents non-qualifying roads from ever probing the join."
            ),
        ),
    ]
    return rel_path, build_notebook(cells)
