# `lab2learn` v2.0 — Multi-Paradigm Data Systems Compendium

A dense, side-by-side reference of the formal definitions, algebraic identities, statistical formulas, and cross-paradigm query translations taught across all 7 pillars.

---

## 1. Relational Algebra & Equivalence Laws

- **Primitive set (Codd):** $\sigma_p(R)$, $\pi_L(R)$, $\rho_S(R)$, $R \cup S$, $R - S$, $R \times S$.
- **Derived operators:**
  - $R \cap S \equiv R - (R - S)$
  - **Anti-Join:** $R \triangleright S \equiv R - (R \ltimes S)$
  - **Relational Division:** $R(X, Y) \div S(Y) \equiv \pi_X(R) - \pi_X\big((\pi_X(R) \times S) - R\big)$
- **Projection Trap:** $\pi_A(R \cap S) \subseteq \pi_A(R) \cap \pi_A(S)$ — equality fails whenever two tuples agree on $A$ but disagree on dropped attributes!
- **Selection Pushdown:** $\sigma_{p_R}(R \bowtie S) \equiv \sigma_{p_R}(R) \bowtie S$ when $\text{attrs}(p_R) \subseteq \text{schema}(R)$.

---

## 2. Analytical & Recursive SQL (DuckDB 2.0)

- **Kleene 3-Valued Logic:** `x NOT IN (1, 2, NULL)` $\equiv$ `x <> 1 AND x <> 2 AND UNKNOWN` $\implies$ **never `TRUE`**! Always prefer `NOT EXISTS` or `ANTI JOIN`.
- **Recursive Fixpoint (`WITH RECURSIVE`):** Always guard cyclic graphs with `NOT list_contains(visited, next_node)`.
- **Pharmacovigilance Disproportionality ($2\times 2$ cells $a, b, c, d$, $N = a+b+c+d$):**
  $$\text{PRR} = \frac{a/(a+b)}{c/(c+d)}, \qquad \text{ROR} = \frac{ad}{bc}, \qquad \text{CI}_{95\%}(\text{ROR}) = \exp\!\left(\ln\text{ROR} \pm 1.96\sqrt{\tfrac{1}{a}+\tfrac{1}{b}+\tfrac{1}{c}+\tfrac{1}{d}}\right)$$
  $$IC = \log_2\!\frac{a + 0.5}{E_a + 0.5}, \qquad E_a = \frac{(a+b)(a+c)}{N}$$

---

## 3. Side-by-Side Query Translation: SQL vs. Cypher vs. SPARQL 1.1

*Task: Find drugs treating `Fever` that do NOT cause `GI Bleeding`.*

| Paradigm | Query |
| :--- | :--- |
| **DuckDB SQL (CWA)** | `SELECT d.name FROM drug d JOIN treats t ON d.id = t.drug_id WHERE t.pathology = 'Fever' AND NOT EXISTS (SELECT 1 FROM causes c WHERE c.drug_id = d.id AND c.side_effect = 'GI Bleeding');` |
| **Cypher (Property Graph)** | `MATCH (d:Drug)-[:TREATS]->(:Pathology {name: 'Fever'}) WHERE NOT (d)-[:CAUSES]->(:SideEffect {name: 'GI Bleeding'}) RETURN DISTINCT d.name;` |
| **SPARQL 1.1 (RDF/OWL)** | `SELECT DISTINCT ?d WHERE { ?d a/rdfs:subClassOf* lab:TherapeuticAgent ; lab:treatsCondition mesh:Fever . FILTER NOT EXISTS { ?d lab:causesEvent mesh:Gastrointestinal_Hemorrhage } }` |

---

## 4. Network Science & Bipartite Projections

- **Bipartite Projection Modes** (for entities $u \in L$ with degree $k_u$ and feature neighborhoods $N(i), N(j)$):
  - Raw: $w_{ij} = |N(i) \cap N(j)|$
  - **Newman Hyperbolic:** $w_{ij} = \sum_{u \in N(i) \cap N(j)} \frac{1}{k_u - 1}$
  - **Cosine:** $w_{ij} = \frac{|N(i) \cap N(j)|}{\sqrt{|N(i)|\,|N(j)|}}$
- **PageRank Stationary Distribution (with dangling set $\mathcal{D}$):**
  $$\mathbf{r}^{(t+1)} = \alpha P \mathbf{r}^{(t)} + \frac{\alpha \sum_{j \in \mathcal{D}} r_j^{(t)} + (1 - \alpha)}{N}\mathbf{1}$$
- **Newman–Girvan Modularity:** $Q = \frac{1}{2m}\sum_{i,j}\left(A_{ij} - \frac{k_i k_j}{2m}\right)\delta(c_i, c_j)$, always benchmarked via Maslov–Sneppen configuration $z$-score $z = (Q_{\text{obs}} - \mu_{\text{null}})/\sigma_{\text{null}}$.

---

## 5. Vector Search, Missing Data & Neuro-Symbolic Rules

- **Unit-Sphere Geometry ($\|\mathbf{u}\|_2 = \|\mathbf{v}\|_2 = 1$):** $\|\mathbf{u} - \mathbf{v}\|_2^2 = 2(1 - \cos(\mathbf{u}, \mathbf{v}))$.
- **Reciprocal Rank Fusion (RRF):** $\text{RRF}(d) = \frac{1-\alpha}{k + r_{\text{sym}}(d)} + \frac{\alpha}{k + r_{\text{vec}}(d)}$.
- **Rubin's Missingness Taxonomy:**
  - MCAR: $P(R=1 \mid X, Y) = P(R=1)$ (`R-predict AUC ≈ 0.50`)
  - MAR: $P(R=1 \mid X, Y) = P(R=1 \mid X)$ (recoverable via IPW $w_i = 1/P(R_i=0\mid X_i)$ or MICE)
  - MNAR: depends on unobserved $Y$ itself (requires domain sensitivity bounds)
- **Association Rule Metrics:** $\text{Lift} = \frac{P(A\cap B)}{P(A)P(B)}$, $\text{Conviction} = \frac{1 - P(B)}{1 - \text{conf}(A\Rightarrow B)}$, $\text{Zhang} = \frac{P(A\cap B) - P(A)P(B)}{\max(P(A\cap B)(1-P(A)),\, P(A)(P(B)-P(A\cap B)))}$.
- **Bayes Cost-Sensitive Triage Threshold:** $t^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$.
- **Stratified Datalog / Prolog (`\+`):** Positive strata reach fixpoint before negated predicates are evaluated, guaranteeing a unique minimal model.
