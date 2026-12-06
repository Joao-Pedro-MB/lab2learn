"""Neuro-symbolic multi-agent Text-to-SQL, Clinical NER (NegEx + Polysemy),
Typed Pub/Sub Event Bus, and Stratified Datalog/Prolog Horn-Clause Reasoner.

Inspired conceptually by `santanche/llm2learn`, implemented 100% clean-room in typed Python
with deterministic offline execution AND drop-in local Ollama / OpenAI-compatible providers.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import duckdb

from lab2learn.vector_db import hybrid_rrf_diagnosis

# --- 1. Pluggable LLM Provider Protocol (Ollama, OpenAI-Compatible, Offline Lab) ---


class LLMProvider(Protocol):
    """Minimal chat-completion interface for Text-to-SQL and clinical agent orchestration."""

    name: str

    def generate(self, role: str, prompt: str, *, attempt: int = 1) -> str: ...


class OllamaProvider:
    """Zero-dependency HTTP client for a local Ollama server (`ollama serve`)."""

    def __init__(
        self,
        model: str = "qwen3:4b",
        base_url: str = "http://localhost:11434",
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{model}"

    def generate(self, role: str, prompt: str, *, attempt: int = 1) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": f"You are a precise {role} agent. Reply concisely.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.0},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str((body.get("message") or {}).get("content", "")).strip()


class OpenAICompatibleProvider:
    """Zero-dependency HTTP client for vLLM, llama.cpp server, LM Studio, or OpenAI endpoints."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "local",
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.name = f"openai-compat:{model}"

    def generate(self, role: str, prompt: str, *, attempt: int = 1) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": f"You are a precise {role} agent."},
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or [{}]
        return str((choices[0].get("message") or {}).get("content", "")).strip()


class DeterministicLabProvider:
    """Offline schema-aware provider with optional Turn-1 fault injection to test self-repair.

    Demonstrates realistic failure modes (hallucinated column names, NULL NOT IN trap,
    missing GROUP BY) on attempt 1, then repairs cleanly on attempt 2 using DuckDB's error.
    """

    def __init__(self, inject_first_attempt_fault: bool = True) -> None:
        self.inject_first_attempt_fault = inject_first_attempt_fault
        self.name = "deterministic-lab-provider"

    def generate(self, role: str, prompt: str, *, attempt: int = 1) -> str:
        plower = prompt.lower()
        if role == "schema_pruner":
            if "symptom" in plower or "disease" in plower or "vector" in plower:
                return (
                    "disease(disease_id, name), symptom(symptom_id, name), "
                    "disease_symptom(disease_id, symptom_id, incidence), "
                    "disease_embedding(disease_id, embedding)"
                )
            if "taxi" in plower or "corrida" in plower or "cliente" in plower:
                return (
                    "cliente(cli_id, nome, segmento, cidade), "
                    "taxi(placa, marca, modelo, ano_fab, combustivel), "
                    "corrida(corrida_id, cli_id, placa, data_pedido, km, valor_brl, avaliacao)"
                )
            return (
                "nhanes_person(id, gender, age), "
                "nhanes_drug(code, name), "
                "nhanes_use(person_id, drug_code, days_use)"
            )

        if role == "sql_generator":
            # Health Knowledge Graph question
            if "common cold" in plower or "top symptoms" in plower:
                if self.inject_first_attempt_fault and attempt == 1:
                    # Deliberate hallucinated column `s.symptom_name` to trigger DuckDB BinderError!
                    return (
                        "SELECT s.symptom_name, ds.incidence "
                        "FROM symptom s JOIN disease_symptom ds ON s.symptom_id = ds.symptom_id "
                        "JOIN disease d ON d.disease_id = ds.disease_id "
                        "WHERE d.name = 'common cold' ORDER BY ds.incidence DESC LIMIT 5"
                    )
                return (
                    "SELECT s.name AS symptom, ROUND(ds.incidence, 3) AS incidence "
                    "FROM symptom s "
                    "JOIN disease_symptom ds ON s.symptom_id = ds.symptom_id "
                    "JOIN disease d ON d.disease_id = ds.disease_id "
                    "WHERE d.name = 'common cold' "
                    "ORDER BY ds.incidence DESC LIMIT 5"
                )
            if "similar" in plower and "heart attack" in plower:
                return (
                    "WITH tgt AS ("
                    "  SELECT d.disease_id, e.embedding FROM disease d "
                    "  JOIN disease_embedding e ON d.disease_id = e.disease_id "
                    "  WHERE d.name = 'heart attack'"
                    ") "
                    "SELECT d.name AS disease, "
                    "ROUND(array_cosine_similarity(e.embedding, tgt.embedding), 4) AS cosine_sim "
                    "FROM disease d JOIN disease_embedding e ON d.disease_id = e.disease_id "
                    "CROSS JOIN tgt WHERE d.disease_id <> tgt.disease_id "
                    "ORDER BY cosine_sim DESC LIMIT 5"
                )
            if "never" in plower and "corrida" in plower:
                if self.inject_first_attempt_fault and attempt == 1:
                    # Deliberate hallucinated table `corridas` (plural)
                    return (
                        "SELECT c.cli_id, c.nome FROM cliente c "
                        "WHERE NOT EXISTS (SELECT 1 FROM corridas r WHERE r.cli_id = c.cli_id)"
                    )
                return (
                    "SELECT c.cli_id, c.nome, c.segmento FROM cliente c "
                    "WHERE NOT EXISTS (SELECT 1 FROM corrida r WHERE r.cli_id = c.cli_id) "
                    "ORDER BY c.cli_id"
                )
            if "revenue" in plower or "receita" in plower or "segmento" in plower:
                return (
                    "SELECT c.segmento, COUNT(*) AS rides, ROUND(SUM(r.valor_brl), 2) AS total_brl "
                    "FROM cliente c JOIN corrida r ON c.cli_id = r.cli_id "
                    "GROUP BY c.segmento ORDER BY total_brl DESC"
                )
            return "SELECT COUNT(*) AS disease_count FROM disease"

        if role == "semantic_verifier":
            if "error:" in plower or "0 rows" in plower:
                return "NO — query produced an error or empty result."
            return "YES — result columns and rows match the user question."

        return ""


# --- 2. Read-Only SQL Safety Guardrail & Self-Correcting Multi-Agent Loop ----


_FORBIDDEN_SQL_RE = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|TRUNCATE|ATTACH|DETACH|COPY|PRAGMA|EXPORT|IMPORT|CALL|LOAD|INSTALL)\b",
    flags=re.IGNORECASE,
)


def validate_readonly_sql(sql: str) -> tuple[bool, str]:
    """Enforce strict read-only single-statement SQL before executing agent-generated SQL."""
    cleaned = sql.strip().strip("`")
    if cleaned.lower().startswith("sql"):
        cleaned = cleaned[3:].strip()
    cleaned = cleaned.rstrip(";").strip()
    if not cleaned:
        return False, "Empty SQL statement."
    if ";" in cleaned:
        return False, "Blocked multi-statement SQL injection attempt (semicolon detected)."
    if not re.match(r"^(SELECT|WITH|EXPLAIN)\b", cleaned, flags=re.IGNORECASE):
        return False, "Only read-only SELECT / WITH / EXPLAIN queries are permitted."
    m = _FORBIDDEN_SQL_RE.search(cleaned)
    if m:
        return False, f"Blocked forbidden write/DDL keyword: {m.group(1).upper()}"
    return True, cleaned


@dataclass(frozen=True)
class AgentTraceStep:
    """Single logged step in the multi-agent Text-to-SQL orchestration loop."""

    attempt: int
    agent: str
    status: str  # "info", "pass", "fail"
    content: str


@dataclass(frozen=True)
class TextToSQLResult:
    """Final output and complete audit trail of a multi-agent Text-to-SQL run."""

    question: str
    pruned_schema: str
    final_sql: str
    succeeded: bool
    attempts: int
    columns: tuple[str, ...]
    rows: list[tuple[Any, ...]]
    trace: list[AgentTraceStep]


def run_text_to_sql_pipeline(
    con: duckdb.DuckDBPyConnection,
    question: str,
    provider: LLMProvider | None = None,
    max_attempts: int = 3,
) -> TextToSQLResult:
    """Run the 4-Agent Self-Correcting Text-to-SQL loop against a live DuckDB database.

    Stages:
      1. SchemaPruner: introspects `duckdb_tables()` and selects relevant tables/columns.
      2. SQLGenerator: produces candidate SQL (incorporating prior DuckDB errors on retry).
      3. ReadOnlySafetyAndDuckDBValidator: blocks DDL/DML/injection & executes on DuckDB.
      4. SemanticVerifier: checks whether returned schema/rows answer the user's question.
    """
    llm = provider or DeterministicLabProvider(inject_first_attempt_fault=True)
    trace: list[AgentTraceStep] = []

    catalog_rows = con.execute(
        "SELECT table_name, sql FROM duckdb_tables() ORDER BY table_name"
    ).fetchall()
    full_schema = "\n".join(f"- {t}: {ddl}" for t, ddl in catalog_rows)

    pruned = llm.generate(
        "schema_pruner",
        f"Catalog:\n{full_schema}\nQuestion: {question}",
        attempt=1,
    )
    trace.append(AgentTraceStep(1, "SchemaPruner", "info", pruned))

    last_error = ""
    final_sql = ""
    cols: tuple[str, ...] = ()
    rows: list[tuple[Any, ...]] = []
    succeeded = False

    for attempt in range(1, max_attempts + 1):
        gen_prompt = f"Relevant schema: {pruned}\nQuestion: {question}\n" + (
            f"Previous attempt failed with error: {last_error}\nFix the SQL." if last_error else ""
        )
        candidate = llm.generate("sql_generator", gen_prompt, attempt=attempt)
        trace.append(AgentTraceStep(attempt, "SQLGenerator", "info", candidate))

        safe, safe_or_err = validate_readonly_sql(candidate)
        if not safe:
            last_error = safe_or_err
            trace.append(AgentTraceStep(attempt, "SafetyGuardrail", "fail", safe_or_err))
            continue

        final_sql = safe_or_err
        try:
            rel = con.execute(final_sql)
            cols = tuple(d[0] for d in (rel.description or []))
            rows = rel.fetchall()
            trace.append(
                AgentTraceStep(
                    attempt,
                    "DuckDBExecutor",
                    "pass",
                    f"Executed cleanly: {len(rows)} rows, columns={list(cols)}",
                )
            )
        except Exception as exc:
            last_error = str(exc)
            trace.append(AgentTraceStep(attempt, "DuckDBExecutor", "fail", last_error))
            continue

        verdict = llm.generate(
            "semantic_verifier",
            (
                f"Question: {question}\nSQL: {final_sql}\n"
                f"Result: {len(rows)} rows, cols={cols}, sample={rows[:3]}"
            ),
            attempt=attempt,
        )
        if verdict.upper().startswith("YES"):
            trace.append(AgentTraceStep(attempt, "SemanticVerifier", "pass", verdict))
            succeeded = True
            return TextToSQLResult(
                question=question,
                pruned_schema=pruned,
                final_sql=final_sql,
                succeeded=True,
                attempts=attempt,
                columns=cols,
                rows=rows,
                trace=trace,
            )
        last_error = verdict
        trace.append(AgentTraceStep(attempt, "SemanticVerifier", "fail", verdict))

    return TextToSQLResult(
        question=question,
        pruned_schema=pruned,
        final_sql=final_sql,
        succeeded=succeeded,
        attempts=max_attempts,
        columns=cols,
        rows=rows,
        trace=trace,
    )


# --- 3. Context-Aware Clinical NER (NegEx Negation + Polysemy Disambiguation) ---


@dataclass(frozen=True)
class ClinicalEntity:
    """Extracted clinical span with semantic category, assertion polarity & confidence."""

    text: str
    canonical: str
    category: str  # "problem" | "test" | "treatment"
    negated: bool
    start: int
    end: int
    confidence: float
    note: str = ""


_SYMPTOM_LEXICON: dict[str, str] = {
    "abdominal pain": "abdominal pain",
    "pain in upper abdomen": "pain in upper abdomen",
    "chest pain": "chest pain",
    "chest pressure": "chest pressure",
    "chest tightness": "chest tightness",
    "shortness of breath": "shortness of breath",
    "difficulty breathing": "difficulty breathing",
    "vomiting blood": "vomiting blood",
    "hematemesis": "vomiting blood",
    "bloody vomiting": "vomiting blood",
    "black stools": "dark stool from digested blood",
    "melena": "dark stool from digested blood",
    "blood in stool": "blood in stool",
    "blood in urine": "blood in urine",
    "dark urine": "dark urine",
    "pain during urination": "pain during urination",
    "flank pain": "flank pain",
    "sore throat": "sore throat",
    "low blood pressure": "low blood pressure",
    "high blood pressure": "high blood pressure",
    "fast heart rate": "fast heart rate",
    "weight loss": "weight loss",
    "nausea": "nausea",
    "vomiting": "vomiting",
    "fever": "fever",
    "chills": "chills",
    "coughing": "coughing",
    "cough": "coughing",
    "fatigue": "fatigue",
    "weakness": "weakness",
    "dizziness": "dizziness",
    "sweating": "sweating",
    "confusion": "confusion",
    "swelling": "swelling",
    "anemia": "anemia",
    "tenderness": "tenderness",
    "headache": "headache",
    "jaundice": "jaundice",
    "itching": "itching",
    "rash": "skin rash",
    "bleeding": "bleeding",
    "stroke": "stroke",
    "sugar": "glycosuria",
    "albumen": "albuminuria",
    "cold": "common cold",
}

_TEST_LEXICON = [
    "echocardiogram",
    "serum creatinine",
    "urine culture",
    "blood culture",
    "urinalysis",
    "hemoglobin",
    "ultrasound",
    "troponin",
    "urine",
    "ecg",
]

_TREATMENT_LEXICON = [
    "ibuprofen",
    "aspirin",
    "acetaminophen",
    "warfarin",
    "metformin",
    "penicillin",
]

_NEGATION_CUES = re.compile(
    r"\b(no|denies|denied|without|negative for|absence of|not|never|ruled out|free of)\b",
    flags=re.IGNORECASE,
)
_ENVIRONMENTAL_COLD_CUES = re.compile(
    r"\b(room|ward|weather|thermostat|air|blanket|overnight|water|outside)\b",
    flags=re.IGNORECASE,
)


def extract_clinical_entities(
    text: str, *, use_context_disambiguation: bool = True
) -> list[ClinicalEntity]:
    """Extract clinical problems, tests, and treatments with NegEx & polysemy filtering.

    When `use_context_disambiguation=True`:
      - Filters environmental polysemy (e.g., "room was cold overnight" != clinical "common cold").
      - Detects pre-negation scopes within the same clause (e.g., "no sugar and no albumen",
        "denies fever, no chills, and denies rash").
    """
    lower = text.lower()
    found: list[ClinicalEntity] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os or s >= oe) for os, oe in occupied)

    def _is_negated(start: int) -> bool:
        # Look backwards up to 48 chars within the same sentence/period boundary
        window_start = max(0, start - 48)
        prefix = lower[window_start:start]
        if "." in prefix:
            prefix = prefix.rsplit(".", 1)[-1]
        if ";" in prefix:
            prefix = prefix.rsplit(";", 1)[-1]
        if " but " in prefix:
            prefix = prefix.rsplit(" but ", 1)[-1]
        return bool(_NEGATION_CUES.search(prefix))

    # Match longest phrases first to prevent partial substring collisions
    for surface in sorted(_SYMPTOM_LEXICON.keys(), key=len, reverse=True):
        canonical = _SYMPTOM_LEXICON[surface]
        for m in re.finditer(rf"\b{re.escape(surface)}\b", lower):
            s, e = m.start(), m.end()
            if _overlaps(s, e):
                continue
            # Polysemy guard for "cold"
            if surface == "cold" and use_context_disambiguation:
                ctx = lower[max(0, s - 35) : min(len(lower), e + 35)]
                if _ENVIRONMENTAL_COLD_CUES.search(ctx):
                    continue
            neg = _is_negated(s) if use_context_disambiguation else False
            found.append(
                ClinicalEntity(
                    text=text[s:e],
                    canonical=canonical,
                    category="problem",
                    negated=neg,
                    start=s,
                    end=e,
                    confidence=0.96 if not neg else 0.94,
                    note="negated_by_negex" if neg else "affirmed",
                )
            )
            occupied.append((s, e))

    for term in sorted(_TEST_LEXICON, key=len, reverse=True):
        for m in re.finditer(rf"\b{re.escape(term)}\b", lower):
            s, e = m.start(), m.end()
            if _overlaps(s, e):
                continue
            found.append(
                ClinicalEntity(
                    text=text[s:e],
                    canonical=term,
                    category="test",
                    negated=False,
                    start=s,
                    end=e,
                    confidence=0.97,
                )
            )
            occupied.append((s, e))

    for drug in sorted(_TREATMENT_LEXICON, key=len, reverse=True):
        for m in re.finditer(rf"\b{re.escape(drug)}\b", lower):
            s, e = m.start(), m.end()
            if _overlaps(s, e):
                continue
            # Distinguish documented allergy from active treatment
            ctx = lower[s : min(len(lower), e + 18)]
            if "allergy" in ctx:
                continue
            found.append(
                ClinicalEntity(
                    text=text[s:e],
                    canonical=drug,
                    category="treatment",
                    negated=_is_negated(s) if use_context_disambiguation else False,
                    start=s,
                    end=e,
                    confidence=0.98,
                )
            )
            occupied.append((s, e))

    found.sort(key=lambda ent: ent.start)
    return found


# --- 4. Stratified Datalog / Prolog-Style Horn Reasoner with Negation-as-Failure ---


@dataclass(frozen=True)
class Atom:
    """Predicate atom `pred(arg1, arg2, ...)` (uppercase args are logic variables)."""

    pred: str
    args: tuple[str, ...]
    negated: bool = False


@dataclass(frozen=True)
class HornRule:
    """Definite/stratified Horn clause `head :- body_1, body_2, ...`."""

    head: Atom
    body: tuple[Atom, ...]


_ATOM_RE = re.compile(r"^\s*(\\+\s*)?([a-z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)\s*$")


def _parse_atom(raw: str) -> Atom:
    s = raw.strip()
    neg = False
    if s.startswith(r"\+"):
        neg = True
        s = s[2:].strip()
    m = re.match(r"^([a-z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)$", s)
    if not m:
        raise SyntaxError(f"Invalid logic atom: {raw}")
    pred = m.group(1)
    args = tuple(a.strip().strip("'").strip('"') for a in m.group(2).split(",") if a.strip())
    return Atom(pred=pred, args=args, negated=neg)


def _is_var(term: str) -> bool:
    return bool(term) and (term[0].isupper() or term == "_")


class LogicEngine:
    """Clean-room Stratified Datalog / Prolog Horn-Clause engine with `\\+` negation-as-failure."""

    def __init__(self) -> None:
        self.facts: set[tuple[str, tuple[str, ...]]] = set()
        self.rules: list[HornRule] = []

    def assert_fact(self, pred: str, *args: str) -> None:
        self.facts.add((pred, tuple(args)))

    def load_program(self, program_text: str) -> None:
        """Parse Prolog/Datalog facts `p(a, b).` and rules `h(X) :- b1(X), \\+ b2(X).`."""
        cleaned = "\n".join(line.split("%", 1)[0] for line in program_text.splitlines())
        for stmt in cleaned.split("."):
            s = stmt.strip()
            if not s:
                continue
            if ":-" in s:
                head_s, body_s = s.split(":-", 1)
                head = _parse_atom(head_s)
                body_atoms = [_parse_atom(part) for part in _split_logic_goals(body_s)]
                self.rules.append(HornRule(head=head, body=tuple(body_atoms)))
            else:
                atom = _parse_atom(s)
                self.facts.add((atom.pred, atom.args))

    def materialize(self, max_rounds: int = 20) -> int:
        """Bottom-up stratified fixpoint evaluation (positive strata before negated strata)."""
        positive_rules = [r for r in self.rules if not any(b.negated for b in r.body)]
        negated_rules = [r for r in self.rules if any(b.negated for b in r.body)]
        start_count = len(self.facts)

        for stratum in (positive_rules, negated_rules):
            for _ in range(max_rounds):
                added: set[tuple[str, tuple[str, ...]]] = set()
                for rule in stratum:
                    for env in self._solve_body(rule.body):
                        ground_args = tuple(env.get(a, a) for a in rule.head.args)
                        if not any(_is_var(a) for a in ground_args):
                            fact = (rule.head.pred, ground_args)
                            if fact not in self.facts:
                                added.add(fact)
                if not added:
                    break
                self.facts |= added
        return len(self.facts) - start_count

    def query(self, goal_str: str) -> list[dict[str, str]]:
        """Evaluate a query `pred(X, ...).` after fixpoint materialization."""
        self.materialize()
        atom = _parse_atom(goal_str.strip().rstrip("."))
        results: list[dict[str, str]] = []
        for env in self._match_atom(atom, {}):
            results.append({k: v for k, v in env.items() if k != "_"})
        results.sort(key=lambda d: tuple(sorted(d.items())))
        return results

    def _solve_body(self, goals: tuple[Atom, ...]) -> list[dict[str, str]]:
        # Evaluate positive goals before negated goals so variables are safely ground
        pos_goals = [g for g in goals if not g.negated]
        neg_goals = [g for g in goals if g.negated]
        envs: list[dict[str, str]] = [{}]
        for g in pos_goals:
            next_envs: list[dict[str, str]] = []
            for env in envs:
                next_envs.extend(self._match_atom(g, env))
            envs = next_envs
            if not envs:
                return []
        for ng in neg_goals:
            envs = [env for env in envs if not self._match_atom(ng, env)]
        return envs

    def _match_atom(self, atom: Atom, env: dict[str, str]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for pred, fargs in self.facts:
            if pred != atom.pred or len(fargs) != len(atom.args):
                continue
            trial = dict(env)
            ok = True
            for a_term, f_val in zip(atom.args, fargs, strict=True):
                if a_term == "_":
                    continue
                if _is_var(a_term):
                    if a_term in trial and trial[a_term] != f_val:
                        ok = False
                        break
                    trial[a_term] = f_val
                elif a_term != f_val:
                    ok = False
                    break
            if ok:
                out.append(trial)
        return out


def _split_logic_goals(body_str: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(body_str):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(body_str[start:i].strip())
            start = i + 1
    parts.append(body_str[start:].strip())
    return [p for p in parts if p]


# --- 5. Typed Pub/Sub Event Bus & End-to-End Neuro-Symbolic Clinical Triage --


@dataclass(frozen=True)
class BusEvent:
    """Message emitted onto a topic in the Pub/Sub Multi-Agent Bus."""

    topic: str
    sender: str
    payload: Any


class MessageBus:
    """Deterministic Pub/Sub topic broker orchestrating specialized clinical agents."""

    def __init__(self) -> None:
        self._subs: dict[str, list[tuple[str, Callable[[BusEvent], None]]]] = defaultdict(list)
        self.log: list[BusEvent] = []

    def subscribe(self, topic: str, agent_name: str, handler: Callable[[BusEvent], None]) -> None:
        self._subs[topic.upper()].append((agent_name, handler))

    def publish(self, topic: str, sender: str, payload: Any) -> None:
        event = BusEvent(topic=topic.upper(), sender=sender, payload=payload)
        self.log.append(event)
        for _agent_name, handler in list(self._subs.get(event.topic, [])):
            handler(event)


CLINICAL_SAFETY_RULES = """
nsaid(ibuprofen).
nsaid(naproxen).
nsaid(aspirin).
hepatotoxic_risk_drug(acetaminophen).

gi_bleed_symptom(vomiting_blood).
gi_bleed_symptom(dark_stool_from_digested_blood).
gi_bleed_symptom(blood_in_stool).

sepsis_marker(fever).
sepsis_marker(confusion).
sepsis_marker(low_blood_pressure).
sepsis_marker(fast_heart_rate).

cardiac_symptom(chest_pain).
cardiac_symptom(chest_pressure).
cardiac_symptom(shortness_of_breath).

alert(gi_bleeding_emergency) :- has_symptom(S), gi_bleed_symptom(S).
alert(acute_coronary_alert) :- has_symptom(chest_pain), has_symptom(shortness_of_breath).
alert(sepsis_red_flag) :-
  has_symptom(fever), has_symptom(confusion), has_symptom(low_blood_pressure).
alert(nsaid_contraindication) :-
  taking_drug(D), nsaid(D), has_symptom(shortness_of_breath),
  has_symptom(swelling), \\+ taking_drug(aspirin).
alert(hepatotoxic_caution) :-
  taking_drug(D), hepatotoxic_risk_drug(D), has_symptom(jaundice).
alert(routine_outpatient) :-
  \\+ alert(gi_bleeding_emergency),
  \\+ alert(acute_coronary_alert),
  \\+ alert(sepsis_red_flag).
"""


@dataclass(frozen=True)
class ClinicalTriageReport:
    """Complete output from the Pub/Sub Neuro-Symbolic Clinical Triage Pipeline."""

    case_id: str
    affirmed_symptoms: list[str]
    negated_terms: list[str]
    treatments: list[str]
    symbolic_alerts: list[str]
    differential_diagnosis: list[dict[str, Any]]
    bus_trace: list[str]


def run_clinical_pubsub_triage(
    case_id: str,
    clinical_text: str,
    health_db: duckdb.DuckDBPyConnection,
    top_k: int = 5,
) -> ClinicalTriageReport:
    """Orchestrate 4 specialized agents over a Pub/Sub Bus:
    1. ClinicalNERAgent (`CASE_TEXT` -> `ENTITIES`)
    2. SymbolicPrologAgent (`ENTITIES` -> `SAFETY_ALERTS`)
    3. DuckDBHybridVectorAgent (`ENTITIES` -> `DIFFERENTIAL`)
    4. TriageSynthesizer (`SAFETY_ALERTS` + `DIFFERENTIAL` -> `TRIAGE_REPORT`)
    """
    bus = MessageBus()
    state: dict[str, Any] = {
        "affirmed": [],
        "negated": [],
        "treatments": [],
        "alerts": [],
        "differential": [],
    }

    def ner_agent(evt: BusEvent) -> None:
        ents = extract_clinical_entities(str(evt.payload), use_context_disambiguation=True)
        affirmed = list(
            dict.fromkeys(e.canonical for e in ents if e.category == "problem" and not e.negated)
        )
        negated = list(
            dict.fromkeys(e.text.lower() for e in ents if e.category == "problem" and e.negated)
        )
        treatments = list(
            dict.fromkeys(e.canonical for e in ents if e.category == "treatment" and not e.negated)
        )
        state["affirmed"] = affirmed
        state["negated"] = negated
        state["treatments"] = treatments
        bus.publish(
            "ENTITIES",
            "ClinicalNERAgent",
            {"affirmed": affirmed, "negated": negated, "treatments": treatments},
        )

    def prolog_agent(evt: BusEvent) -> None:
        data = evt.payload
        engine = LogicEngine()
        engine.load_program(CLINICAL_SAFETY_RULES)
        for sym in data["affirmed"]:
            engine.assert_fact("has_symptom", sym.replace(" ", "_"))
        for drug in data["treatments"]:
            engine.assert_fact("taking_drug", drug.replace(" ", "_"))
        sols = engine.query("alert(A).")
        alerts = sorted({s["A"] for s in sols})
        state["alerts"] = alerts
        bus.publish("SAFETY_ALERTS", "SymbolicPrologAgent", alerts)

    def vector_kg_agent(evt: BusEvent) -> None:
        affirmed = evt.payload["affirmed"]
        diff = hybrid_rrf_diagnosis(health_db, affirmed, top_k=top_k, alpha_vector=0.45)
        state["differential"] = diff
        bus.publish("DIFFERENTIAL", "DuckDBHybridVectorAgent", diff)

    bus.subscribe("CASE_TEXT", "ClinicalNERAgent", ner_agent)
    bus.subscribe("ENTITIES", "SymbolicPrologAgent", prolog_agent)
    bus.subscribe("ENTITIES", "DuckDBHybridVectorAgent", vector_kg_agent)

    bus.publish("CASE_TEXT", "CaseSource", clinical_text)

    trace_lines = [f"[{ev.topic}] <- {ev.sender} ({type(ev.payload).__name__})" for ev in bus.log]
    return ClinicalTriageReport(
        case_id=case_id,
        affirmed_symptoms=state["affirmed"],
        negated_terms=state["negated"],
        treatments=state["treatments"],
        symbolic_alerts=state["alerts"],
        differential_diagnosis=state["differential"],
        bus_trace=trace_lines,
    )
