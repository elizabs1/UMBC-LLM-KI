from dataclasses import dataclass
import json
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar
import glob
from datasets import load_dataset
from pathlib import Path
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel, Field
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import time
from dotenv import load_dotenv
import os

def load_msc_sessions_from_records(
    records: List[Dict[str, Any]],
    history_session_count: int = 1000,
) -> Tuple[List[List[Tuple[str, str]]], List[List[Tuple[str, str]]]]:
    """
    Converts MSC records into sessions of (user_utterance, assistant_response) pairs.
    Uses the first `history_session_count` (default 1,000) sessions as chat history
    and the remaining sessions for evaluation.
    """
    sessions: List[List[Tuple[str, str]]] = []
    for rec in records:
        turns: List[Tuple[str, str]] = []
        if "dialog" in rec and isinstance(rec["dialog"], list):
            msgs = rec["dialog"]
            for i in range(0, len(msgs) - 1, 2):
                u = str(msgs[i].get("text", msgs[i])).strip()
                a = str(msgs[i + 1].get("text", msgs[i + 1])).strip()
                if u and a:
                    turns.append((u, a))
        elif "turns" in rec and isinstance(rec["turns"], list):
            for t in rec["turns"]:
                if isinstance(t, (list, tuple)) and len(t) >= 2:
                    turns.append((str(t[0]).strip(), str(t[1]).strip()))
                elif isinstance(t, dict):
                    u = str(t.get("user", t.get("query", ""))).strip()
                    a = str(t.get("assistant", t.get("response", ""))).strip()
                    if u and a:
                        turns.append((u, a))
        if turns:
            sessions.append(turns)

    history_sessions = sessions[:history_session_count]
    eval_sessions = sessions[history_session_count:]
    return history_sessions, eval_sessions


def get_turn_bucket(turn_idx: int, total_turns: int) -> str:
    frac = (turn_idx + 1) / max(total_turns, 1)
    if frac <= 1 / 3:
        return "early"
    if frac <= 2 / 3:
        return "middle"
    return "late"

# document infusion
@dataclass
class MemoryEntry:
    topic_summary: str
    raw_dialogue: str
    embedding: torch.Tensor  # [D]


@dataclass
class DocumentChunk:
    doc_id: str
    title: str
    text: str
    embedding: torch.Tensor  # [D]

class DirectDocumentStore:
    """Indexes external documents directly into passages/snippets for Direct Document Infusion."""

    def __init__(self, embed_fn: Callable[[List[str]], torch.Tensor]):
        self.embed_fn = embed_fn
        self.chunks: List[DocumentChunk] = list(chunks or [])

    def add_documents(self, docs: List[Dict[str, str]], chunk_size: int = 250, overlap: int = 40):
        raw_texts, meta = [], []
        step = max(1, chunk_size - overlap)
        for doc in docs:
            words = doc["text"].split()
            for i in range(0, len(words), step):
                snippet = " ".join(words[i : i + chunk_size]).strip()
                if snippet:
                    raw_texts.append(snippet)
                    meta.append((doc["id"], doc.get("title", doc["id"]), snippet))
        if not raw_texts:
            return
        embs = self.embed_fn(raw_texts)
        for (doc_id, title, snippet), emb in zip(meta, embs):
            self.chunks.append(
                DocumentChunk(doc_id=doc_id, title=title, text=snippet, embedding=emb.detach())
            )

    def retrieve(self, query_emb: torch.Tensor, top_k: int = 3) -> List[DocumentChunk]:
        if not self.chunks:
            return []
        bank = torch.stack([c.embedding for c in self.chunks], dim=0)
        sims = torch.matmul(
            F.normalize(query_emb.unsqueeze(0), dim=-1),
            F.normalize(bank, dim=-1).T,
        ).squeeze(0)
        idx = torch.topk(sims, k=min(top_k, len(self.chunks))).indices.tolist()
        return [self.chunks[i] for i in idx]

# RMM's memory bank portion (how it handles doing summaries of conversations)
class RMMMemoryBank:
    """
    Stores (topic_summary, raw_dialogue) memory pairs and runs Prospective Reflection
    (ExtractMemory + UpdateMemory) at session boundaries.
    """

    def __init__(self, embed_fn: Callable[[List[str]], torch.Tensor]):
        self.embed_fn = embed_fn
        self.entries: List[MemoryEntry] = []

    def retrieve_top_k(
        self,
        query_emb: torch.Tensor,
        top_k: int = 20,
    ) -> List[MemoryEntry]:

        if not self.entries:
            return []
        bank = torch.stack([e.embedding for e in self.entries], dim=0)
        sims = torch.matmul(
            F.normalize(query_emb.unsqueeze(0), dim=-1),
            F.normalize(bank, dim=-1).T,
        ).squeeze(0)
        idx = torch.topk(sims, k=min(top_k, len(self.entries))).indices.tolist()
        return [self.entries[i] for i in idx]

    def prospective_reflection(
        self,
        session_turns: List[Tuple[str, str]],
        extract_topics_fn: Callable[[List[Tuple[str, str]]], List[Tuple[str, str]]],
        merge_decision_fn: Callable[[str, str, MemoryEntry], Optional[str]],
    ):
        extracted = extract_topics_fn(session_turns)
        if not extracted:
            return
        new_embs = self.embed_fn([t for t, _ in extracted])
        for (topic, raw_seg), emb in zip(extracted, new_embs):
            target, merged_summary = None, None
            for cand in self.retrieve_top_k(emb, top_k=3):
                decision = merge_decision_fn(topic, raw_seg, cand)
                if decision is not None:
                    target, merged_summary = cand, decision
                    break
            if target is not None and merged_summary is not None:
                target.topic_summary = merged_summary
                target.raw_dialogue = f"{target.raw_dialogue}\n---\n{raw_seg}"
                target.embedding = self.embed_fn([merged_summary])[0].detach()
            else:
                self.entries.append(
                    MemoryEntry(topic_summary=topic, raw_dialogue=raw_seg, embedding=emb.detach())
                )

# RMM's reranker portion
class RMMReranker(nn.Module):
    """Residual MLP reranker updated via REINFORCE using +1 / -1 binary citation rewards."""

    def __init__(self, embed_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.m_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.score_head = nn.Linear(embed_dim, 1)

    def forward(self, query_emb: torch.Tensor, cand_embs: torch.Tensor) -> torch.Tensor:
        # query_emb: [D], cand_embs: [K, D]
        q = self.q_proj(query_emb).unsqueeze(0).expand(cand_embs.size(0), -1)
        m = self.m_proj(cand_embs)
        h = m + q + self.mlp(m + q)
        return self.score_head(h).squeeze(-1)  # [K]

    def sample_top_m(
        self, scores: torch.Tensor, top_m: int = 5, tau: float = 0.5
    ) -> Tuple[List[int], torch.Tensor]:
        m = min(top_m, scores.size(0))
        u = torch.rand_like(scores).clamp(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        perturbed = (scores + gumbel) / tau
        log_probs_all = F.log_softmax(perturbed, dim=-1)
        top_idx = torch.topk(perturbed, k=m).indices
        return top_idx.tolist(), torch.gather(log_probs_all, dim=-1, index=top_idx)


def reinforce_update(
    optimizer: torch.optim.Optimizer,
    selected_log_probs: torch.Tensor,  # [M]
    citation_rewards: torch.Tensor,    # [M] (+1.0 if cited, -1.0 if not cited)
    baseline: float = 0.5,
) -> float:
    advantage = (citation_rewards - baseline).detach()
    loss = -(selected_log_probs * advantage).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return float(loss.item())


# ============================================================
# Semi-Deep Document Fusion
# ============================================================

class SemiDeepDocGate(nn.Module):
    """Semi-deep infusion: gates retrieved document embeddings into the dialogue state."""

    def __init__(
        self,
        state_dim: int,
        doc_dim: int,
    ):

        super().__init__()
        self.doc_proj = nn.Linear(doc_dim, state_dim)
        self.gate = nn.Linear(state_dim * 2, state_dim)

    def forward(
        self,
        state: torch.Tensor,
        doc_embs: torch.Tensor,
    ) -> torch.Tensor:

        if doc_embs.numel() == 0:
            return state
        doc_vec = self.doc_proj(doc_embs.mean(dim=0))
        g = torch.sigmoid(self.gate(torch.cat([state, doc_vec], dim=-1)))
        return state + g * doc_vec


def deep_infusion_loss(
    lm_logits: torch.Tensor,          # [B, T, V]
    target_ids: torch.Tensor,         # [B, T]
    disallowed_token_ids: List[int],
    penalty_weight: float = 0.5,
) -> torch.Tensor:
    """Deep infusion: penalizes probability mass placed on disallowed/ungrounded tokens."""
    ce = F.cross_entropy(
        lm_logits.reshape(-1, lm_logits.size(-1)),
        target_ids.reshape(-1),
        ignore_index=-100,
    )
    if not disallowed_token_ids:
        return ce
    probs = F.softmax(lm_logits, dim=-1)
    mask = torch.zeros(lm_logits.size(-1), device=lm_logits.device, dtype=probs.dtype)
    valid = [t for t in disallowed_token_ids if 0 <= t < lm_logits.size(-1)]
    if not valid:
        return ce
    mask[valid] = 1.0
    violation_mass = (probs * mask.view(1, 1, -1)).sum(dim=-1).mean()
    return ce + penalty_weight * violation_mass


def build_msc_prompt(
    user_query: str,
    session_turns: List[Tuple[str, str]],
    memories: List[MemoryEntry],
    docs: List[DocumentChunk],
) -> str:
    mem_block = (
        "\n".join(f"[M{i+1}] Topic: {m.topic_summary} | Context: {m.raw_dialogue}" for i, m in enumerate(memories))
        or "None"
    )
    doc_block = (
        "\n".join(f"[D{i+1}] ({d.title}) {d.text}" for i, d in enumerate(docs))
        or "None"
    )
    hist_block = (
        "\n".join(f"User: {u}\nAssistant: {a}" for u, a in session_turns[-6:])
        or "None"
    )
    return (
        f"Relevant User Memories:\n{mem_block}\n\n"
        f"Direct Document Knowledge:\n{doc_block}\n\n"
        f"Current MSC Session:\n{hist_block}\n\n"
        f"User: {user_query}\nAssistant:"
    )

T = TypeVar("T")

class PacingRateLimiter:
    """
    Enforces a minimum delay between API calls and retries rate-limit (429) errors
    with exponential backoff + jitter for free-tier API usage.
    """

    def __init__(
        self,
        min_interval_sec: float = 4.0,  # e.g., ~15 RPM -> >= 4.0s spacing
        max_retries: int = 5,
        base_backoff_sec: float = 5.0,
        max_backoff_sec: float = 60.0,
    ):
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self.max_backoff_sec = max_backoff_sec
        self._last_call_ts: float = 0.0

    def _wait_for_slot(self):
        if self.min_interval_sec <= 0.0:
            return
        now = time.monotonic()
        elapsed = now - self._last_call_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        return (
            status == 429
            or "429" in msg
            or "rate limit" in msg
            or "resource_exhausted" in msg
            or "quota" in msg
            or "too many requests" in msg
        )

    def call(self, fn: Callable[[], T]) -> T:
        attempt = 0
        while True:
            self._wait_for_slot()
            self._last_call_ts = time.monotonic()
            try:
                return fn()
            except Exception as exc:
                if not self._is_rate_limit_error(exc) or attempt >= self.max_retries:
                    raise
                exp_delay = min(self.max_backoff_sec, self.base_backoff_sec * (2 ** attempt))
                jitter = random.uniform(0.0, 0.35 * exp_delay)
                sleep_for = exp_delay + jitter
                print(
                    f"[RateLimit] 429/quota hit (attempt {attempt + 1}/{self.max_retries}). "
                    f"Sleeping {sleep_for:.1f}s..."
                )
                time.sleep(sleep_for)
                attempt += 1

class Gemini36FlashBackend:
    """`gemini-3.6-flash` wrapper guarded by PacingRateLimiter."""

    def __init__(
        self,
        model: str = "gemini-3.6-flash",
        rate_limiter: Optional[PacingRateLimiter] = None,
    ):
        load_dotenv()
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model = model
        self.limiter = rate_limiter or PacingRateLimiter(min_interval_sec=4.0)

    def _generate_json(self, prompt: str, response_schema: dict) -> dict:
        def _op():
            cfg = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema,
            )
            resp = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=cfg,
            )
            return json.loads(resp.text or "{}")

        return self.limiter.call(_op)

    def generate_and_cite(self, prompt: str, num_memories: int) -> Tuple[str, List[int]]:
        if num_memories <= 0:
            def _plain_op():
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )
                return (resp.text or "").strip()

            return self.limiter.call(_plain_op), []

        schema = {
            "type": "OBJECT",
            "properties": {
                "response": {"type": "STRING"},
                "cited_memory_indices": {
                    "type": "ARRAY",
                    "items": {"type": "INTEGER"},
                },
            },
            "required": ["response", "cited_memory_indices"],
        }
        instruction = (
            f"{prompt}\n\n"
            "Instructions:\n"
            "1. Provide a clear, personalized `response`.\n"
            f"2. In `cited_memory_indices`, list ONLY 0-based indices in [0, {num_memories - 1}] "
            "of memories [M1..MM] that actually helped shape your response."
        )
        data = self._generate_json(instruction, schema)
        response_text = str(data.get("response", "")).strip()
        raw_indices = data.get("cited_memory_indices", [])
        valid = sorted({
            int(idx) for idx in raw_indices
            if isinstance(idx, (int, float, str))
            and str(idx).lstrip("-").isdigit()
            and 0 <= int(idx) < num_memories
        })
        return response_text, valid

    def extract_topics(self, session_turns: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        if not session_turns:
            return []
        transcript = "\n".join(
            f"Turn {i+1} User: {u}\nTurn {i+1} Assistant: {a}"
            for i, (u, a) in enumerate(session_turns)
        )
        schema = {
            "type": "OBJECT",
            "properties": {
                "memories": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "topic_summary": {"type": "STRING"},
                            "raw_dialogue": {"type": "STRING"},
                        },
                        "required": ["topic_summary", "raw_dialogue"],
                    },
                }
            },
            "required": ["memories"],
        }
        prompt = (
            "Extract distinct user facts, preferences, or ongoing threads from this MSC session.\n"
            "Return each item with a concise `topic_summary` and supporting `raw_dialogue`.\n\n"
            f"Session Transcript:\n{transcript}"
        )
        data = self._generate_json(prompt, schema)
        pairs: List[Tuple[str, str]] = []
        for item in data.get("memories", []):
            topic = str(item.get("topic_summary", "")).strip()
            seg = str(item.get("raw_dialogue", "")).strip()
            if topic and seg:
                pairs.append((topic, seg))
        return pairs

    def merge_decision(
        self, new_topic: str, new_dialogue: str, existing_entry
    ) -> Optional[str]:
        schema = {
            "type": "OBJECT",
            "properties": {
                "should_merge": {"type": "BOOLEAN"},
                "merged_topic_summary": {"type": "STRING"},
            },
            "required": ["should_merge", "merged_topic_summary"],
        }
        prompt = (
            "Decide whether the new memory topic should merge with an existing memory entry.\n"
            f"Existing Topic: {existing_entry.topic_summary}\n"
            f"Existing Context Excerpt: {existing_entry.raw_dialogue[-400:]}\n\n"
            f"New Topic: {new_topic}\n"
            f"New Context Excerpt: {new_dialogue[-400:]}\n\n"
            "If they cover the same topic or preference, set `should_merge=true` and provide "
            "`merged_topic_summary`; otherwise set `should_merge=false`."
        )
        data = self._generate_json(prompt, schema)
        if bool(data.get("should_merge", False)):
            return str(data.get("merged_topic_summary", "")).strip() or existing_entry.topic_summary
        return None

class CitationResponse(BaseModel):
    response: str = Field(description="Helpful, personalized assistant response.")
    cited_memory_indices: List[int] = Field(
        default_factory=list,
        description="0-based indices of memories that genuinely helped generate the response.",
    )


class ExtractedMemoryItem(BaseModel):
    topic_summary: str
    raw_dialogue: str


class ExtractedMemoriesPayload(BaseModel):
    memories: List[ExtractedMemoryItem] = Field(default_factory=list)


class MergeDecisionPayload(BaseModel):
    should_merge: bool
    merged_topic_summary: str = ""


class GPT6LunaBackend:
    """`gpt-6-luna` wrapper guarded by PacingRateLimiter."""

    def __init__(
        self,
        model: str = "gpt-6-luna",
        reasoning_effort: str = "low",
        rate_limiter: Optional[PacingRateLimiter] = None,
    ):
        load_dotenv()
        self.client = OpenAI(api_key=os.environ["GPT_API_KEY"])
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.limiter = rate_limiter or PacingRateLimiter(min_interval_sec=4.0)

    def _parse(self, prompt: str, schema_cls: type[BaseModel]):
        def _op():
            kwargs = {"model": self.model, "input": prompt, "text_format": schema_cls}
            if self.reasoning_effort:
                kwargs["reasoning"] = {"effort": self.reasoning_effort}
            resp = self.client.responses.parse(**kwargs)
            if resp.output_parsed is not None:
                return resp.output_parsed
            raw = getattr(resp, "output_text", "") or "{}"
            return schema_cls.model_validate(json.loads(raw))

        return self.limiter.call(_op)

    def generate_and_cite(self, prompt: str, num_memories: int) -> Tuple[str, List[int]]:
        if num_memories <= 0:
            def _plain_op():
                kwargs = {"model": self.model, "input": prompt}
                if self.reasoning_effort:
                    kwargs["reasoning"] = {"effort": self.reasoning_effort}
                resp = self.client.responses.create(**kwargs)
                return (getattr(resp, "output_text", "") or "").strip()

            text = self.limiter.call(_plain_op)
            return text, []

        instruction = (
            f"{prompt}\n\n"
            "Instructions:\n"
            "1. Provide a clear, personalized `response`.\n"
            f"2. In `cited_memory_indices`, list ONLY 0-based indices in [0, {num_memories - 1}] "
            "of memories [M1..MM] that actually helped shape your response."
        )
        parsed: CitationResponse = self._parse(instruction, CitationResponse)
        valid = sorted({
            int(i) for i in parsed.cited_memory_indices
            if 0 <= int(i) < num_memories
        })
        return parsed.response.strip(), valid

    def extract_topics(self, session_turns: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        if not session_turns:
            return []
        transcript = "\n".join(
            f"Turn {i+1} User: {u}\nTurn {i+1} Assistant: {a}"
            for i, (u, a) in enumerate(session_turns)
        )
        prompt = (
            "Extract distinct user facts, preferences, or ongoing threads from this MSC session.\n"
            "Return each item with a concise `topic_summary` and supporting `raw_dialogue`.\n\n"
            f"Session Transcript:\n{transcript}"
        )
        parsed: ExtractedMemoriesPayload = self._parse(prompt, ExtractedMemoriesPayload)
        return [
            (m.topic_summary.strip(), m.raw_dialogue.strip())
            for m in parsed.memories
            if m.topic_summary.strip() and m.raw_dialogue.strip()
        ]

    def merge_decision(
        self, new_topic: str, new_dialogue: str, existing_entry
    ) -> Optional[str]:
        prompt = (
            "Decide whether the new memory topic should merge with an existing memory entry.\n"
            f"Existing Topic: {existing_entry.topic_summary}\n"
            f"Existing Context Excerpt: {existing_entry.raw_dialogue[-400:]}\n\n"
            f"New Topic: {new_topic}\n"
            f"New Context Excerpt: {new_dialogue[-400:]}\n\n"
            "If they cover the same topic or preference, set `should_merge=true` and provide "
            "`merged_topic_summary`; otherwise set `should_merge=false`."
        )
        parsed: MergeDecisionPayload = self._parse(prompt, MergeDecisionPayload)
        if parsed.should_merge:
            return parsed.merged_topic_summary.strip() or existing_entry.topic_summary
        return None

def run_msc_combined_pipeline(
    msc_records: List[Dict[str, Any]],
    doc_store: DirectDocumentStore,
    embed_fn: Callable[[List[str]], torch.Tensor],
    llm: Any,
    llm_name: str,
    infusion_mode: str,  # "shallow" | "semi_deep" | "deep"
    history_session_count: int = 1000,
    top_k: int = 20,
    top_m: int = 5,
    doc_top_k: int = 3,
    lr: float = 1e-3,
    tau: float = 0.5,
    baseline: float = 0.5,
):
    history_sessions, eval_sessions = load_msc_sessions_from_records(
        msc_records, history_session_count=history_session_count
    )

    memory_bank = RMMMemoryBank(embed_fn=embed_fn)
    embed_dim = embed_fn(["dim check"]).size(-1)
    reranker = RMMReranker(embed_dim=embed_dim)
    optimizer = torch.optim.AdamW(reranker.parameters(), lr=lr)
    doc_gate = SemiDeepDocGate(state_dim=embed_dim, doc_dim=embed_dim)

    # Prospective Reflection over first 1,000 MSC sessions
    for sess in history_sessions:
        memory_bank.prospective_reflection(
            sess, llm.extract_topics, llm.merge_decision
        )

    bucket_logs: Dict[str, List[Dict]] = {"early": [], "middle": [], "late": []}

    for s_idx, session in enumerate(eval_sessions):
        active_turns: List[Tuple[str, str]] = []
        total_turns = len(session)

        for t_idx, (user_query, gold_ans) in enumerate(session):
            q_emb = embed_fn([user_query])[0]

            # Retrieve Top-K memories + direct document passages
            cand_memories = memory_bank.retrieve_top_k(q_emb, top_k=top_k)
            retrieved_docs = doc_store.retrieve(q_emb, top_k=doc_top_k)

            # Rerank memories to Top-M via Gumbel sampling
            selected_memories: List[MemoryEntry] = []
            sel_log_probs: Optional[torch.Tensor] = None
            if cand_memories:
                cand_embs = torch.stack([m.embedding for m in cand_memories], dim=0)
                scores = reranker(q_emb, cand_embs)
                top_idx, sel_log_probs = reranker.sample_top_m(scores, top_m=top_m, tau=tau)
                selected_memories = [cand_memories[i] for i in top_idx]

            # Shallow prompt infusion + optional Semi-Deep state fusion
            prompt = build_msc_prompt(user_query, active_turns, selected_memories, retrieved_docs)
            if infusion_mode == "semi_deep" and retrieved_docs:
                doc_embs = torch.stack([d.embedding for d in retrieved_docs], dim=0)
                _ = doc_gate(q_emb, doc_embs)

            # Retrospective Reflection: generate + cite -> REINFORCE update
            pred_ans, cited_idx = llm.generate_and_cite(prompt, len(selected_memories))
            rl_loss = 0.0
            if selected_memories and sel_log_probs is not None:
                cited_set = set(cited_idx)
                rewards = torch.tensor(
                    [1.0 if i in cited_set else -1.0 for i in range(len(selected_memories))],
                    dtype=torch.float32,
                )
                rl_loss = reinforce_update(optimizer, sel_log_probs, rewards, baseline=baseline)

            active_turns.append((user_query, pred_ans))
            bucket = get_turn_bucket(t_idx, total_turns)
            bucket_logs[bucket].append({
                "llm_name": llm_name,
                "infusion_mode": infusion_mode,
                "session": s_idx,
                "turn": t_idx,
                "cited_count": len(cited_idx),
                "rl_loss": rl_loss,
                "prediction": pred_ans,
                "gold": gold_ans,
            })

        # Prospective Reflection at session end
        memory_bank.prospective_reflection(
            active_turns, llm.extract_topics, llm.merge_decision
        )

    return bucket_logs, memory_bank

def build_minilm_embed_fn(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: Optional[str] = None,
    batch_size: int = 64,
):
    """Returns a normalized float32 embedding function [N, 384] using all-MiniLM-L6-v2."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer(model_name, device=device)

    def embed_fn(texts: List[str]) -> torch.Tensor:
        if not texts:
            return torch.empty((0, 384), dtype=torch.float32)
        embs = encoder.encode(
            texts,
            batch_size=batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embs.detach().cpu().to(torch.float32)

    return embed_fn


def ensure_parlai_msc_dir(custom_dir: Optional[str] = None) -> Path:
    """
    Finds the ParlAI MSC dialogue directory (`msc_dialogue`), or triggers ParlAI's
    built-in MSC download if it is not yet cached locally.
    """
    search_roots = []
    if custom_dir:
        search_roots.append(Path(custom_dir))
    search_roots.extend([
        Path.home() / ".parlai" / "data" / "msc" / "msc" / "msc_dialogue",
        Path.home() / "ParlAI" / "data" / "msc" / "msc" / "msc_dialogue",
        Path("data") / "msc" / "msc" / "msc_dialogue",
    ])

    for root in search_roots:
        if root.exists() and any(root.glob("session_*")):
            return root

    # Trigger ParlAI's official MSC task download if not present
    from parlai.core.params import ParlaiParser
    from parlai.tasks.msc.build import build

    parser = ParlaiParser(False, False)
    opt = parser.parse_args([])
    build(opt)

    datapath = Path(opt["datapath"]) / "msc" / "msc" / "msc_dialogue"
    if datapath.exists():
        return datapath
    raise FileNotFoundError(f"Could not locate ParlAI msc_dialogue files under {datapath}")


def load_parlai_msc_sessions(
    split: str = "train",  # "train" | "valid" | "test"
    session_levels: Tuple[int, ...] = (1, 2, 3, 4, 5),
    history_session_count: int = 1000,
    max_sessions: Optional[int] = None,
    msc_dialogue_dir: Optional[str] = None,
) -> Tuple[List[List[Tuple[str, str]]], List[List[Tuple[str, str]]]]:
    """
    Reads ParlAI's official MSC JSONL files (`session_{k}/{split}.txt`) and returns:
      - history_sessions: first `history_session_count` sessions (default 1,000)
      - eval_sessions: remaining sessions
    """
    base_dir = ensure_parlai_msc_dir(msc_dialogue_dir)
    sessions: List[List[Tuple[str, str]]] = []

    for lvl in session_levels:
        file_path = base_dir / f"session_{lvl}" / f"{split}.txt"
        if not file_path.exists():
            continue

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record: Dict[str, Any] = json.loads(line)

                # Optionally include prior context dialogs if desired, or read the current session's `dialog`
                dialog = record.get("dialog", [])
                utterances = [
                    str(turn.get("text", "")).strip()
                    for turn in dialog
                    if isinstance(turn, dict) and str(turn.get("text", "")).strip()
                ]
                pairs = [
                    (utterances[i], utterances[i + 1])
                    for i in range(0, len(utterances) - 1, 2)
                ]
                if pairs:
                    sessions.append(pairs)

                if max_sessions is not None and len(sessions) >= max_sessions:
                    break

        if max_sessions is not None and len(sessions) >= max_sessions:
            break

    history_sessions = sessions[:history_session_count]
    eval_sessions = sessions[history_session_count:]
    return history_sessions, eval_sessions

if __name__ == "__main__":
    embed_fn = build_minilm_embed_fn()

    # Load official ParlAI MSC sessions (first 1,000 = chat history, rest = evaluation)
    history_sessions, eval_sessions = load_parlai_msc_sessions(
        split="train",
        session_levels=(1, 2, 3, 4, 5),
        history_session_count=1000,
        max_sessions=1050,  # Cap during testing; set to None for full dataset
    )
    print(f"ParlAI MSC loaded -> History: {len(history_sessions)} | Eval: {len(eval_sessions)}")

    msc_records = [{"turns": s} for s in (history_sessions + eval_sessions)]

    doc_store = DirectDocumentStore(embed_fn=embed_fn)
    doc_store.add_documents([
        {
            "id": "msc_ext_doc_1",
            "title": "Lifestyle & Hobby Reference",
            "text": "Consistent weekly practice, outdoor exercise, and balanced meal prep improve long-term routines.",
        }
    ])

    # chat-gpt limiter
    gpt_limiter = PacingRateLimiter(
      min_interval_sec=6.0,
      max_retries=5,
      base_backoff_sec=6.0,
      max_backoff_sec=60.0,
    )
    # chat-gpt with shallow knowledge infusion
    gpt1 = GPT6LunaBackend(model="gpt-6-luna", reasoning_effort="low", rate_limiter=gpt_limiter)
    bucket_logs, mem_bank = run_msc_combined_pipeline(
        msc_records=msc_records,
        doc_store=doc_store,
        embed_fn=embed_fn,
        llm=gpt1,
        llm_name="gpt-6-luna",
        infusion_mode="shallow",
        history_session_count=min(50, len(history_sessions)),
    )
    print("RMM MemoryBank entries:", len(mem_bank.entries))
    print("Bucket turn counts:", {k: len(v) for k, v in bucket_logs.items()})
    # chat-gpt with semi-deep knowledge infusion
    gpt2 = GPT6LunaBackend(model="gpt-6-luna", reasoning_effort="low", rate_limiter=gpt_limiter)
    bucket_logs, mem_bank = run_msc_combined_pipeline(
        msc_records=msc_records,
        doc_store=doc_store,
        embed_fn=embed_fn,
        llm=gpt2,
        llm_name="gpt-6-luna",
        infusion_mode="semi_deep",
        history_session_count=min(50, len(history_sessions)),
    )
    print("RMM MemoryBank entries:", len(mem_bank.entries))
    print("Bucket turn counts:", {k: len(v) for k, v in bucket_logs.items()})
    # chat-gpt with deep knowledge infusion
    gpt3 = GPT6LunaBackend(model="gpt-6-luna", reasoning_effort="low", rate_limiter=gpt_limiter)
    bucket_logs, mem_bank = run_msc_combined_pipeline(
        msc_records=msc_records,
        doc_store=doc_store,
        embed_fn=embed_fn,
        llm=gpt3,
        llm_name="gpt-6-luna",
        infusion_mode="deep",
        history_session_count=min(50, len(history_sessions)),
    )
    print("RMM MemoryBank entries:", len(mem_bank.entries))
    print("Bucket turn counts:", {k: len(v) for k, v in bucket_logs.items()})

    # gemini limiter
    gemini_limiter = PacingRateLimiter(
      min_interval_sec=6.0,   # Conservative ~10 RPM starting point; adjust to your AI Studio limit
      max_retries=5,
      base_backoff_sec=6.0,
      max_backoff_sec=60.0,
    )
    # gemini with shallow knowledge infusion
    gemini = Gemini36FlashBackend(model="gemini-3.6-flash", rate_limiter=gemini_limiter)
    gemini_logs, gemini_bank = run_msc_combined_pipeline(
        msc_records=msc_records,
        doc_store=doc_store,
        embed_fn=embed_fn,
        llm=gemini,
        llm_name="gemini-3.6-flash",
        infusion_mode="shallow",
        history_session_count=min(1000, len(history_sessions)),
    )
    print("RMM MemoryBank entries:", len(gemini_bank.entries))
    print("Bucket turn counts:", {k: len(v) for k, v in gemini_logs.items()})