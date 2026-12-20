from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from parlai.core.params import ParlaiParser
from parlai.tasks.msc.build import build
from openai import OpenAI
from google import genai
from google.genai import types
from types import SimpleNamespace
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

T = TypeVar("T")
Turn = Tuple[str, str]  # (Speaker 1 utterance, Speaker 2 reply to predict)

DEFAULT_MODEL_OPENAI = os.getenv("OPENAI_MODEL", "gpt-6-luna")
DEFAULT_MODEL_GEMINI = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

EXTRACT_PROMPT_VERSION = "v1"  # bump to invalidate the extraction cache
MEMORY_CONTEXT_CHARS = 700
MAX_TOPIC_CHARS = 300

@dataclass
class Conversation:
    conv_id: str
    level: int                 # MSC session number being evaluated (2..5)
    previous: List[List[Turn]]  # earlier sessions of this conversation
    turns: List[Turn]          # the session to evaluate


def _utterances(dialog: Any) -> List[str]:
    out = []
    for t in dialog or []:
        text = t.get("text", "") if isinstance(t, dict) else str(t)
        text = str(text).strip()
        if text:
            out.append(text)
    return out


def _pairs(dialog: Any) -> List[Turn]:
    u = _utterances(dialog)
    return [(u[i], u[i + 1]) for i in range(0, len(u) - 1, 2)]


def find_msc_dir(custom_dir: Optional[str] = None) -> Path:
    roots: List[Path] = []
    if custom_dir:
        roots.append(Path(custom_dir))
    if os.getenv("PARLAI_DATAPATH"):
        roots.append(Path(os.environ["PARLAI_DATAPATH"]) / "msc" / "msc" / "msc_dialogue")
    roots += [
        Path.home() / ".parlai" / "data" / "msc" / "msc" / "msc_dialogue",
        Path.home() / "ParlAI" / "data" / "msc" / "msc" / "msc_dialogue",
        Path("data") / "msc" / "msc" / "msc_dialogue",
    ]
    for r in roots:
        if r.exists() and any(r.glob("session_*")):
            return r
    opt = ParlaiParser(False, False).parse_args([])
    build(opt)
    p = Path(opt["datapath"]) / "msc" / "msc" / "msc_dialogue"
    if p.exists():
        return p
    raise FileNotFoundError(f"Could not locate MSC dialogue files (looked in {p})")


def load_conversations(split: str, levels: Tuple[int, ...], msc_dir: Optional[str]) -> List[Conversation]:
    base = find_msc_dir(msc_dir)
    convs: List[Conversation] = []
    first_keys: Optional[List[str]] = None
    for lvl in levels:
        fp = base / f"session_{lvl}" / f"{split}.txt"
        if not fp.exists():
            print(f"[Warning] Missing MSC file: {fp}")
            continue
        with open(fp, "r", encoding="utf-8") as f:
            for ln, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if first_keys is None:
                    first_keys = sorted(rec.keys())
                turns = _pairs(rec.get("dialog"))
                previous = []
                for p in rec.get("previous_dialogs") or []:
                    pp = _pairs(p.get("dialog") if isinstance(p, dict) else p)
                    if pp:
                        previous.append(pp)
                if turns and previous:
                    convs.append(Conversation(f"s{lvl}_{split}_{ln}", lvl, previous, turns))
    if not convs:
        raise RuntimeError(
            "No MSC records with usable 'previous_dialogs' were found. "
            f"Record keys seen in the first file: {first_keys}. "
            "Check --msc-dir / --levels (levels 2-5 contain earlier sessions)."
        )
    return convs


def select_eval_conversations(
    convs: List[Conversation], n: int, seed: int, levels: Tuple[int, ...], max_turns: Optional[int]
) -> List[Conversation]:
    """Deterministic, level-stratified sample so every provider/mode sees identical turns."""
    rng = random.Random(seed)
    per_level = math.ceil(n / max(1, len(levels)))
    chosen: List[Conversation] = []
    for lvl in levels:
        pool = sorted([c for c in convs if c.level == lvl], key=lambda c: c.conv_id)
        rng.shuffle(pool)
        chosen += pool[:per_level]
    chosen = chosen[:n]
    if max_turns:
        chosen = [Conversation(c.conv_id, c.level, c.previous, c.turns[:max_turns]) for c in chosen]
    return chosen


def get_turn_bucket(turn_idx: int, total_turns: int) -> str:
    frac = (turn_idx + 1) / max(total_turns, 1)
    return "early" if frac <= 1 / 3 else "middle" if frac <= 2 / 3 else "late"


def flatten_history(previous: List[List[Turn]]) -> Tuple[List[Turn], str]:
    turns: List[Turn] = []
    lines: List[str] = []
    for s_i, sess in enumerate(previous):
        lines.append(f"=== Earlier session {s_i + 1} ===")
        for u, a in sess:
            tid = len(turns)
            lines.append(f"[T{tid}] Speaker 1: {u}\n[T{tid}] Speaker 2: {a}")
            turns.append((u, a))
    return turns, "\n".join(lines)

def build_minilm_embed_fn(model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Embeddings] Loading {model_name} on {device}")
    enc = SentenceTransformer(model_name, device=device)

    def embed_fn(texts: List[str]) -> torch.Tensor:
        if not texts:
            return torch.empty((0, 384), dtype=torch.float32)
        e = enc.encode(texts, batch_size=batch_size, convert_to_tensor=True,
                       normalize_embeddings=True, show_progress_bar=False)
        return e.detach().cpu().to(torch.float32).clone()

    return embed_fn


_TOK = re.compile(r"[a-z0-9']+")


def _toks(s: str) -> List[str]:
    return _TOK.findall(s.lower())


def token_f1(pred: str, gold: str) -> float:
    p, g = _toks(pred), _toks(gold)
    if not p or not g:
        return 0.0
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def rouge_l_f1(pred: str, gold: str) -> float:
    p, g = _toks(pred), _toks(gold)
    if not p or not g:
        return 0.0
    prev = [0] * (len(g) + 1)
    for i in range(1, len(p) + 1):
        cur = [0] * (len(g) + 1)
        for j in range(1, len(g) + 1):
            cur[j] = prev[j - 1] + 1 if p[i - 1] == g[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    pr, rc = lcs / len(p), lcs / len(g)
    return 2 * pr * rc / (pr + rc)

@dataclass
class DocumentChunk:
    doc_id: str
    title: str
    text: str
    embedding: torch.Tensor


class DirectDocumentStore:
    """Raw passages, embedded locally and retrieved by cosine similarity (with a relevance floor)."""

    def __init__(self, embed_fn: Callable[[List[str]], torch.Tensor],
                 chunks: Optional[List[DocumentChunk]] = None):
        self.embed_fn = embed_fn
        self.chunks: List[DocumentChunk] = list(chunks or [])

    def add_documents(self, docs: List[Dict[str, str]], chunk_words: int = 120, overlap: int = 20):
        texts, meta = [], []
        step = max(1, chunk_words - overlap)
        for d in docs:
            words = d["text"].split()
            for i in range(0, max(len(words), 1), step):
                snippet = " ".join(words[i:i + chunk_words]).strip()
                if snippet:
                    texts.append(snippet)
                    meta.append((d["id"], d.get("title", d["id"])))
        if not texts:
            return
        embs = self.embed_fn(texts)
        for (doc_id, title), snip, e in zip(meta, texts, embs):
            self.chunks.append(DocumentChunk(doc_id, title, snip, e.detach()))

    def retrieve(self, query_emb: torch.Tensor, top_k: int = 3, min_similarity: float = 0.25) -> List[DocumentChunk]:
        if not self.chunks:
            return []
        bank = torch.stack([c.embedding for c in self.chunks])
        sims = (F.normalize(query_emb.detach().unsqueeze(0), dim=-1) @ F.normalize(bank, dim=-1).T).squeeze(0)
        vals, idx = torch.topk(sims, k=min(top_k, len(self.chunks)))
        return [self.chunks[i] for v, i in zip(vals.tolist(), idx.tolist()) if v >= min_similarity]


def conversation_documents(conv: Conversation) -> List[Dict[str, str]]:
    """Each earlier MSC session becomes one raw-text document (no summerization, no LLM)."""
    docs = []
    for k, sess in enumerate(conv.previous):
        text = "\n".join(f"Speaker 1: {u}\nSpeaker 2: {a}" for u, a in sess)
        docs.append({"id": f"{conv.conv_id}_prev{k + 1}", "title": f"Earlier session {k + 1}", "text": text})
    return docs

@dataclass
class MemoryEntry:
    topic_summary: str
    raw_dialogue: str
    embedding: torch.Tensor


class RMMMemoryBank:
    def __init__(self, embed_fn: Callable[[List[str]], torch.Tensor], merge_threshold: float = 0.78):
        self.embed_fn = embed_fn
        self.merge_threshold = merge_threshold
        self.entries: List[MemoryEntry] = []

    def retrieve_top_k(self, query_emb: torch.Tensor, top_k: int = 20) -> List[MemoryEntry]:
        if not self.entries:
            return []
        with torch.no_grad():
            bank = torch.stack([e.embedding for e in self.entries])
            sims = (F.normalize(query_emb.detach().unsqueeze(0), dim=-1) @ F.normalize(bank, dim=-1).T).squeeze(0)
            idx = torch.topk(sims, k=min(top_k, len(self.entries))).indices.tolist()
        return [self.entries[i] for i in idx]

    def add_or_merge(self, topic: str, raw: str, emb: torch.Tensor):
        if self.entries:
            bank = torch.stack([e.embedding for e in self.entries])
            sims = (F.normalize(emb.unsqueeze(0), dim=-1) @ F.normalize(bank, dim=-1).T).squeeze(0)
            best = int(torch.argmax(sims))
            if float(sims[best]) >= self.merge_threshold:  # local merge, no LLM call
                t = self.entries[best]
                t.raw_dialogue += "\n---\n" + raw
                if topic.lower() not in t.topic_summary.lower():
                    t.topic_summary = (t.topic_summary + "; " + topic)[:MAX_TOPIC_CHARS]
                t.embedding = self.embed_fn([t.topic_summary])[0].detach()
                return
        self.entries.append(MemoryEntry(topic, raw, emb.detach()))

    def __len__(self):
        return len(self.entries)


def build_memory(conv: Conversation, bank: RMMMemoryBank, llm: "LLMBackend", cache_dir: Path) -> None:
    turns, transcript = flatten_history(conv.previous)
    key = hashlib.sha1((EXTRACT_PROMPT_VERSION + transcript).encode()).hexdigest()
    cache_file = cache_dir / f"{key}.json"
    if cache_file.exists():
        extracted = json.loads(cache_file.read_text())
    else:
        extracted = llm.extract_topics(transcript)  # memory-building API call (once)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(extracted))
    items = []
    for item in extracted:
        ids = sorted({i for i in item["turn_ids"] if 0 <= i < len(turns)})
        if item["topic_summary"].strip() and ids:
            raw = "\n".join(f"Speaker 1: {turns[i][0]}\nSpeaker 2: {turns[i][1]}" for i in ids)
            items.append((item["topic_summary"].strip()[:MAX_TOPIC_CHARS], raw))
    if not items:
        return
    embs = bank.embed_fn([t for t, _ in items])
    for (topic, raw), e in zip(items, embs):
        bank.add_or_merge(topic, raw, e)


def extraction_cached(conv: Conversation, cache_dir: Path) -> bool:
    _, transcript = flatten_history(conv.previous)
    key = hashlib.sha1((EXTRACT_PROMPT_VERSION + transcript).encode()).hexdigest()
    return (cache_dir / f"{key}.json").exists()

class RMMReranker(nn.Module):
    """
    score = sim_scale * cos(q, m) + learned residual.
    The residual head is zero-initialised, so at step 0 the reranker reproduces the retriever's
    ordering and RL only has to learn corrections (a random-init scorer would pick memories
    arbitrarily during the few dozen updates a rate-limited run can afford).
    """

    def __init__(self, dim: int, hidden: int = 256, sim_scale: float = 10.0):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.m_proj = nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.score_head = nn.Linear(dim, 1)
        nn.init.zeros_(self.score_head.weight)
        nn.init.zeros_(self.score_head.bias)
        self.sim_scale = sim_scale

    def forward(self, q: torch.Tensor, cands: torch.Tensor) -> torch.Tensor:
        sim = F.normalize(cands, dim=-1) @ F.normalize(q, dim=-1)
        qq = self.q_proj(q).unsqueeze(0).expand(cands.size(0), -1)
        m = self.m_proj(cands)
        h = m + qq + self.mlp(m + qq)
        return self.sim_scale * sim + self.score_head(h).squeeze(-1)

    @staticmethod
    def sample_top_m(scores: torch.Tensor, top_m: int = 5, tau: float = 0.5) -> Tuple[List[int], torch.Tensor]:
        """
        Gumbel-top-k sampling without replacement (= Plackett-Luce sampling) and the
        matching log-probabilities, so REINFORCE differentiates log pi(selection),
        not the log-softmax of a noise-perturbed score.
        """
        logits = scores / max(tau, 1e-6)
        m = min(top_m, logits.numel())
        u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        idx = torch.topk(logits.detach() + gumbel, k=m).indices.tolist()
        mask = torch.zeros_like(logits, dtype=torch.bool)
        lps = []
        for i in idx:
            lps.append(F.log_softmax(logits.masked_fill(mask, float("-inf")), dim=-1)[i])
            mask = mask.clone()  # never mutate a mask autograd has saved
            mask[i] = True
        return idx, torch.stack(lps)


def calculate_local_rewards(query_emb: torch.Tensor, memories: List[MemoryEntry], cited: List[int],
                            citation_weight: float = 0.6, relevance_weight: float = 0.4) -> torch.Tensor:
    """+/-1 for cited / not cited (from the single generation call) blended with cosine relevance."""
    if not memories:
        return torch.empty(0)
    cited_set = set(cited)
    bank = torch.stack([m.embedding for m in memories])
    sims = (F.normalize(query_emb.detach().unsqueeze(0), dim=-1) @ F.normalize(bank, dim=-1).T).squeeze(0)
    cit = torch.tensor([1.0 if i in cited_set else -1.0 for i in range(len(memories))])
    return citation_weight * cit + relevance_weight * sims.clamp(-1, 1)


def reinforce_update(optimizer: torch.optim.Optimizer, log_probs: torch.Tensor, rewards: torch.Tensor,
                     baseline: float = 0.0) -> float:
    if log_probs.numel() == 0:
        return 0.0
    loss = -(log_probs * (rewards - baseline).detach()).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())


class SemiDeepDocGate(nn.Module):
    """
    Fuses mean retrieved-document embedding into the query representation.
    Zero-initialised projection => starts as the identity (same as 'shallow'); it is
    included in the optimizer and learns from the same REINFORCE signal as the reranker.
    Scope: retrieval/reranking representation only. The LLM still receives text.
    """

    def __init__(self, state_dim: int, doc_dim: int):
        super().__init__()
        self.doc_proj = nn.Linear(doc_dim, state_dim)
        nn.init.zeros_(self.doc_proj.weight)
        nn.init.zeros_(self.doc_proj.bias)
        self.gate = nn.Linear(state_dim * 2, state_dim)

    def forward(self, state: torch.Tensor, doc_embs: torch.Tensor) -> torch.Tensor:
        if doc_embs.numel() == 0:
            return state
        doc_vec = self.doc_proj(doc_embs.mean(dim=0))
        g = torch.sigmoid(self.gate(torch.cat([state, doc_vec], dim=-1)))
        return state + g * doc_vec

def build_prompt(user_query: str, history: List[Turn], memories: List[MemoryEntry],
                 docs: List[DocumentChunk], mode: str) -> str:
    mem = "\n".join(
        f"[M{i + 1}] {m.topic_summary} | Earlier dialogue: {m.raw_dialogue[-MEMORY_CONTEXT_CHARS:]}"
        for i, m in enumerate(memories)) or "None"
    hist = "\n".join(f"Speaker 1: {u}\nSpeaker 2: {a}" for u, a in history[-6:]) or "None"

    parts = [
        "You are Speaker 2 in an ongoing multi-session chat with Speaker 1. Reply as Speaker 2 would, "
        "in one or two short, natural, casual sentences, staying consistent with what earlier sessions "
        "established. Do not mention memories or documents explicitly.\n",
        f"Memories from earlier sessions:\n{mem}\n",
    ]
    if mode != "baseline":
        doc = "\n".join(f"[D{i + 1}] ({d.title}) {d.text}" for i, d in enumerate(docs)) or "None"
        parts.append(f"Reference passages:\n{doc}\n")
    if mode == "semi_deep":
        parts.append("Use the reference passages and the memories together when they are relevant.\n")
    elif mode == "deep":
        parts.append("Stay grounded: do not assert personal facts that are unsupported by the conversation, "
                     "memories or passages. If the context is insufficient, keep the reply general.\n")
    parts.append(f"Current session so far:\n{hist}\n")
    parts.append(f"Speaker 1: {user_query}\nSpeaker 2:")
    return "\n".join(parts)

class BudgetExceeded(RuntimeError):
    pass


class QuotaExhausted(RuntimeError):
    pass


class PacingRateLimiter:
    """Serialises requests, enforces a minimum interval, backs off with jitter, and caps total calls."""

    def __init__(self, min_interval_sec: float = 15.0, max_retries: int = 6, base_backoff_sec: float = 10.0,
                 max_backoff_sec: float = 180.0, max_calls: Optional[int] = None):
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self.max_backoff_sec = max_backoff_sec
        self.max_calls = max_calls
        self.calls_made = 0  # every attempt counts, including retries
        self._last = 0.0
        self._lock = Lock()

    @staticmethod
    def _text(exc: Exception) -> str:
        return str(exc).lower()

    @classmethod
    def _is_hard_quota(cls, exc: Exception) -> bool:
        m = cls._text(exc)
        return any(s in m for s in ("insufficient_quota", "perday", "per day", "daily limit", "billing"))

    @classmethod
    def _is_retryable(cls, exc: Exception) -> bool:
        m = cls._text(exc)
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        if status in (429, 500, 502, 503, 504):
            return True
        return any(s in m for s in ("429", "rate limit", "resource_exhausted", "too many requests", "quota",
                                    "503", "overloaded", "unavailable", "timeout", "timed out"))

    @staticmethod
    def _retry_after(exc: Exception) -> Optional[float]:
        for holder in (getattr(exc, "response", None), exc):
            headers = getattr(holder, "headers", None)
            if headers is not None and headers.get("Retry-After") is not None:
                try:
                    return max(0.0, float(headers.get("Retry-After")))
                except (TypeError, ValueError):
                    pass
        return None

    def call(self, fn: Callable[[], T]) -> T:
        with self._lock:
            attempt = 0
            while True:
                if self.max_calls is not None and self.calls_made >= self.max_calls:
                    raise BudgetExceeded(f"API call budget of {self.max_calls} reached.")
                wait = self.min_interval_sec - (time.monotonic() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
                self.calls_made += 1
                try:
                    return fn()
                except Exception as exc:
                    if self._is_hard_quota(exc):
                        raise QuotaExhausted(f"Quota/billing limit, retrying will not help: {exc}") from exc
                    if not self._is_retryable(exc) or attempt >= self.max_retries:
                        raise
                    ra = self._retry_after(exc)
                    delay = ra if ra is not None else min(self.max_backoff_sec, self.base_backoff_sec * 2 ** attempt)
                    if ra is None:
                        delay += random.uniform(0.0, 0.35 * delay)
                    print(f"[RateLimit] retry {attempt + 1}/{self.max_retries} in {delay:.1f}s")
                    time.sleep(delay)
                    attempt += 1

class CitationResponse(BaseModel):
    response: str
    cited_memories: List[int]


class MemoryItem(BaseModel):
    topic_summary: str
    turn_ids: List[int]


class ExtractionPayload(BaseModel):
    memories: List[MemoryItem]


class LLMBackend:
    name = "base"

    def __init__(self, limiter: PacingRateLimiter):
        self.limiter = limiter

    def _text(self, prompt: str) -> str:
        raise NotImplementedError

    def _json(self, prompt: str, schema: type) -> BaseModel:
        raise NotImplementedError

    def generate_and_cite(self, prompt: str, n_mem: int) -> Tuple[str, List[int], bool]:
        """One API call. Returns (reply, 0-based cited memory indices, failed_flag)."""
        if n_mem == 0:
            return self._text(prompt).strip(), [], False
        prompt += (
            "\n\nReturn JSON with two fields.\n"
            "response: your reply as Speaker 2.\n"
            f"cited_memories: the numbers N (from 1 to {n_mem}) of the [M N] memories you actually relied on. "
            "Leave empty if none. Do not cite a memory merely because it was provided."
        )
        try:
            p = self._json(prompt, CitationResponse)
        except ValueError:  # malformed/empty structured output: record a failure, keep the run alive
            return "", [], True
        cited = sorted({int(n) - 1 for n in p.cited_memories if 1 <= int(n) <= n_mem})
        return p.response.strip(), cited, False

    def extract_topics(self, transcript: str) -> List[Dict[str, Any]]:
        prompt = (
            "Below is the transcript of earlier chat sessions between Speaker 1 and Speaker 2. "
            "Turns are tagged [T<number>].\n"
            "Extract up to 15 distinct, useful memories about EITHER speaker: personal facts, preferences, "
            "ongoing plans, life events, relationships. Each memory needs a one-sentence topic_summary that "
            "names the speaker, and turn_ids listing the turn numbers where it appears.\n\n" + transcript
        )
        try:
            p = self._json(prompt, ExtractionPayload)
        except ValueError:
            return []
        return [{"topic_summary": m.topic_summary, "turn_ids": list(m.turn_ids)} for m in p.memories]


class OpenAIBackend(LLMBackend):
    def __init__(self, model: str, reasoning_effort: str, limiter: PacingRateLimiter):
        super().__init__(limiter)

        key = os.getenv("GPT_API_KEY")
        if not key:
            raise ValueError("Set GPT_API_KEY in .env")
        # max_retries=0: the SDK's hidden retries would bypass the limiter and silently multiply requests.
        self.client = OpenAI(api_key=key, max_retries=0)
        self.model, self.effort, self.name = model, reasoning_effort, "openai"

    def _kw(self, prompt: str) -> Dict[str, Any]:
        kw: Dict[str, Any] = {"model": self.model, "input": prompt}
        if self.effort:
            kw["reasoning"] = {"effort": self.effort}
        return kw

    def _text(self, prompt: str) -> str:
        return self.limiter.call(lambda: (self.client.responses.create(**self._kw(prompt)).output_text or ""))

    def _json(self, prompt: str, schema: type) -> BaseModel:
        def op():
            r = self.client.responses.parse(text_format=schema, **self._kw(prompt))
            return r.output_parsed if r.output_parsed is not None else schema.model_validate_json(r.output_text or "")
        return self.limiter.call(op)


class GeminiBackend(LLMBackend):
    def __init__(self, model: str, limiter: PacingRateLimiter):
        super().__init__(limiter)

        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("Set GEMINI_API_KEY in .env")
        self.client = genai.Client(api_key=key)
        self.model, self.name = model, "gemini"

    def _text(self, prompt: str) -> str:

        cfg = types.GenerateContentConfig(temperature=0.0)
        return self.limiter.call(
            lambda: (self.client.models.generate_content(model=self.model, contents=prompt, config=cfg).text or ""))

    def _json(self, prompt: str, schema: type) -> BaseModel:

        cfg = types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json",
                                          response_schema=schema)
        def op():
            r = self.client.models.generate_content(model=self.model, contents=prompt, config=cfg)
            return schema.model_validate_json(r.text or "")
        return self.limiter.call(op)


def make_backend(args: argparse.Namespace, limiter: PacingRateLimiter) -> Tuple[LLMBackend, str]:
    if args.provider == "openai":
        model = args.model or DEFAULT_MODEL_OPENAI
        return OpenAIBackend(model, args.reasoning_effort, limiter), model
    if args.provider == "gemini":
        model = args.model or DEFAULT_MODEL_GEMINI
        return GeminiBackend(model, limiter), model
    rate = 0.35
    return

def seed_all(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)


def run_mode(mode: str, convs: List[Conversation], llm: LLMBackend, embed_fn, base_doc_chunks: List[DocumentChunk],
             args: argparse.Namespace, tag: str, out_dir: Path, cache_dir: Path) -> List[Dict[str, Any]]:
    seed_all(args.seed)  # identical reranker init + sampling stream for every mode and provider
    dim = int(embed_fn(["dim"]).size(-1))
    reranker = RMMReranker(dim)
    gate = SemiDeepDocGate(dim, dim) if mode == "semi_deep" else None
    params = list(reranker.parameters()) + (list(gate.parameters()) if gate else [])
    optimizer = torch.optim.AdamW(params, lr=args.lr)

    jsonl = out_dir / f"{tag}_{mode}.jsonl"
    ckpt = out_dir / f"{tag}_{mode}.ckpt.pt"
    records: List[Dict[str, Any]] = []
    done: Dict[str, int] = {}
    if args.resume and jsonl.exists():
        records = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
        for r in records:
            done[r["conv_id"]] = done.get(r["conv_id"], 0) + 1
        # drop turns of a session that was interrupted part-way; that session is redone from turn 0
        expected = {c.conv_id: len(c.turns) for c in convs}
        records = [r for r in records if done[r["conv_id"]] >= expected.get(r["conv_id"], 10 ** 9)]
        done = {k: v for k, v in done.items() if v >= expected.get(k, 10 ** 9)}
        jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        if ckpt.exists():
            st = torch.load(ckpt, weights_only=False)
            reranker.load_state_dict(st["reranker"])
            if gate and st.get("gate"):
                gate.load_state_dict(st["gate"])
            optimizer.load_state_dict(st["opt"])
            torch.set_rng_state(st["rng"])
        print(f"[Resume] {tag}/{mode}: {len(done)} sessions already complete")
    elif jsonl.exists():
        jsonl.unlink()

    for s_i, conv in enumerate(convs):
        if done.get(conv.conv_id, 0) >= len(conv.turns):
            continue
        bank = RMMMemoryBank(embed_fn, args.merge_threshold)
        build_memory(conv, bank, llm, cache_dir)
        store = DirectDocumentStore(embed_fn, base_doc_chunks)
        if mode != "baseline":
            store.add_documents(conversation_documents(conv), chunk_words=args.doc_chunk_words)
        history: List[Turn] = []

        for t_i, (query, gold) in enumerate(conv.turns):
            q_emb = embed_fn([query])[0]
            docs = [] if mode == "baseline" else store.retrieve(q_emb, args.doc_top_k, args.doc_min_sim)

            retrieval_q = q_emb
            if gate is not None and docs:
                retrieval_q = gate(q_emb, torch.stack([d.embedding for d in docs]))

            cands = bank.retrieve_top_k(retrieval_q, args.top_k)
            selected: List[MemoryEntry] = []
            log_probs = None
            if cands:
                scores = reranker(retrieval_q, torch.stack([c.embedding for c in cands]))
                idx, log_probs = reranker.sample_top_m(scores, args.top_m, args.tau)
                selected = [cands[i] for i in idx]

            prompt = build_prompt(query, history, selected, docs, mode)
            pred, cited, failed = llm.generate_and_cite(prompt, len(selected))  # API call

            loss = 0.0
            if selected and log_probs is not None and not failed:
                rewards = calculate_local_rewards(retrieval_q, selected, cited)
                loss = reinforce_update(optimizer, log_probs, rewards, args.baseline)

            e = embed_fn([pred if pred else " ", gold])
            rec = {
                "provider": llm.name, "model": tag, "mode": mode, "conv_id": conv.conv_id, "level": conv.level,
                "turn": t_i, "n_turns": len(conv.turns), "bucket": get_turn_bucket(t_i, len(conv.turns)),
                "query": query, "prediction": pred, "gold": gold, "failed": failed,
                "n_memories": len(selected), "n_docs": len(docs), "cited_count": len(cited), "rl_loss": loss,
                "f1": token_f1(pred, gold), "rouge_l": rouge_l_f1(pred, gold),
                "emb_cos": float((e[0] * e[1]).sum()) if pred else 0.0,
            }
            records.append(rec)
            with open(jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            history.append((query, pred if args.free_running else gold))
            if t_i == len(conv.turns) - 1:  # one progress line per session keeps notebook output short
                print(f"[{tag}/{mode}] session {s_i + 1}/{len(convs)} done ({len(conv.turns)} turns) "
                      f"| API calls so far: {llm.limiter.calls_made}")

        torch.save({"reranker": reranker.state_dict(), "gate": gate.state_dict() if gate else None,
                    "opt": optimizer.state_dict(), "rng": torch.get_rng_state()}, ckpt)
    return records


def write_final(records: List[Dict[str, Any]], mode: str, tag: str, args: argparse.Namespace,
                llm: LLMBackend, out_dir: Path):
    meta = {"provider": llm.name, "model": tag, "mode": mode, "seed": args.seed,
            "api_calls_so_far": llm.limiter.calls_made,
            "free_running": args.free_running, "eval_sessions": args.eval_sessions,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / f"{tag}_{mode}.json").write_text(
        json.dumps({"meta": meta, "records": records}, indent=2, ensure_ascii=False), encoding="utf-8")


def print_summary(records: List[Dict[str, Any]], title: str):
    print(f"\n===== {title} =====")
    for b in ("early", "middle", "late", "ALL"):
        rs = [r for r in records if b == "ALL" or r["bucket"] == b]
        if rs:
            m = lambda k: sum(r[k] for r in rs) / len(rs)
            print(f"{b:>6}: n={len(rs):3d}  F1={m('f1'):.3f}  ROUGE-L={m('rouge_l'):.3f}  "
                  f"emb-cos={m('emb_cos'):.3f}  cited/turn={m('cited_count'):.2f}  failed={sum(r['failed'] for r in rs)}")
            

DEFAULTS = dict(
    provider="openai",            # "openai" | "gemini"
    model=None,                   # None -> OPENAI_MODEL / GEMINI_MODEL env var or the defaults above
    modes=["shallow", "semi_deep", "deep"],   # "baseline" for a memory-only control (later)
    split="test",
    levels=[2, 3, 4, 5],
    msc_dir=None,                 # folder containing session_2 ... session_5; None -> auto-find / ParlAI download
    eval_sessions=8,             # MSC sessions to evaluate
    max_turns=None,
    seed=0,
    request_interval=15.0,        # seconds between API calls
    max_calls=500,                # hard cap on API attempts per run_experiment() call
    reasoning_effort="low",       # OpenAI additional parameter
    embedder="minilm",
    top_k=20, top_m=5, doc_top_k=3, doc_min_sim=0.25, doc_chunk_words=120,
    merge_threshold=0.78, lr=1e-3, tau=0.5, baseline=0.0,
    free_running=False,           # True: feed the model's own replies as in-session context
    resume=False,                 # True: continue an interrupted run
    dry_run=False,                # True: print the API-call estimate and stop
    out_dir="results", cache_dir="cache",
)


def make_cfg(**overrides):
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    return SimpleNamespace(**{**DEFAULTS, **overrides})


_EMBED_CACHE = {}


def get_embed_fn(name):
    """Load the embedder once per kernel session."""
    if name not in _EMBED_CACHE:
        _EMBED_CACHE[name] = build_hash_embed_fn() if name == "hash" else build_minilm_embed_fn()
    return _EMBED_CACHE[name]

def run_experiment(args):
    levels = tuple(args.levels)
    out_dir, cache_root = Path(args.out_dir), Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_convs = load_conversations(args.split, levels, args.msc_dir)
    convs = select_eval_conversations(all_convs, args.eval_sessions, args.seed, levels, args.max_turns)
    print(f"[MSC] {len(all_convs)} usable sessions; evaluating {len(convs)} "
          f"({sum(len(c.turns) for c in convs)} turns) from levels {sorted({c.level for c in convs})}")

    limiter = PacingRateLimiter(args.request_interval,
                                max_calls=args.max_calls)
    llm, model = make_backend(args, limiter)
    tag = re.sub(r"[^A-Za-z0-9_.-]", "-", f"{args.provider}_{model}")
    cache_dir = cache_root / "extract" / tag

    turns_total = sum(len(c.turns) for c in convs)
    n_extract = sum(1 for c in convs if not extraction_cached(c, cache_dir))
    est = turns_total * len(args.modes) + n_extract
    mins = est * limiter.min_interval_sec / 60
    print(f"[Budget] estimated API calls: {est} = {turns_total} turns x {len(args.modes)} modes "
          f"+ {n_extract} uncached memory extractions (cap {args.max_calls}); ~{mins:.0f} min at "
          f"{limiter.min_interval_sec:.0f}s/call")
    if est > args.max_calls:
        if args.resume:
            print("[Budget] Estimate exceeds --max-calls, but --resume skips finished sessions; the hard cap still applies.")
        else:
            print("[Budget] Estimate exceeds --max-calls. Lower --eval-sessions/--modes or raise --max-calls.")
            return
    if args.dry_run:
        return

    embed_fn = get_embed_fn(args.embedder)
    base_store = DirectDocumentStore(embed_fn)

    try:
        for mode in args.modes:
            recs = run_mode(mode, convs, llm, embed_fn, base_store.chunks, args, tag, out_dir, cache_dir)
            write_final(recs, mode, tag, args, llm, out_dir)
            print_summary(recs, f"{tag} / {mode}")
    except (BudgetExceeded, QuotaExhausted) as e:
        print(f"\n[STOPPED] {e}\nPartial results are saved in {out_dir}/. Re-run with --resume to continue "
              f"(finished sessions and cached memory extractions are not repeated).")
        return
    except KeyboardInterrupt:
        print("\n[Interrupted] partial results saved; re-run with --resume.")
        return


MODE_ORDER = ["baseline", "shallow", "semi_deep", "deep"]
MODE_COLORS = {"baseline": "#8c8c8c", "shallow": "#1f77b4", "semi_deep": "#2ca02c", "deep": "#d62728"}
MODEL_HATCH = ["", "//", "..", "xx"]
BUCKETS = ["early", "middle", "late"]
METRICS = {"emb_cos": "Embedding cosine (MiniLM)", "rouge_l": "ROUGE-L F1", "f1": "Token F1"}


def load_runs(results_dir: Path):
    runs = {}
    for fp in sorted(results_dir.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        if "records" not in d:
            continue
        m = d["meta"]
        runs[(m["model"], m["mode"])] = d["records"]
    # fall back to partial .jsonl for runs that were interrupted before the final .json was written
    for fp in sorted(results_dir.glob("*.jsonl")):
        recs = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        if recs and (recs[0]["model"], recs[0]["mode"]) not in runs:
            runs[(recs[0]["model"], recs[0]["mode"])] = recs
            print(f"[note] {fp.name}: using partial results ({len(recs)} turns)")
    return runs


def boot_mean_ci(values, clusters, n_boot=2000, seed=0):
    values = np.asarray(values, float)
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    ids = np.unique(clusters, return_inverse=True)[1]
    k = ids.max() + 1
    sums = np.bincount(ids, weights=values, minlength=k)
    cnts = np.bincount(ids, minlength=k).astype(float)
    draws = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    means = sums[draws].sum(1) / cnts[draws].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return values.mean(), lo, hi


def summarize(recs, metric, bucket=None):
    rs = [r for r in recs if bucket is None or r["bucket"] == bucket]
    return boot_mean_ci([r[metric] for r in rs], [r["conv_id"] for r in rs])


def paired_diff(recs_a, recs_b, metric):
    b = {(r["conv_id"], r["turn"]): r for r in recs_b}
    pairs = [(r, b[(r["conv_id"], r["turn"])]) for r in recs_a if (r["conv_id"], r["turn"]) in b]
    d = [x[metric] - y[metric] for x, y in pairs]
    return boot_mean_ci(d, [x["conv_id"] for x, _ in pairs]) + (len(pairs),)


def _ptoks(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def ptoken_f1(p, g):
    p, g = _ptoks(p), _ptoks(g)
    if not p or not g:
        return 0.0
    c = sum((Counter(p) & Counter(g)).values())
    if c == 0:
        return 0.0
    pr, rc = c / len(p), c / len(g)
    return 2 * pr * rc / (pr + rc)


def agreement(recs_a, recs_b):
    b = {(r["conv_id"], r["turn"]): r for r in recs_b}
    vals = [ptoken_f1(r["prediction"], b[(r["conv_id"], r["turn"])]["prediction"])
            for r in recs_a if (r["conv_id"], r["turn"]) in b]
    return float(np.mean(vals)) if vals else float("nan")


def make_comparison(results_dir="results", out=None, metric="emb_cos"):
    """Print the stats tables and draw the model-comparison figure."""
    rd = Path(results_dir)
    out = Path(out) if out else rd / "comparison.png"

    runs = load_runs(rd)
    if not runs:
        print(f"No results found in {rd}/"); return
    models = sorted({m for m, _ in runs})
    modes = [m for m in MODE_ORDER if any((mod, m) in runs for mod in models)]

    # ---------------- console table + CSV ----------------
    rows = []
    print(f"\n{'model':<28}{'mode':<11}{'bucket':<8}{'n':>5}" + "".join(f"{k:>24}" for k in METRICS))
    for mod in models:
        for mode in modes:
            recs = runs.get((mod, mode))
            if not recs:
                continue
            for bucket in [None] + BUCKETS:
                n = len([r for r in recs if bucket is None or r["bucket"] == bucket])
                row = {"model": mod, "mode": mode, "bucket": bucket or "ALL", "n": n}
                cells = ""
                for k in METRICS:
                    m, lo, hi = summarize(recs, k, bucket)
                    row.update({f"{k}_mean": m, f"{k}_lo": lo, f"{k}_hi": hi})
                    cells += f"{m:>8.3f} [{lo:.3f},{hi:.3f}]  "
                rows.append(row)
                print(f"{mod:<28}{mode:<11}{(bucket or 'ALL'):<8}{n:>5}  {cells}")
    with open(rd / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---------------- cross-model consistency ----------------
    cons = {}
    if len(models) >= 2:
        A, B = models[0], models[1]
        print(f"\nCross-model consistency: {A} vs {B}")
        for mode in modes:
            if (A, mode) in runs and (B, mode) in runs:
                d, lo, hi, n = paired_diff(runs[(A, mode)], runs[(B, mode)], metric)
                ag = agreement(runs[(A, mode)], runs[(B, mode)])
                cons[mode] = (d, lo, hi, ag, n)
                print(f"  {mode:<10} paired diff in {metric} (A-B) = {d:+.3f} [{lo:+.3f},{hi:+.3f}]  "
                      f"reply agreement (token F1) = {ag:.3f}  paired turns = {n}")
        rank = {mod: [m for m in sorted(modes, key=lambda x: -summarize(runs[(mod, x)], metric)[0])
                      if (mod, m) in runs] for mod in (A, B)}
        print(f"  mode ranking by {metric}:  {A}: {rank[A]}   {B}: {rank[B]}   "
              f"{'AGREE' if rank[A] == rank[B] else 'DIFFER'}")
        for mod in (A, B):
            for mode in modes:
                if (mod, mode) in runs:
                    e = summarize(runs[(mod, mode)], metric, "early")[0]
                    l = summarize(runs[(mod, mode)], metric, "late")[0]
                    print(f"  slope (late-early) {mod:<26}{mode:<10}{l - e:+.3f}")

    # ---------------- figure ----------------
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    x = np.arange(len(modes))
    width = 0.8 / max(len(models), 1)

    def grouped(ax, k, title):
        for j, mod in enumerate(models):
            ms, los, his = [], [], []
            for mode in modes:
                m, lo, hi = summarize(runs[(mod, mode)], k) if (mod, mode) in runs else (np.nan,) * 3
                ms.append(m); los.append(m - lo); his.append(hi - m)
            ax.bar(x + (j - (len(models) - 1) / 2) * width, ms, width, yerr=[los, his], capsize=3,
                   color=[MODE_COLORS[m] for m in modes], hatch=MODEL_HATCH[j % 4], edgecolor="white",
                   label=mod)
        ax.set_xticks(x); ax.set_xticklabels(modes); ax.set_title(title); ax.set_ylabel(METRICS[k])
        ax.grid(axis="y", alpha=0.3)

    grouped(axs[0, 0], metric, f"(a) {METRICS[metric]} by infusion mode")
    other = "rouge_l" if metric != "rouge_l" else "f1"
    grouped(axs[0, 1], other, f"(b) {METRICS[other]} by infusion mode")
    # legend for hatch = model
    axs[0, 0].legend(handles=[Patch(facecolor="#cccccc", hatch=MODEL_HATCH[j % 4], edgecolor="k", label=m)
                              for j, m in enumerate(models)], fontsize=8, title="model (hatch)")

    ax = axs[1, 0]
    for j, mod in enumerate(models):
        for mode in modes:
            if (mod, mode) not in runs:
                continue
            pts = [summarize(runs[(mod, mode)], metric, b) for b in BUCKETS]
            m = np.array([p[0] for p in pts]); lo = np.array([p[1] for p in pts]); hi = np.array([p[2] for p in pts])
            ax.errorbar(np.arange(3) + 0.03 * j, m, yerr=[m - lo, hi - m], color=MODE_COLORS[mode],
                        linestyle="-" if j == 0 else "--", marker="os^D"[j % 4], capsize=2, alpha=0.9,
                        label=f"{mode} | {mod}")
    ax.set_xticks(range(3)); ax.set_xticklabels(BUCKETS)
    ax.set_xlabel("turn position in session"); ax.set_ylabel(METRICS[metric])
    ax.set_title("(c) Quality vs. turn position (slope = long-form result)")
    ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)

    ax = axs[1, 1]
    if cons:
        ms = list(cons)
        d = np.array([cons[m][0] for m in ms]); lo = np.array([cons[m][1] for m in ms]); hi = np.array([cons[m][2] for m in ms])
        ax.bar(range(len(ms)), d, yerr=[d - lo, hi - d], capsize=4, color=[MODE_COLORS[m] for m in ms])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([f"{m}\nreply agreement\nF1={cons[m][3]:.2f}" for m in ms], fontsize=8)
        ax.set_ylabel(f"paired difference in {metric}\n({models[0]} minus {models[1]})")
        ax.set_title("(d) Model gap per mode (paired, 95% CI) + reply agreement")
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Need results from two models\nfor the cross-model comparison",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()

    fig.suptitle("RMM + direct document infusion on ParlAI MSC: model comparison", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=150)
    plt.show()
    print(f"\n[Saved] {out}  and  {rd / 'summary.csv'}")

if __name__ == "__main__ ":
    for provider in ("openai", "gemini"):
        print(f"--- {provider} ---")
        run_experiment(make_cfg(provider=provider, dry_run=True))
    run_experiment(make_cfg(provider="openai", modes=["baseline","shallow", "semi_deep", "deep"]))
    run_experiment(make_cfg(provider="gemini", modes=["baseline", "shallow", "semi_deep", "deep"]))
    make_comparison(results_dir="results", metric="emb_cos")