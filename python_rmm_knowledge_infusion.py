from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar
from pathlib import Path
from threading import Lock
import json
import os
import random
import time
import argparse
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from openai import OpenAI
from google import genai
from google.genai import types


# ============================================================
# Configuration
# ============================================================

load_dotenv()

T = TypeVar("T")

DEFAULT_MODEL_OPENAI = os.getenv("OPENAI_MODEL", "gpt-6-luna")
DEFAULT_MODEL_GEMINI = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

# Memory consolidation:
# One extraction call for every N sessions, rather than one per session.
DEFAULT_REFLECTION_BATCH_SIZE = 10

# Local cosine similarity threshold for merging memories.
DEFAULT_MEMORY_MERGE_THRESHOLD = 0.78

# Conservative starting point. Adjust to the actual limits of your API account.
DEFAULT_REQUEST_INTERVAL = 15.0

# Limit the number of sessions while testing.
DEFAULT_MAX_SESSIONS = 1050
DEFAULT_HISTORY_SESSIONS = 50


# ============================================================
# Dataset loading
# ============================================================

def load_msc_sessions_from_records(
    records: List[Dict[str, Any]],
    history_session_count: int = 1000,
) -> Tuple[List[List[Tuple[str, str]]], List[List[Tuple[str, str]]]]:
    """
    Converts MSC records into sessions of:
        (user_utterance, assistant_response)

    The first history_session_count sessions are used as history.
    Remaining sessions are used for evaluation.
    """

    sessions = []

    for rec in records:
        turns = []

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
                    u = str(t[0]).strip()
                    a = str(t[1]).strip()

                elif isinstance(t, dict):
                    u = str(t.get("user", t.get("query", ""))).strip()
                    a = str(t.get("assistant", t.get("response", ""))).strip()

                else:
                    continue

                if u and a:
                    turns.append((u, a))

        if turns:
            sessions.append(turns)

    history_sessions = sessions[:history_session_count]
    eval_sessions = sessions[history_session_count:]

    return history_sessions, eval_sessions


def ensure_parlai_msc_dir(custom_dir: Optional[str] = None) -> Path:
    """
    Locates the official ParlAI MSC dialogue directory.
    Downloads the dataset through ParlAI if necessary.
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

    from parlai.core.params import ParlaiParser
    from parlai.tasks.msc.build import build

    parser = ParlaiParser(False, False)
    opt = parser.parse_args([])

    build(opt)

    datapath = Path(opt["datapath"]) / "msc" / "msc" / "msc_dialogue"

    if datapath.exists():
        return datapath

    raise FileNotFoundError(
        f"Could not locate MSC dialogue files under {datapath}"
    )


def load_parlai_msc_sessions(
    split: str = "train",
    session_levels: Tuple[int, ...] = (1, 2, 3, 4, 5),
    history_session_count: int = 1000,
    max_sessions: Optional[int] = None,
    msc_dialogue_dir: Optional[str] = None,
):
    """
    Reads official ParlAI MSC JSONL files.
    """

    base_dir = ensure_parlai_msc_dir(msc_dialogue_dir)
    sessions = []

    for lvl in session_levels:

        file_path = base_dir / f"session_{lvl}" / f"{split}.txt"

        if not file_path.exists():
            print(f"[Warning] Missing MSC file: {file_path}")
            continue

        with open(file_path, "r", encoding="utf-8") as f:

            for line in f:

                line = line.strip()

                if not line:
                    continue

                record = json.loads(line)

                dialog = record.get("dialog", [])

                utterances = [
                    str(turn.get("text", "")).strip()
                    for turn in dialog
                    if isinstance(turn, dict)
                    and str(turn.get("text", "")).strip()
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


def get_turn_bucket(turn_idx: int, total_turns: int) -> str:
    fraction = (turn_idx + 1) / max(total_turns, 1)

    if fraction <= 1 / 3:
        return "early"

    if fraction <= 2 / 3:
        return "middle"

    return "late"


# ============================================================
# Embeddings
# ============================================================

def build_minilm_embed_fn(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: Optional[str] = None,
    batch_size: int = 64,
):
    """
    Creates a normalized embedding function.

    Output:
        Tensor with shape [number_of_texts, 384]
    """

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[Embeddings] Loading {model_name} on {device}")

    encoder = SentenceTransformer(
        model_name,
        device=device,
    )

    def embed_fn(texts: List[str]) -> torch.Tensor:

        if not texts:
            return torch.empty((0, 384), dtype=torch.float32)

        embeddings = encoder.encode(
            texts,
            batch_size=batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return embeddings.detach().cpu().to(torch.float32)

    return embed_fn


# ============================================================
# Data structures
# ============================================================

@dataclass
class MemoryEntry:
    topic_summary: str
    raw_dialogue: str
    embedding: torch.Tensor


@dataclass
class DocumentChunk:
    doc_id: str
    title: str
    text: str
    embedding: torch.Tensor


# ============================================================
# Direct Document Infusion
# ============================================================

class DirectDocumentStore:
    """
    Stores external documents as embedded passages.

    Documents are divided into overlapping chunks.
    Retrieval uses cosine similarity.
    """

    def __init__(
        self,
        embed_fn: Callable[[List[str]], torch.Tensor],
    ):
        self.embed_fn = embed_fn
        self.chunks: List[DocumentChunk] = []

    def add_documents(
        self,
        docs: List[Dict[str, str]],
        chunk_size: int = 250,
        overlap: int = 40,
    ):

        raw_texts = []
        metadata = []

        step = max(1, chunk_size - overlap)

        for doc in docs:

            words = doc["text"].split()

            for i in range(0, len(words), step):

                snippet = " ".join(
                    words[i:i + chunk_size]
                ).strip()

                if snippet:
                    raw_texts.append(snippet)

                    metadata.append((
                        doc["id"],
                        doc.get("title", doc["id"]),
                        snippet,
                    ))

        if not raw_texts:
            return

        embeddings = self.embed_fn(raw_texts)

        for (doc_id, title, snippet), embedding in zip(
            metadata,
            embeddings,
        ):

            self.chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    title=title,
                    text=snippet,
                    embedding=embedding.detach(),
                )
            )

        print(
            f"[Documents] Indexed {len(raw_texts)} document chunks."
        )

    def retrieve(
        self,
        query_emb: torch.Tensor,
        top_k: int = 3,
    ) -> List[DocumentChunk]:

        if not self.chunks:
            return []

        bank = torch.stack(
            [chunk.embedding for chunk in self.chunks],
            dim=0,
        )

        similarities = torch.matmul(
            F.normalize(query_emb.unsqueeze(0), dim=-1),
            F.normalize(bank, dim=-1).T,
        ).squeeze(0)

        indices = torch.topk(
            similarities,
            k=min(top_k, len(self.chunks)),
        ).indices.tolist()

        return [self.chunks[i] for i in indices]


# ============================================================
# RMM Memory Bank
# ============================================================

class RMMMemoryBank:
    """
    Stores user memories.

    Important changes:
      1. Memory merging is performed locally.
      2. No LLM merge-decision request is made.
      3. Similarity is calculated using embeddings.
    """

    def __init__(
        self,
        embed_fn: Callable[[List[str]], torch.Tensor],
        merge_threshold: float = DEFAULT_MEMORY_MERGE_THRESHOLD,
    ):

        self.embed_fn = embed_fn
        self.merge_threshold = merge_threshold

        self.entries: List[MemoryEntry] = []

    def retrieve_top_k(
        self,
        query_emb: torch.Tensor,
        top_k: int = 20,
    ) -> List[MemoryEntry]:

        if not self.entries:
            return []

        bank = torch.stack(
            [entry.embedding for entry in self.entries],
            dim=0,
        )

        similarities = torch.matmul(
            F.normalize(query_emb.unsqueeze(0), dim=-1),
            F.normalize(bank, dim=-1).T,
        ).squeeze(0)

        indices = torch.topk(
            similarities,
            k=min(top_k, len(self.entries)),
        ).indices.tolist()

        return [self.entries[i] for i in indices]

    def add_or_merge_memory(
        self,
        topic: str,
        raw_dialogue: str,
        embedding: torch.Tensor,
    ):
        """
        Finds the most similar existing memory.

        If similarity exceeds merge_threshold, merge locally.
        Otherwise, create a new memory.
        """

        if not self.entries:

            self.entries.append(
                MemoryEntry(
                    topic_summary=topic,
                    raw_dialogue=raw_dialogue,
                    embedding=embedding.detach(),
                )
            )

            return

        bank = torch.stack(
            [entry.embedding for entry in self.entries],
            dim=0,
        )

        similarities = torch.matmul(
            F.normalize(embedding.unsqueeze(0), dim=-1),
            F.normalize(bank, dim=-1).T,
        ).squeeze(0)

        best_index = int(torch.argmax(similarities).item())
        best_similarity = float(similarities[best_index].item())

        if best_similarity >= self.merge_threshold:

            target = self.entries[best_index]

            # Merge supporting dialogue locally.
            target.raw_dialogue = (
                target.raw_dialogue
                + "\n---\n"
                + raw_dialogue
            )

            # Preserve the existing topic while incorporating
            # the new topic text.
            if topic.lower() not in target.topic_summary.lower():
                target.topic_summary = (
                    target.topic_summary
                    + "; "
                    + topic
                )

            # Recalculate embedding for the updated summary.
            target.embedding = self.embed_fn(
                [target.topic_summary]
            )[0].detach()

        else:

            self.entries.append(
                MemoryEntry(
                    topic_summary=topic,
                    raw_dialogue=raw_dialogue,
                    embedding=embedding.detach(),
                )
            )

    def prospective_reflection(
        self,
        session_turns: List[Tuple[str, str]],
        extract_topics_fn: Callable[
            [List[Tuple[str, str]]],
            List[Tuple[str, str]]
        ],
    ):
        """
        Performs memory extraction once for a batch of sessions.

        Memory merging is entirely local.
        """

        if not session_turns:
            return

        extracted = extract_topics_fn(session_turns)

        if not extracted:
            return

        topics = [
            topic for topic, _ in extracted
        ]

        embeddings = self.embed_fn(topics)

        for (topic, raw_dialogue), embedding in zip(
            extracted,
            embeddings,
        ):

            self.add_or_merge_memory(
                topic=topic,
                raw_dialogue=raw_dialogue,
                embedding=embedding,
            )

    def __len__(self):
        return len(self.entries)


# ============================================================
# RMM Reranker
# ============================================================

class RMMReranker(nn.Module):
    """
    Neural reranker updated using REINFORCE.

    The LLM supplies citation indices as part of its answer.
    No additional LLM request is required for RL.
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 256,
    ):

        super().__init__()

        self.q_proj = nn.Linear(
            embed_dim,
            embed_dim,
            bias=False,
        )

        self.m_proj = nn.Linear(
            embed_dim,
            embed_dim,
            bias=False,
        )

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

        self.score_head = nn.Linear(
            embed_dim,
            1,
        )

    def forward(
        self,
        query_emb: torch.Tensor,
        cand_embs: torch.Tensor,
    ) -> torch.Tensor:

        q = self.q_proj(query_emb).unsqueeze(0)
        q = q.expand(cand_embs.size(0), -1)

        m = self.m_proj(cand_embs)

        h = m + q + self.mlp(m + q)

        return self.score_head(h).squeeze(-1)

    def sample_top_m(
        self,
        scores: torch.Tensor,
        top_m: int = 5,
        tau: float = 0.5,
    ) -> Tuple[List[int], torch.Tensor]:

        m = min(top_m, scores.size(0))

        # Gumbel noise for stochastic selection.
        u = torch.rand_like(scores).clamp(
            1e-6,
            1.0 - 1e-6,
        )

        gumbel = -torch.log(-torch.log(u))

        perturbed = (scores + gumbel) / max(tau, 1e-6)

        log_probs_all = F.log_softmax(
            perturbed,
            dim=-1,
        )

        indices = torch.topk(
            perturbed,
            k=m,
        ).indices

        selected_log_probs = torch.gather(
            log_probs_all,
            dim=-1,
            index=indices,
        )

        return (
            indices.tolist(),
            selected_log_probs,
        )


# ============================================================
# Reinforcement Learning
# ============================================================

def calculate_local_rewards(
    query_emb: torch.Tensor,
    selected_memories: List[MemoryEntry],
    cited_indices: List[int],
    citation_weight: float = 0.6,
    relevance_weight: float = 0.4,
) -> torch.Tensor:
    """
    Calculates rewards locally.

    Citation reward:
        +1 if cited
        -1 if not cited

    Relevance reward:
        Cosine similarity mapped from [-1, 1] to [-1, 1].

    This avoids another LLM call.

    Note:
        Semantic similarity is a relevance proxy, not proof that
        a particular memory caused the generated answer.
    """

    if not selected_memories:
        return torch.empty(0, dtype=torch.float32)

    cited_set = set(cited_indices)

    memory_embeddings = torch.stack(
        [memory.embedding for memory in selected_memories],
        dim=0,
    )

    similarities = torch.matmul(
        F.normalize(query_emb.unsqueeze(0), dim=-1),
        F.normalize(memory_embeddings, dim=-1).T,
    ).squeeze(0)

    citation_rewards = torch.tensor(
        [
            1.0 if i in cited_set else -1.0
            for i in range(len(selected_memories))
        ],
        dtype=torch.float32,
    )

    # Cosine similarity is already in approximately [-1, 1].
    relevance_rewards = similarities.detach().clamp(-1.0, 1.0)

    rewards = (
        citation_weight * citation_rewards
        + relevance_weight * relevance_rewards
    )

    return rewards


def reinforce_update(
    optimizer: torch.optim.Optimizer,
    selected_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    baseline: float = 0.0,
) -> float:
    """
    REINFORCE policy-gradient update.
    """

    if selected_log_probs.numel() == 0:
        return 0.0

    if rewards.numel() != selected_log_probs.numel():
        raise ValueError(
            "Reward count must match selected log-probability count."
        )

    advantage = (rewards - baseline).detach()

    loss = -(
        selected_log_probs * advantage
    ).sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return float(loss.item())


# ============================================================
# Semi-Deep Document Fusion
# ============================================================

class SemiDeepDocGate(nn.Module):
    """
    Combines query state and retrieved document embeddings.

    In this implementation, the fused state is used for retrieval
    and reranking. The external LLM still receives textual context.
    """

    def __init__(
        self,
        state_dim: int,
        doc_dim: int,
    ):

        super().__init__()

        self.doc_proj = nn.Linear(
            doc_dim,
            state_dim,
        )

        self.gate = nn.Linear(
            state_dim * 2,
            state_dim,
        )

    def forward(
        self,
        state: torch.Tensor,
        doc_embs: torch.Tensor,
    ) -> torch.Tensor:

        if doc_embs.numel() == 0:
            return state

        doc_vec = self.doc_proj(
            doc_embs.mean(dim=0)
        )

        gate = torch.sigmoid(
            self.gate(
                torch.cat(
                    [state, doc_vec],
                    dim=-1,
                )
            )
        )

        return state + gate * doc_vec


# ============================================================
# Prompt construction
# ============================================================

def build_msc_prompt(
    user_query: str,
    session_turns: List[Tuple[str, str]],
    memories: List[MemoryEntry],
    docs: List[DocumentChunk],
    infusion_mode: str = "shallow",
) -> str:
    """
    Constructs the LLM prompt.

    Limits the amount of retrieved context to help reduce
    unnecessary input tokens.
    """

    memory_lines = []

    for i, memory in enumerate(memories):

        # Avoid sending unlimited accumulated dialogue.
        context = memory.raw_dialogue[-700:]

        memory_lines.append(
            f"[M{i + 1}] "
            f"Topic: {memory.topic_summary} | "
            f"Context: {context}"
        )

    mem_block = "\n".join(memory_lines) or "None"

    doc_lines = []

    for i, doc in enumerate(docs):

        doc_lines.append(
            f"[D{i + 1}] ({doc.title}) {doc.text}"
        )

    doc_block = "\n".join(doc_lines) or "None"

    history_lines = [
        f"User: {u}\nAssistant: {a}"
        for u, a in session_turns[-6:]
    ]

    hist_block = "\n".join(history_lines) or "None"

    mode_instruction = ""

    if infusion_mode == "semi_deep":
        mode_instruction = (
            "\nUse the retrieved document knowledge and user memories "
            "together when they are relevant."
        )

    elif infusion_mode == "deep":
        mode_instruction = (
            "\nPrioritize grounded responses. Do not make claims that "
            "are unsupported by the conversation, memories, or documents. "
            "If the supplied context is insufficient, say so."
        )

    return (
        "You are a conversational assistant using long-term memory "
        "and external document knowledge.\n\n"

        f"Relevant User Memories:\n{mem_block}\n\n"

        f"Direct Document Knowledge:\n{doc_block}\n\n"

        f"Current MSC Session:\n{hist_block}\n\n"

        f"Current infusion mode: {infusion_mode}\n"

        f"{mode_instruction}\n\n"

        f"User: {user_query}\n"
        "Assistant:"
    )


# ============================================================
# Rate limiter
# ============================================================

class PacingRateLimiter:
    """
    Serializes API requests and applies a minimum interval.

    Improvements:
      - One request at a time.
      - Exponential backoff.
      - Random jitter.
      - Retry-After support where available.
      - Configurable request interval.

    This reduces rate-limit errors but cannot override an account's
    RPM, TPM, daily quota, or model-specific limits.
    """

    def __init__(
        self,
        min_interval_sec: float = DEFAULT_REQUEST_INTERVAL,
        max_retries: int = 6,
        base_backoff_sec: float = 10.0,
        max_backoff_sec: float = 180.0,
    ):

        self.min_interval_sec = max(
            0.0,
            float(min_interval_sec),
        )

        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self.max_backoff_sec = max_backoff_sec

        self._last_call_ts = 0.0
        self._lock = Lock()

    def _wait_for_slot(self):

        elapsed = time.monotonic() - self._last_call_ts

        remaining = self.min_interval_sec - elapsed

        if remaining > 0:
            time.sleep(remaining)

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:

        message = str(exc).lower()

        status = (
            getattr(exc, "status_code", None)
            or getattr(exc, "code", None)
        )

        return (
            status == 429
            or "429" in message
            or "rate limit" in message
            or "resource_exhausted" in message
            or "quota" in message
            or "too many requests" in message
        )

    @staticmethod
    def _get_retry_after(exc: Exception) -> Optional[float]:
        """
        Attempts to read Retry-After from common exception layouts.
        """

        response = getattr(exc, "response", None)

        headers = getattr(response, "headers", None)

        if headers is not None:

            value = headers.get("Retry-After")

            if value is not None:

                try:
                    return max(0.0, float(value))
                except (TypeError, ValueError):
                    pass

        headers = getattr(exc, "headers", None)

        if headers is not None:

            value = headers.get("Retry-After")

            if value is not None:

                try:
                    return max(0.0, float(value))
                except (TypeError, ValueError):
                    pass

        return None

    def call(self, fn: Callable[[], T]) -> T:

        with self._lock:

            attempt = 0

            while True:

                self._wait_for_slot()

                self._last_call_ts = time.monotonic()

                try:
                    return fn()

                except Exception as exc:

                    if (
                        not self._is_rate_limit_error(exc)
                        or attempt >= self.max_retries
                    ):
                        raise

                    retry_after = self._get_retry_after(exc)

                    if retry_after is not None:

                        delay = retry_after

                    else:

                        delay = min(
                            self.max_backoff_sec,
                            self.base_backoff_sec * (2 ** attempt),
                        )

                        delay += random.uniform(
                            0.0,
                            0.35 * delay,
                        )

                    print(
                        f"[RateLimit] Request limited. "
                        f"Retry {attempt + 1}/{self.max_retries} "
                        f"in {delay:.1f} seconds."
                    )

                    time.sleep(delay)

                    attempt += 1


# ============================================================
# LLM response schemas
# ============================================================

class CitationResponse(BaseModel):

    response: str = Field(
        description="Helpful personalized assistant response."
    )

    cited_memory_indices: List[int] = Field(
        default_factory=list,
        description=(
            "Zero-based indices of memories that genuinely "
            "helped generate the response."
        ),
    )


class ExtractedMemoryItem(BaseModel):

    topic_summary: str
    raw_dialogue: str


class ExtractedMemoriesPayload(BaseModel):

    memories: List[ExtractedMemoryItem] = Field(
        default_factory=list
    )


# ============================================================
# OpenAI backend
# ============================================================

class OpenAIBackend:
    """
    OpenAI-compatible Responses API backend.

    Each evaluation turn uses one API request to produce:
      - The assistant response.
      - The cited memory indices.

    Each reflection batch uses one API request to extract memories.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL_OPENAI,
        reasoning_effort: str = "low",
        rate_limiter: Optional[PacingRateLimiter] = None,
    ):

        load_dotenv()

        api_key = os.getenv("GPT_API_KEY") or os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                "Set GPT_API_KEY or OPENAI_API_KEY in your .env file."
            )

        self.client = OpenAI(api_key=api_key)

        self.model = model
        self.reasoning_effort = reasoning_effort

        self.limiter = (
            rate_limiter
            or PacingRateLimiter()
        )

    def _parse(
        self,
        prompt: str,
        schema_cls: type[BaseModel],
    ):

        def operation():

            kwargs = {
                "model": self.model,
                "input": prompt,
                "text_format": schema_cls,
            }

            if self.reasoning_effort:
                kwargs["reasoning"] = {
                    "effort": self.reasoning_effort
                }

            response = self.client.responses.parse(**kwargs)

            if response.output_parsed is not None:
                return response.output_parsed

            raw = getattr(
                response,
                "output_text",
                "",
            ) or "{}"

            return schema_cls.model_validate(
                json.loads(raw)
            )

        return self.limiter.call(operation)

    def generate_and_cite(
        self,
        prompt: str,
        num_memories: int,
    ) -> Tuple[str, List[int]]:

        instruction = prompt

        if num_memories > 0:

            instruction += (
                "\n\nInstructions:\n"
                "1. Provide a clear, helpful response.\n"
                "2. Identify which supplied memories genuinely "
                "helped shape your response.\n"
                f"3. Return only valid memory indices from "
                f"0 to {num_memories - 1}.\n"
                "4. Do not cite a memory merely because it was supplied."
            )

            parsed = self._parse(
                instruction,
                CitationResponse,
            )

            valid_indices = sorted({
                int(i)
                for i in parsed.cited_memory_indices
                if 0 <= int(i) < num_memories
            })

            return (
                parsed.response.strip(),
                valid_indices,
            )

        # No memories: plain generation still requires only one request.
        def operation():

            kwargs = {
                "model": self.model,
                "input": instruction,
            }

            if self.reasoning_effort:
                kwargs["reasoning"] = {
                    "effort": self.reasoning_effort
                }

            response = self.client.responses.create(**kwargs)

            return (
                getattr(response, "output_text", "") or ""
            ).strip()

        return self.limiter.call(operation), []

    def extract_topics(
        self,
        session_turns: List[Tuple[str, str]],
    ) -> List[Tuple[str, str]]:
        """
        Extracts memories from a batch of session turns.

        Multiple sessions can be combined into this one call.
        """

        if not session_turns:
            return []

        transcript_parts = []

        for i, (user, assistant) in enumerate(session_turns):

            transcript_parts.append(
                f"Turn {i + 1} User: {user}\n"
                f"Turn {i + 1} Assistant: {assistant}"
            )

        transcript = "\n\n".join(transcript_parts)

        prompt = (
            "Extract distinct, useful user memories from this "
            "conversation history.\n\n"

            "Focus on:\n"
            "- Stable user preferences.\n"
            "- Personal facts relevant to future conversations.\n"
            "- Ongoing projects or goals.\n"
            "- Important constraints.\n"
            "- Repeated interests or plans.\n\n"

            "Do not extract generic facts that are not about the user.\n"
            "Do not create duplicate memories.\n"
            "Each memory must have a concise topic_summary and "
            "supporting raw_dialogue.\n\n"

            f"Conversation history:\n{transcript}"
        )

        parsed = self._parse(
            prompt,
            ExtractedMemoriesPayload,
        )

        return [
            (
                memory.topic_summary.strip(),
                memory.raw_dialogue.strip(),
            )
            for memory in parsed.memories
            if memory.topic_summary.strip()
            and memory.raw_dialogue.strip()
        ]


# ============================================================
# Gemini backend
# ============================================================

class GeminiBackend:
    """
    Gemini backend with the same request structure:
      - One request per evaluation turn.
      - One request per reflection batch.
      - No LLM merge-decision requests.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL_GEMINI,
        rate_limiter: Optional[PacingRateLimiter] = None,
    ):

        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "Set GEMINI_API_KEY in your .env file."
            )

        self.client = genai.Client(
            api_key=api_key
        )

        self.model = model

        self.limiter = (
            rate_limiter
            or PacingRateLimiter()
        )

    def _generate_json(
        self,
        prompt: str,
        response_schema: dict,
    ) -> dict:

        def operation():

            config = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema,
            )

            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )

            return json.loads(response.text or "{}")

        return self.limiter.call(operation)

    def generate_and_cite(
        self,
        prompt: str,
        num_memories: int,
    ) -> Tuple[str, List[int]]:

        if num_memories <= 0:

            def operation():

                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )

                return (response.text or "").strip()

            return self.limiter.call(operation), []

        schema = {
            "type": "OBJECT",
            "properties": {
                "response": {
                    "type": "STRING"
                },
                "cited_memory_indices": {
                    "type": "ARRAY",
                    "items": {
                        "type": "INTEGER"
                    },
                },
            },
            "required": [
                "response",
                "cited_memory_indices",
            ],
        }

        instruction = (
            f"{prompt}\n\n"
            "Instructions:\n"
            "1. Provide a clear, helpful response.\n"
            "2. Identify which memories genuinely helped shape it.\n"
            f"3. Return only indices from 0 to {num_memories - 1}.\n"
            "4. Do not cite a memory just because it was supplied."
        )

        data = self._generate_json(
            instruction,
            schema,
        )

        response_text = str(
            data.get("response", "")
        ).strip()

        raw_indices = data.get(
            "cited_memory_indices",
            [],
        )

        valid_indices = sorted({
            int(index)
            for index in raw_indices
            if isinstance(index, (int, float, str))
            and str(index).lstrip("-").isdigit()
            and 0 <= int(index) < num_memories
        })

        return response_text, valid_indices

    def extract_topics(
        self,
        session_turns: List[Tuple[str, str]],
    ) -> List[Tuple[str, str]]:

        if not session_turns:
            return []

        transcript = "\n\n".join(
            f"Turn {i + 1} User: {user}\n"
            f"Turn {i + 1} Assistant: {assistant}"
            for i, (user, assistant) in enumerate(session_turns)
        )

        schema = {
            "type": "OBJECT",
            "properties": {
                "memories": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "topic_summary": {
                                "type": "STRING"
                            },
                            "raw_dialogue": {
                                "type": "STRING"
                            },
                        },
                        "required": [
                            "topic_summary",
                            "raw_dialogue",
                        ],
                    },
                }
            },
            "required": ["memories"],
        }

        prompt = (
            "Extract distinct, useful user memories from this "
            "conversation history.\n\n"
            "Focus on stable preferences, personal facts, ongoing "
            "projects, goals, constraints, and repeated interests.\n"
            "Avoid generic facts and duplicate memories.\n"
            "Return a concise topic_summary and supporting raw_dialogue "
            "for each memory.\n\n"
            f"Conversation history:\n{transcript}"
        )

        data = self._generate_json(
            prompt,
            schema,
        )

        pairs = []

        for item in data.get("memories", []):

            topic = str(
                item.get("topic_summary", "")
            ).strip()

            dialogue = str(
                item.get("raw_dialogue", "")
            ).strip()

            if topic and dialogue:
                pairs.append((topic, dialogue))

        return pairs


# ============================================================
# Batched reflection
# ============================================================

def flatten_sessions(
    sessions: List[List[Tuple[str, str]]],
) -> List[Tuple[str, str]]:
    """
    Combines several sessions into one list of turns.

    This reduces extraction calls, but the batch size should remain
    small enough to fit the model's context limits.
    """

    combined = []

    for session_index, session in enumerate(sessions):

        combined.append((
            f"Start of conversation session {session_index + 1}",
            "This marks the beginning of a separate session.",
        ))

        combined.extend(session)

    return combined


def build_memory_bank_from_history(
    history_sessions: List[List[Tuple[str, str]]],
    memory_bank: RMMMemoryBank,
    llm: Any,
    batch_size: int = DEFAULT_REFLECTION_BATCH_SIZE,
):
    """
    Builds the initial memory bank using batched reflection.

    Example:
        50 history sessions / batch size 10 = 5 extraction calls.

    This replaces 50 extraction calls plus potentially many
    merge-decision calls.
    """

    batch_size = max(1, batch_size)

    total_batches = (
        len(history_sessions) + batch_size - 1
    ) // batch_size

    for start in range(0, len(history_sessions), batch_size):

        batch = history_sessions[
            start:start + batch_size
        ]

        turns = flatten_sessions(batch)

        print(
            f"[Reflection] History batch "
            f"{start // batch_size + 1}/{total_batches}"
        )

        memory_bank.prospective_reflection(
            turns,
            llm.extract_topics,
        )

        print(
            f"[Reflection] Current memory count: "
            f"{len(memory_bank)}"
        )


# ============================================================
# Main evaluation pipeline
# ============================================================

def run_msc_combined_pipeline(
    msc_records: List[Dict[str, Any]],
    doc_store: DirectDocumentStore,
    embed_fn: Callable[[List[str]], torch.Tensor],
    llm: Any,
    llm_name: str,
    infusion_mode: str = "shallow",
    history_session_count: int = DEFAULT_HISTORY_SESSIONS,
    top_k: int = 20,
    top_m: int = 5,
    doc_top_k: int = 3,
    lr: float = 1e-3,
    tau: float = 0.5,
    baseline: float = 0.0,
    reflection_batch_size: int = DEFAULT_REFLECTION_BATCH_SIZE,
    merge_threshold: float = DEFAULT_MEMORY_MERGE_THRESHOLD,
):
    """
    Runs the RMM + Direct Document Infusion + RL pipeline.

    API request structure:
      - One request per reflection batch.
      - One request per evaluation turn.
      - Zero merge-decision requests.
      - Zero separate RL reward requests.
    """

    if infusion_mode not in (
        "shallow",
        "semi_deep",
        "deep",
    ):
        raise ValueError(
            "infusion_mode must be shallow, semi_deep, or deep."
        )

    history_sessions, eval_sessions = load_msc_sessions_from_records(
        msc_records,
        history_session_count=history_session_count,
    )

    print(
        f"[Pipeline] History sessions: {len(history_sessions)}"
    )

    print(
        f"[Pipeline] Evaluation sessions: {len(eval_sessions)}"
    )

    memory_bank = RMMMemoryBank(
        embed_fn=embed_fn,
        merge_threshold=merge_threshold,
    )

    embed_dim = embed_fn(["dimension check"]).size(-1)

    reranker = RMMReranker(
        embed_dim=embed_dim
    )

    optimizer = torch.optim.AdamW(
        reranker.parameters(),
        lr=lr,
    )

    doc_gate = SemiDeepDocGate(
        state_dim=embed_dim,
        doc_dim=embed_dim,
    )

    # --------------------------------------------------------
    # Initial memory construction
    # --------------------------------------------------------

    build_memory_bank_from_history(
        history_sessions=history_sessions,
        memory_bank=memory_bank,
        llm=llm,
        batch_size=reflection_batch_size,
    )

    print(
        f"[Pipeline] Initial memory bank size: {len(memory_bank)}"
    )

    bucket_logs = {
        "early": [],
        "middle": [],
        "late": [],
    }

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    pending_reflection_sessions = []

    for session_index, session in enumerate(eval_sessions):

        active_turns = []

        total_turns = len(session)

        for turn_index, (user_query, gold_answer) in enumerate(session):

            # Query embedding.
            query_embedding = embed_fn(
                [user_query]
            )[0]

            # Retrieve documents using the original query.
            retrieved_docs = doc_store.retrieve(
                query_embedding,
                top_k=doc_top_k,
            )

            # Optional semi-deep fusion.
            retrieval_query = query_embedding

            if infusion_mode == "semi_deep" and retrieved_docs:

                doc_embeddings = torch.stack(
                    [doc.embedding for doc in retrieved_docs],
                    dim=0,
                )

                retrieval_query = doc_gate(
                    query_embedding,
                    doc_embeddings,
                )

            # Retrieve memories.
            candidate_memories = memory_bank.retrieve_top_k(
                retrieval_query,
                top_k=top_k,
            )

            selected_memories = []
            selected_log_probs = None

            # ------------------------------------------------
            # Reranking
            # ------------------------------------------------

            if candidate_memories:

                candidate_embeddings = torch.stack(
                    [
                        memory.embedding
                        for memory in candidate_memories
                    ],
                    dim=0,
                )

                scores = reranker(
                    retrieval_query,
                    candidate_embeddings,
                )

                selected_indices, selected_log_probs = (
                    reranker.sample_top_m(
                        scores,
                        top_m=top_m,
                        tau=tau,
                    )
                )

                selected_memories = [
                    candidate_memories[i]
                    for i in selected_indices
                ]

            # ------------------------------------------------
            # Prompt construction
            # ------------------------------------------------

            prompt = build_msc_prompt(
                user_query=user_query,
                session_turns=active_turns,
                memories=selected_memories,
                docs=retrieved_docs,
                infusion_mode=infusion_mode,
            )

            # ------------------------------------------------
            # One LLM call: generation + citation
            # ------------------------------------------------

            predicted_answer, cited_indices = (
                llm.generate_and_cite(
                    prompt,
                    len(selected_memories),
                )
            )

            # ------------------------------------------------
            # Local reward calculation + RL update
            # ------------------------------------------------

            rl_loss = 0.0

            if (
                selected_memories
                and selected_log_probs is not None
            ):

                rewards = calculate_local_rewards(
                    query_emb=retrieval_query,
                    selected_memories=selected_memories,
                    cited_indices=cited_indices,
                )

                rl_loss = reinforce_update(
                    optimizer=optimizer,
                    selected_log_probs=selected_log_probs,
                    rewards=rewards,
                    baseline=baseline,
                )

            # Update current conversation history.
            active_turns.append((
                user_query,
                predicted_answer,
            ))

            bucket = get_turn_bucket(
                turn_index,
                total_turns,
            )

            bucket_logs[bucket].append({
                "llm_name": llm_name,
                "infusion_mode": infusion_mode,
                "session": session_index,
                "turn": turn_index,
                "cited_count": len(cited_indices),
                "selected_memory_count": len(selected_memories),
                "rl_loss": rl_loss,
                "prediction": predicted_answer,
                "gold": gold_answer,
            })

            print(
                f"[Evaluation] Session {session_index + 1}/"
                f"{len(eval_sessions)} | "
                f"Turn {turn_index + 1}/{total_turns} | "
                f"Memories {len(selected_memories)} | "
                f"Citations {len(cited_indices)}"
            )

        # ----------------------------------------------------
        # Batch retrospective reflection
        # ----------------------------------------------------

        pending_reflection_sessions.append(active_turns)

        if (
            len(pending_reflection_sessions)
            >= reflection_batch_size
        ):

            combined_turns = flatten_sessions(
                pending_reflection_sessions
            )

            print(
                "[Reflection] Updating memory bank from "
                f"{len(pending_reflection_sessions)} sessions."
            )

            memory_bank.prospective_reflection(
                combined_turns,
                llm.extract_topics,
            )

            pending_reflection_sessions = []

            print(
                f"[Reflection] Memory bank size: {len(memory_bank)}"
            )

    # Process remaining sessions that did not fill a batch.
    if pending_reflection_sessions:

        combined_turns = flatten_sessions(
            pending_reflection_sessions
        )

        print(
            "[Reflection] Processing final partial batch."
        )

        memory_bank.prospective_reflection(
            combined_turns,
            llm.extract_topics,
        )

    return bucket_logs, memory_bank


# ============================================================
# Results
# ============================================================

def save_results(
    bucket_logs: Dict[str, List[Dict[str, Any]]],
    output_path: str,
):
    """
    Saves evaluation results to JSON.
    """

    output = {
        bucket: records
        for bucket, records in bucket_logs.items()
    }

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"[Results] Saved to {path.resolve()}")


def print_summary(
    bucket_logs: Dict[str, List[Dict[str, Any]]],
):
    """
    Prints basic evaluation statistics.
    """

    print("\n========== Evaluation Summary ==========")

    for bucket, records in bucket_logs.items():

        if not records:
            print(f"{bucket}: no records")
            continue

        average_citations = sum(
            record["cited_count"]
            for record in records
        ) / len(records)

        average_loss = sum(
            record["rl_loss"]
            for record in records
        ) / len(records)

        print(
            f"{bucket.upper()}: "
            f"turns={len(records)}, "
            f"average citations={average_citations:.3f}, "
            f"average RL loss={average_loss:.4f}"
        )

    total = sum(
        len(records)
        for records in bucket_logs.values()
    )

    print(f"Total evaluation turns: {total}")


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Rate-limited RMM + RL + document infusion."
    )

    parser.add_argument(
        "--provider",
        choices=["openai", "gemini"],
        default="openai",
    )

    parser.add_argument(
        "--mode",
        choices=["shallow", "semi_deep", "deep"],
        default="shallow",
    )

    parser.add_argument(
        "--model",
        default=None,
    )

    parser.add_argument(
        "--history-sessions",
        type=int,
        default=DEFAULT_HISTORY_SESSIONS,
    )

    parser.add_argument(
        "--max-sessions",
        type=int,
        default=DEFAULT_MAX_SESSIONS,
    )

    parser.add_argument(
        "--reflection-batch-size",
        type=int,
        default=DEFAULT_REFLECTION_BATCH_SIZE,
    )

    parser.add_argument(
        "--request-interval",
        type=float,
        default=DEFAULT_REQUEST_INTERVAL,
    )

    parser.add_argument(
        "--merge-threshold",
        type=float,
        default=DEFAULT_MEMORY_MERGE_THRESHOLD,
    )

    parser.add_argument(
        "--output",
        default="results/rmm_results.json",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Embeddings
    # --------------------------------------------------------

    embed_fn = build_minilm_embed_fn()

    # --------------------------------------------------------
    # Load MSC
    # --------------------------------------------------------

    history_sessions, eval_sessions = load_parlai_msc_sessions(
        split="train",
        session_levels=(1, 2, 3, 4, 5),
        history_session_count=args.history_sessions,
        max_sessions=args.max_sessions,
    )

    print(
        f"[MSC] Loaded {len(history_sessions)} history sessions "
        f"and {len(eval_sessions)} evaluation sessions."
    )

    msc_records = [
        {"turns": session}
        for session in (history_sessions + eval_sessions)
    ]

    # --------------------------------------------------------
    # Direct Document Store
    # --------------------------------------------------------

    doc_store = DirectDocumentStore(
        embed_fn=embed_fn
    )

    doc_store.add_documents([
        {
            "id": "msc_ext_doc_1",
            "title": "Lifestyle & Hobby Reference",
            "text": (
                "Consistent weekly practice, outdoor exercise, "
                "and balanced meal preparation can support "
                "long-term routines. Personal goals and preferences "
                "should be considered when providing suggestions."
            ),
        }
    ])

    # --------------------------------------------------------
    # Rate limiter
    # --------------------------------------------------------

    limiter = PacingRateLimiter(
        min_interval_sec=args.request_interval,
        max_retries=6,
        base_backoff_sec=10.0,
        max_backoff_sec=180.0,
    )

    # --------------------------------------------------------
    # Select exactly one provider
    # --------------------------------------------------------

    if args.provider == "openai":

        model = args.model or DEFAULT_MODEL_OPENAI

        llm = OpenAIBackend(
            model=model,
            reasoning_effort="low",
            rate_limiter=limiter,
        )

    else:

        model = args.model or DEFAULT_MODEL_GEMINI

        llm = GeminiBackend(
            model=model,
            rate_limiter=limiter,
        )

    print(f"[LLM] Provider: {args.provider}")
    print(f"[LLM] Model: {model}")
    print(f"[LLM] Infusion mode: {args.mode}")
    print(
        f"[Rate limiter] Minimum interval: "
        f"{args.request_interval} seconds"
    )

    # --------------------------------------------------------
    # Run one experiment
    # --------------------------------------------------------

    bucket_logs, memory_bank = run_msc_combined_pipeline(
        msc_records=msc_records,
        doc_store=doc_store,
        embed_fn=embed_fn,
        llm=llm,
        llm_name=model,
        infusion_mode=args.mode,
        history_session_count=args.history_sessions,
        top_k=20,
        top_m=5,
        doc_top_k=3,
        lr=1e-3,
        tau=0.5,
        baseline=0.0,
        reflection_batch_size=args.reflection_batch_size,
        merge_threshold=args.merge_threshold,
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    print(
        f"\n[Memory Bank] Final entries: {len(memory_bank)}"
    )

    print_summary(bucket_logs)

    save_results(
        bucket_logs,
        args.output,
    )


if __name__ == "__main__":
    main()
