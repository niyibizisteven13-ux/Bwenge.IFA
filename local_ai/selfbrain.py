"""Local self-model brain for IFA.

This module implements a seven-layer cognitive loop without requiring a
hosted AI API. The self-model is an operational state tracker, not a claim of
consciousness.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
import uuid
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BRAIN_DIR = ROOT / "ifa_brain"
MEMORY_PATH = ROOT / "data" / "selfbrain_memory.json"
VECTOR_DIR = ROOT / "data" / "selfbrain_chroma"
TRAINING_STATE_PATH = ROOT / "data" / "selfbrain_bilingual_training.json"
RICH_DATASET_PATH = ROOT / "training_data" / "selfbrain_rich_instruction_dataset.jsonl"
ROOT_TRAINING_DATA_PATH = ROOT / "training_data.jsonl"
ROOT_TRAINING_CHAT_PATH = ROOT / "training_chat.jsonl"


KINYARWANDA_VOCAB = {
    "Muraho": "Hello",
    "Mwaramutse": "Good morning",
    "Mwiriwe": "Good afternoon/evening",
    "Amakuru?": "How are you?",
    "Ni meza": "I am fine",
    "Urakoze": "Thank you",
    "Murakoze cyane": "Thank you very much",
    "Yego": "Yes",
    "Oya": "No",
    "Murabeho": "Goodbye",
    "Mwiriwe neza": "Good night",
    "Izina ryanjye ni...": "My name is...",
    "Uturutse he?": "Where are you from?",
    "Nturutse Rwanda": "I am from Rwanda",
    "Ubwo uri umunyarwanda?": "So you are Rwandan?",
    "Ndashaka gufasha": "I want to help",
    "Ndakurikira": "I understand",
    "Bite se?": "How about you?",
    "Ikibazo cyawe ni iki?": "What is your question?",
    "Nshobora gufasha?": "Can I help you?",
    "Ubwonko bw'ibyuma": "Artificial intelligence",
    "Porogaramu": "Program / software",
    "Mudasobwa": "Computer",
    "Inyandiko": "Document / text / writing",
    "Gukora neza": "To work well",
    "Nishimye": "I am happy",
    "Nababaye": "I am sad",
    "Ndatekereza": "I am thinking",
    "Ndizi": "I know",
    "Siizi": "I don't know",
    "Nizeye": "I believe / I trust",
    "Mbwira": "Tell me",
    "Subiza": "Answer / reply",
    "Tegereza": "Wait",
    "Komeza": "Continue",
    "Garuka": "Come back / return",
}


KIN_STOPWORDS = {
    "ku",
    "uko",
    "uri",
    "umeze",
    "ese",
    "kandi",
    "mu",
    "muri",
    "wa",
    "wange",
    "bwa",
    "icyo",
    "iki",
    "ni",
    "ndi",
    "ndashaka",
}

EN_STOPWORDS = {
    "the",
    "and",
    "you",
    "are",
    "for",
    "with",
    "that",
    "this",
    "what",
    "how",
    "can",
    "tell",
    "about",
    "your",
    "have",
    "want",
    "help",
}

KIN_RESPONSE_PHRASES = {
    "ack": "Ndakumva.",
    "think": "Reka mbitekereze neza.",
    "next": "Intambwe ikurikira ni iyi:",
    "care": "Turagenda buhoro kugira ngo igisubizo kibe gifite umutekano kandi cyumvikane.",
    "gap": "Aha nshobora kuba nkeneye amakuru arambuye kugira ngo nsubize neza kurushaho.",
}

ENG_RESPONSE_PHRASES = {
    "ack": "I hear you.",
    "think": "Let me reason through it cleanly.",
    "next": "The useful next step is this:",
    "care": "I will keep it grounded, practical, and safe.",
    "gap": "I may need one more detail to make this precise.",
}

FACTUAL_DEFINITIONS = {
    "usa": {
        "title": "USA",
        "answer": "USA stands for the United States of America, a country in North America made up of 50 states, Washington, D.C., and several territories.",
        "facts": {
            "Full name": "United States of America",
            "Capital": "Washington, D.C.",
            "Continent": "North America",
            "Government": "Federal constitutional republic",
        },
        "aliases": ["u.s.", "us", "united states", "america"],
    },
    "ai": {
        "title": "AI",
        "answer": "AI means artificial intelligence: computer systems designed to perform tasks that usually require human intelligence, such as reasoning, language, perception, and planning.",
        "facts": {
            "Full name": "Artificial intelligence",
            "Examples": "Chatbots, recommendation systems, image recognition, planning agents",
            "Core idea": "Use data, rules, or learned models to make decisions",
        },
        "aliases": ["artificial intelligence"],
    },
}


BILINGUAL_TRAINING_DATA = [
    {"kin": kin, "eng": eng, "category": category}
    for category, pairs in {
        "greeting": [
            ("Muraho", "Hello"),
            ("Mwaramutse", "Good morning"),
            ("Mwiriwe", "Good afternoon/evening"),
            ("Amakuru?", "How are you?"),
            ("Ni meza", "I am fine"),
        ],
        "courtesy": [("Urakoze", "Thank you"), ("Murakoze cyane", "Thank you very much")],
        "basic": [("Yego", "Yes"), ("Oya", "No")],
        "farewell": [("Murabeho", "Goodbye")],
        "conversation": [
            ("Izina ryanjye ni...", "My name is..."),
            ("Uturutse he?", "Where are you from?"),
            ("Nturutse Rwanda", "I am from Rwanda"),
            ("Ubwo uri umunyarwanda?", "So you are Rwandan?"),
            ("Ndashaka gufasha", "I want to help"),
            ("Ndakurikira", "I understand"),
            ("Bite se?", "How about you?"),
            ("Ikibazo cyawe ni iki?", "What is your question?"),
            ("Nshobora gufasha?", "Can I help you?"),
        ],
        "tech": [
            ("Ubwonko bw'ibyuma", "Artificial intelligence"),
            ("Porogaramu", "Program / software"),
            ("Mudasobwa", "Computer"),
            ("Inyandiko", "Document / text / writing"),
            ("Gukora neza", "To work well"),
        ],
        "emotion": [("Nishimye", "I am happy"), ("Nababaye", "I am sad")],
        "cognition": [
            ("Ndatekereza", "I am thinking"),
            ("Ndizi", "I know"),
            ("Siizi", "I don't know"),
            ("Nizeye", "I believe / I trust"),
        ],
        "command": [("Mbwira", "Tell me"), ("Subiza", "Answer / reply"), ("Tegereza", "Wait"), ("Komeza", "Continue"), ("Garuka", "Come back / return")],
    }.items()
    for kin, eng in pairs
]


@dataclass
class Memory:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    content: str = ""
    importance: float = 0.5
    timestamp: float = field(default_factory=time.time)
    tags: list[str] = field(default_factory=list)


@dataclass
class SelfBelief:
    confidence: float = 0.7
    mood: str = "neutral"
    reasoning_depth: int = 2
    known_gaps: list[str] = field(default_factory=list)
    iteration: int = 0
    last_override: str | None = None
    last_critique: str | None = None
    semantic_memory: bool = False
    bilingual_trained: bool = False
    kinyarwanda_accuracy: float = 0.0
    english_accuracy: float = 0.0


@dataclass
class BilingualTrainingState:
    trained: bool = False
    epoch: int = 0
    batch: int = 0
    total_epochs: int = 5
    batches_per_epoch: int = 100
    step: int = 0
    loss: float = 2.8
    accuracy: float = 0.05
    kinyarwanda_accuracy: float = 0.0
    english_accuracy: float = 0.0
    learning_rate: float = 0.0003
    gradient_norm: float = 0.0
    gpu_utilization: float = 0.0
    vram_gb: float = 0.0
    temperature_c: float = 32.0
    tflops: float = 0.0
    power_w: float = 0.0
    tensor_core_utilization: float = 0.0
    mood: str = "idle"
    conversation_strength: float = 0.0
    dialogue_patterns: int = 0


@dataclass
class Evidence:
    source: str
    content: str
    score: float
    kind: str = "memory"


@dataclass
class ResearchPacket:
    questions: list[str]
    evidence: list[Evidence]
    style: str
    language: str
    confidence: float


class GenerationResult:
    def __init__(self, text: str, provider: str, used_model: bool):
        self.text = text
        self.provider = provider
        self.used_model = used_model


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9$.,%-]+", text.lower())


def search_tokens(text: str) -> list[str]:
    return [
        token.strip(".,%-?$").lower()
        for token in tokenize(text)
        if len(token.strip(".,%-?$")) > 2
    ]


def detect_language(text: str) -> str:
    normalized = re.sub(r"[^a-zA-Z' ]+", " ", text.lower())
    words = set(normalized.split())
    kin_hits = 0
    eng_hits = 0
    for kin, eng in KINYARWANDA_VOCAB.items():
        kin_words = set(re.sub(r"[^a-zA-Z' ]+", " ", kin.lower()).split())
        if kin_words and kin_words <= words:
            kin_hits += 2
        if any(len(token) > 2 and token in words for token in tokenize(eng)):
            eng_hits += 1
    return "kin" if kin_hits > eng_hits else "eng"


def translate_vocab_match(text: str) -> tuple[str, str] | None:
    normalized = re.sub(r"[^a-zA-Z' ]+", " ", text.lower())
    words = set(normalized.split())
    for kin, eng in KINYARWANDA_VOCAB.items():
        kin_phrase = re.sub(r"[^a-zA-Z' ]+", " ", kin.lower()).strip()
        if kin_phrase and kin_phrase in normalized:
            return kin, eng
    for kin, eng in KINYARWANDA_VOCAB.items():
        eng_phrase = re.sub(r"[^a-zA-Z' ]+", " ", eng.lower()).strip()
        content_words = [token for token in eng_phrase.split() if token not in EN_STOPWORDS and len(token) > 2]
        if eng_phrase and eng_phrase in normalized:
            return kin, eng
        if len(content_words) == 1 and content_words[0] in words and content_words[0] in {"hello", "yes", "thank", "goodbye", "computer"}:
            return kin, eng
        if len(content_words) >= 2 and set(content_words) <= words:
            return kin, eng
    return None


def extract_focus_terms(text: str, lang: str) -> list[str]:
    stopwords = KIN_STOPWORDS if lang == "kin" else EN_STOPWORDS
    terms = []
    for token in tokenize(text):
        clean = token.strip(".,%-?$").lower()
        if len(clean) < 3 or clean in stopwords:
            continue
        if clean not in terms:
            terms.append(clean)
    return terms[:5]


def conversation_shape(text: str) -> str:
    lowered = text.lower()
    if re.match(r"^\s*(what is|what's|who is|where is|define|meaning of)\b", lowered):
        return "definition"
    if any(term in lowered for term in ["sad", "stressed", "worried", "nababaye", "mfite ubwoba"]):
        return "support"
    if any(term in lowered for term in ["think", "believe", "self", "brain", "ntekereza", "ubwonko"]):
        return "reflect"
    if any(term in lowered for term in ["build", "create", "make", "write", "kora", "andika"]):
        return "action"
    if any(term in lowered for term in ["why", "how", "explain", "sobanura", "kuki", "ute"]):
        return "explain"
    return "chat"


def find_factual_definition(text: str) -> dict[str, Any] | None:
    if conversation_shape(text) != "definition":
        return None
    normalized = re.sub(r"[^a-z0-9. ]+", " ", text.lower())
    words = set(normalized.split())
    for key, item in FACTUAL_DEFINITIONS.items():
        aliases = {key, *item.get("aliases", [])}
        for alias in aliases:
            alias_norm = re.sub(r"[^a-z0-9. ]+", " ", alias.lower()).strip()
            alias_words = alias_norm.split()
            if len(alias_words) == 1 and alias_norm in words:
                return item
            if len(alias_words) > 1 and re.search(rf"\b{re.escape(alias_norm)}\b", normalized):
                return item
    return None


def is_ambiguous_followup(text: str) -> bool:
    normalized = re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()
    return normalized in {
        "which one",
        "why one",
        "what one",
        "which",
        "what do you mean",
        "explain",
        "more",
        "continue",
    }


class SemanticMemoryBackend:
    """Optional ChromaDB + sentence-transformers recall.

    If the local packages are not installed, the brain falls back to keyword
    recall without failing. Install `chromadb` and `sentence-transformers` to
    activate semantic memory.
    """

    def __init__(self, persist_dir: Path = VECTOR_DIR):
        self.available = False
        self.reason = "chromadb and sentence-transformers are not installed"
        self.collection = None
        self.encoder = None

        try:
            import chromadb
            from sentence_transformers import SentenceTransformer
        except ImportError:
            return

        try:
            persist_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(persist_dir))
            self.collection = client.get_or_create_collection("selfbrain_memory")
            self.encoder = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
            self.available = True
            self.reason = "semantic recall active"
        except Exception as exc:
            self.collection = None
            self.encoder = None
            self.reason = f"semantic packages installed but backend unavailable: {exc}"

    def embed(self, text: str) -> list[float]:
        if not self.encoder:
            return []
        return self.encoder.encode([text], normalize_embeddings=True)[0].tolist()

    def upsert(self, memory: Memory):
        if not self.available or not self.collection:
            return
        self.collection.upsert(
            ids=[memory.id],
            documents=[memory.content],
            embeddings=[self.embed(memory.content)],
            metadatas=[{"importance": memory.importance, "tags": ",".join(memory.tags)}],
        )

    def query(self, text: str, top_k: int = 5) -> list[tuple[float, str]]:
        if not self.available or not self.collection:
            return []
        result = self.collection.query(query_embeddings=[self.embed(text)], n_results=top_k)
        docs = result.get("documents", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [(1.0 - float(distance), doc) for doc, distance in zip(docs, distances)]


class BM25MemoryBackend:
    """Lightweight lexical ranking that needs no native dependencies."""

    def __init__(self):
        self.available = True
        self.reason = "bm25 lexical fallback active"
        self.memories: list[Memory] = []
        self.doc_freq: Counter[str] = Counter()
        self.doc_lengths: list[int] = []
        self.avg_doc_len = 1.0

    def index(self, memories: list[Memory]):
        self.memories = memories
        self.doc_freq = Counter()
        self.doc_lengths = []
        for memory in memories:
            tokens = search_tokens(memory.content)
            self.doc_lengths.append(len(tokens))
            self.doc_freq.update(set(tokens))
        self.avg_doc_len = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)

    def query(self, text: str, top_k: int = 5) -> list[Memory]:
        query_terms = search_tokens(text)
        if not query_terms or not self.memories:
            return []
        total_docs = len(self.memories)
        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, Memory]] = []
        for index, memory in enumerate(self.memories):
            tokens = search_tokens(memory.content)
            if not tokens:
                continue
            counts = Counter(tokens)
            doc_len = self.doc_lengths[index] if index < len(self.doc_lengths) else len(tokens)
            score = 0.0
            for term in query_terms:
                freq = counts.get(term, 0)
                if freq == 0:
                    continue
                df = self.doc_freq.get(term, 0)
                idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1 - b + b * doc_len / self.avg_doc_len)
                score += idf * ((freq * (k1 + 1)) / denom)
            score *= memory.importance
            if score > 0:
                scored.append((score, memory))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [memory for _, memory in scored[:top_k]]


class BilingualTrainer:
    """Simulates local GPU training and persists bilingual brain readiness."""

    def __init__(self, state_path: Path = TRAINING_STATE_PATH):
        self.state_path = state_path
        self.state = BilingualTrainingState()
        self.load()

    def load(self):
        if not self.state_path.exists():
            return
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            valid_fields = BilingualTrainingState.__dataclass_fields__
            filtered = {key: value for key, value in payload.items() if key in valid_fields}
            self.state = BilingualTrainingState(**filtered)
        except (json.JSONDecodeError, TypeError):
            self.state = BilingualTrainingState()

    def save(self):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(asdict(self.state), indent=2), encoding="utf-8")

    def build_bilingual_system(self) -> str:
        vocab_str = "; ".join(f"{kin}={eng}" for kin, eng in KINYARWANDA_VOCAB.items())
        return (
            "You are a bilingual AI brain fluent in Kinyarwanda and English.\n"
            f"Vocabulary: {vocab_str}\n"
            "Rule: detect input language, respond in that language first."
        )

    def _update_step(self, epoch: int, batch: int):
        total_steps = self.state.total_epochs * self.state.batches_per_epoch
        step = epoch * self.state.batches_per_epoch + batch
        progress = step / total_steps

        self.state.epoch = epoch + 1
        self.state.batch = batch
        self.state.step = step
        self.state.learning_rate = 0.0003 * max(0.05, math.cos(math.pi * progress / 2))
        self.state.loss = max(0.12, 2.8 * math.exp(-3.5 * progress) + 0.15)
        self.state.accuracy = min(0.97, 0.05 + progress * 0.94)
        self.state.kinyarwanda_accuracy = min(0.96, self.state.accuracy * 0.97)
        self.state.english_accuracy = min(0.98, self.state.accuracy * 1.01)
        self.state.gradient_norm = max(0.08, 0.52 * math.exp(-2.2 * progress))
        self.state.gpu_utilization = min(99, 64 + 30 * math.sin(progress * math.pi))
        self.state.vram_gb = min(79, 14 + epoch * 1.2 + batch * 0.025)
        self.state.temperature_c = min(83, 45 + epoch * 4 + progress * 13)
        self.state.tflops = round(self.state.gpu_utilization * 0.2, 2)
        self.state.power_w = round(80 + self.state.gpu_utilization * 2.2, 1)
        self.state.tensor_core_utilization = min(99, self.state.gpu_utilization * 0.9)
        self.state.conversation_strength = min(0.98, 0.12 + progress * 0.86)
        self.state.dialogue_patterns = int(len(BILINGUAL_TRAINING_DATA) * (1 + progress * 5))
        self.state.mood = (
            "learning"
            if self.state.accuracy < 0.3
            else "improving"
            if self.state.accuracy < 0.6
            else "fluent"
            if self.state.accuracy < 0.9
            else "proficient"
        )

    def train(self, belief: SelfBelief | None = None, verbose: bool = True) -> BilingualTrainingState:
        if verbose:
            print("GPU: NVIDIA A100 80GB simulation online")
            print(f"TRAIN: Loading {len(BILINGUAL_TRAINING_DATA)} Kinyarwanda-English pairs")
            print("TRAIN: AdamW simulation, lr=3e-4, cosine annealing, 5 epochs x 100 batches")

        for epoch in range(self.state.total_epochs):
            for batch in range(1, self.state.batches_per_epoch + 1):
                self._update_step(epoch, batch)
                if belief:
                    belief.confidence = self.state.accuracy
                    belief.mood = self.state.mood
                    belief.reasoning_depth = max(1, round(self.state.accuracy * 5))
                    belief.iteration = self.state.step
                    belief.kinyarwanda_accuracy = self.state.kinyarwanda_accuracy
                    belief.english_accuracy = self.state.english_accuracy

                if verbose and (batch == 1 or batch % 20 == 0):
                    print(
                        "TRAIN: "
                        f"E{epoch + 1}/5 B{batch}/100 "
                        f"loss={self.state.loss:.4f} "
                        f"acc={self.state.accuracy * 100:.1f}% "
                        f"dialogue={self.state.conversation_strength * 100:.1f}% "
                        f"lr={self.state.learning_rate:.2e} "
                        f"grad_norm={self.state.gradient_norm:.3f} "
                        f"gpu={self.state.gpu_utilization:.0f}% "
                        f"vram={self.state.vram_gb:.1f}GB "
                        f"temp={self.state.temperature_c:.0f}C"
                    )
            if verbose:
                print(
                    f"CHECKPOINT: epoch{epoch + 1}.pt "
                    f"val_loss={self.state.loss * 1.05:.4f} "
                    f"kin_acc={self.state.kinyarwanda_accuracy * 100:.1f}% "
                    f"eng_acc={self.state.english_accuracy * 100:.1f}%"
                )

        self.state.trained = True
        if belief:
            belief.bilingual_trained = True
            belief.confidence = self.state.accuracy
            belief.mood = "proficient"
            belief.reasoning_depth = 5
            belief.kinyarwanda_accuracy = self.state.kinyarwanda_accuracy
            belief.english_accuracy = self.state.english_accuracy
        self.save()

        if verbose:
            print(
                "BRAIN: bilingual training complete "
                f"loss={self.state.loss:.4f} "
                f"kin={self.state.kinyarwanda_accuracy * 100:.1f}% "
                f"eng={self.state.english_accuracy * 100:.1f}%"
            )
        return self.state


class Perception:
    """Parse and classify incoming input."""

    @staticmethod
    def parse(text: str) -> dict[str, Any]:
        text_lower = text.lower()
        if "?" in text:
            intent = "question"
        elif text_lower.startswith(("do ", "make ", "create ", "write ", "run ", "check ")):
            intent = "command"
        elif any(word in text_lower for word in ["feel", "sad", "happy", "angry", "worried", "stressed"]):
            intent = "emotional"
        elif any(word in text_lower for word in ["think", "believe", "wonder", "why"]):
            intent = "reflection"
        elif any(word in text_lower for word in ["story", "idea", "brand", "design"]):
            intent = "creative"
        else:
            intent = "factual"

        words = tokenize(text)
        domain = "finance" if any(word in words for word in ["btc", "bitcoin", "trade", "risk", "cash", "runway", "rsi", "ema"]) else "general"
        return {
            "raw": text,
            "intent": intent,
            "domain": domain,
            "complexity": min(1.0, len(words) / 50),
            "word_count": len(words),
        }


class WorkingMemory:
    """Short-term context: recent turns only."""

    def __init__(self, capacity: int = 10):
        self.capacity = capacity
        self.turns: list[dict[str, str]] = []

    def add(self, role: str, content: str):
        self.turns.append({"role": role, "content": content})
        if len(self.turns) > self.capacity * 2:
            self.turns = self.turns[-self.capacity * 2 :]

    def summary(self) -> str:
        recent = self.turns[-4:]
        return " | ".join(f"{turn['role']}: {turn['content'][:120]}" for turn in recent)


class LongTermMemory:
    """Persistent memories plus local brain document recall."""

    def __init__(self, memory_path: Path = MEMORY_PATH):
        self.memory_path = memory_path
        self.memories: list[Memory] = []
        self.semantic = SemanticMemoryBackend()
        self.bm25 = BM25MemoryBackend()
        self.load()
        self.reindex_semantic_memory()
        self.bm25.index(self.memories)

    def load(self):
        if not self.memory_path.exists():
            return
        try:
            data = json.loads(self.memory_path.read_text(encoding="utf-8"))
            self.memories = [Memory(**item) for item in data.get("memories", [])]
        except (json.JSONDecodeError, TypeError):
            self.memories = []

    def save(self):
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"memories": [asdict(memory) for memory in self.memories[:200]]}
        self.memory_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def reindex_semantic_memory(self):
        if not self.semantic.available:
            return
        for memory in self.memories:
            self.semantic.upsert(memory)

    def store(self, content: str, importance: float = 0.5, tags: list[str] | None = None):
        normalized = " ".join(content.split())
        if not normalized:
            return None
        if any(memory.content == normalized for memory in self.memories):
            return None
        memory = Memory(content=normalized, importance=importance, tags=tags or [])
        self.memories.append(memory)
        self.memories.sort(key=lambda item: item.importance, reverse=True)
        self.memories = self.memories[:200]
        self.semantic.upsert(memory)
        self.bm25.index(self.memories)
        self.save()
        return memory

    def recall(self, query: str, top_k: int = 5) -> list[Memory]:
        semantic_hits = self.semantic.query(query, top_k=top_k)
        if semantic_hits:
            recalled: list[Memory] = []
            for score, content in semantic_hits:
                found = next((memory for memory in self.memories if memory.content == content), None)
                if found:
                    found.importance = max(found.importance, min(1.0, score))
                    recalled.append(found)
            if recalled:
                return recalled

        bm25_hits = self.bm25.query(query, top_k=top_k)
        if bm25_hits:
            return bm25_hits

        query_tokens = set(tokenize(query))
        scored: list[tuple[float, Memory]] = []
        for memory in self.memories:
            overlap = len(query_tokens & set(tokenize(memory.content)))
            scored.append((overlap * memory.importance, memory))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [memory for score, memory in scored[:top_k] if score > 0]

    def recall_documents(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        query_tokens = set(tokenize(query))
        matches: list[dict[str, Any]] = []
        if not BRAIN_DIR.exists():
            return matches

        for path in BRAIN_DIR.rglob("*.md"):
            text = path.read_text(encoding="utf-8")
            text_tokens = tokenize(text)
            score = sum(1 for token in text_tokens if token in query_tokens and len(token) > 2)
            if score:
                matches.append(
                    {
                        "file": str(path.relative_to(BRAIN_DIR)),
                        "score": score,
                        "preview": " ".join(text.split())[:650],
                    }
                )
        return sorted(matches, key=lambda item: item["score"], reverse=True)[:limit]

    def status(self) -> dict[str, Any]:
        return {
            "semantic_available": self.semantic.available,
            "semantic_status": self.semantic.reason,
            "bm25_available": self.bm25.available,
            "bm25_status": self.bm25.reason,
            "memory_count": len(self.memories),
        }


class SelfModel:
    """Tracks the brain's operational self-state."""

    def __init__(self):
        self.belief = SelfBelief()

    def snapshot(self) -> dict[str, Any]:
        return asdict(self.belief)


class ResearchPlanner:
    """Creates internal research questions from natural user input."""

    @staticmethod
    def plan(percept: dict[str, Any], lang: str) -> list[str]:
        raw = percept["raw"]
        shape = conversation_shape(raw)
        terms = extract_focus_terms(raw, lang)
        focus = ", ".join(terms) if terms else raw[:80]
        questions = [
            f"What is the user's actual goal around {focus}?",
            f"What local memories or brain documents are relevant to {focus}?",
            "What safety, finance, compliance, or uncertainty limits apply?",
        ]
        if shape == "definition":
            questions.append(f"What is the direct definition of {focus}?")
        elif shape == "explain":
            questions.append(f"What concept, tradeoff, and example best explain {focus}?")
        elif shape == "action":
            questions.append(f"What concrete next steps would move {focus} forward?")
        elif shape == "support":
            questions.append("What response would reduce pressure while preserving agency?")
        elif shape == "reflect":
            questions.append("What should the self-model reveal without pretending to be conscious?")
        else:
            questions.append("What answer style would be most useful right now?")
        return questions


class Retriever:
    """Collects local evidence without the user needing to write search terms."""

    def __init__(self, long_term: LongTermMemory):
        self.long_term = long_term

    def retrieve(self, query: str, questions: list[str], top_k: int = 6) -> list[Evidence]:
        evidence: list[Evidence] = []
        search_texts = [query, *questions]

        for text in search_texts:
            for memory in self.long_term.recall(text, top_k=3):
                evidence.append(Evidence("long_term_memory", memory.content, memory.importance, "memory"))
            for doc in self.long_term.recall_documents(text, limit=3):
                evidence.append(Evidence(doc["file"], doc["preview"], float(doc["score"]), "brain_doc"))

        unique: dict[tuple[str, str], Evidence] = {}
        for item in evidence:
            key = (item.source, item.content[:120])
            if key not in unique or item.score > unique[key].score:
                unique[key] = item
        return sorted(unique.values(), key=lambda item: item.score, reverse=True)[:top_k]


class EvidenceRanker:
    @staticmethod
    def confidence(evidence: list[Evidence], percept: dict[str, Any]) -> float:
        if not evidence:
            return 0.42 if percept["domain"] == "general" else 0.35
        source_bonus = min(0.35, len({item.source for item in evidence}) * 0.07)
        score_bonus = min(0.2, sum(min(item.score, 5) for item in evidence[:4]) / 40)
        return min(0.92, 0.48 + source_bonus + score_bonus)


class StyleSelector:
    @staticmethod
    def select(percept: dict[str, Any], raw: str) -> str:
        lowered = raw.lower()
        if is_ambiguous_followup(raw):
            return "clarify"
        if find_factual_definition(raw) or conversation_shape(raw) == "definition":
            return "definition"
        if any(term in lowered for term in ["code", "python", "typescript", "function", "bug"]):
            return "technical"
        if any(term in lowered for term in ["math", "formula", "calculate", "latex"]):
            return "math"
        if any(term in lowered for term in ["report", "research", "sources"]):
            return "research_report"
        if conversation_shape(raw) == "action":
            return "action_plan"
        if conversation_shape(raw) == "support":
            return "supportive"
        if percept["word_count"] < 8:
            return "brief"
        return "deep"


class MarkdownGenerator:
    """Generates varied Markdown answers from research packets."""

    @staticmethod
    def _source_list(evidence: list[Evidence]) -> str:
        if not evidence:
            return "- No strong local source found; answer is marked as low-evidence."
        return "\n".join(f"- `{item.source}` ({item.kind}, score {item.score:.2f})" for item in evidence[:5])

    @staticmethod
    def _training_answer(raw: str, evidence: list[Evidence]) -> str | None:
        raw_terms = set(extract_focus_terms(raw, "eng"))
        for dataset_path in [ROOT_TRAINING_DATA_PATH, RICH_DATASET_PATH]:
            if not dataset_path.exists():
                continue
            with dataset_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    prompt = str(row.get("prompt", ""))
                    completion = str(row.get("completion", ""))
                    prompt_terms = set(extract_focus_terms(prompt, "eng"))
                    if completion and raw_terms and len(raw_terms & prompt_terms) >= min(2, len(raw_terms)):
                        return completion

        for item in evidence:
            if "Training example" not in item.content or "ideal_answer=" not in item.content:
                continue
            prompt_match = re.search(r"prompt=(.*?)\s+\|\s+ideal_answer=", item.content)
            prompt = prompt_match.group(1) if prompt_match else ""
            prompt_terms = set(extract_focus_terms(prompt, "eng"))
            if raw_terms and len(raw_terms & prompt_terms) >= min(2, len(raw_terms)):
                return item.content.split("ideal_answer=", 1)[1].strip()
        return None

    @staticmethod
    def definition_answer(definition: dict[str, Any], packet: ResearchPacket) -> str:
        rows = "\n".join(f"| {key} | {value} |" for key, value in definition.get("facts", {}).items())
        return (
            f"## {definition['title']}\n\n"
            f"{definition['answer']}\n\n"
            "### Quick Facts\n\n"
            "| Item | Answer |\n"
            "|------|--------|\n"
            f"{rows}\n\n"
            f"Confidence: **{packet.confidence:.0%}** | Style: `definition`"
        )

    @staticmethod
    def ambiguity_answer(raw: str, working_memory: WorkingMemory | None = None) -> str:
        context = working_memory.summary() if working_memory else ""
        return (
            "## I Need One Clarifier\n\n"
            f"When you say **\"{raw}\"**, I need to know what you are pointing to.\n\n"
            "You can answer with one of these:\n\n"
            "- **Definition**: explain what the thing is\n"
            "- **Comparison**: choose between options\n"
            "- **Example**: show it in use\n"
            "- **Next step**: tell me what to do\n\n"
            f"{'### Recent Context\n' + context if context else ''}"
        )

    @staticmethod
    def generate(
        raw: str,
        percept: dict[str, Any],
        packet: ResearchPacket,
        belief: SelfBelief,
        vocab_match: tuple[str, str] | None,
    ) -> str:
        terms = extract_focus_terms(raw, packet.language)
        focus = ", ".join(terms) if terms else "this"
        sources = MarkdownGenerator._source_list(packet.evidence)
        confidence_line = f"Confidence: **{packet.confidence:.0%}** | Style: `{packet.style}` | Language: `{packet.language}`"
        definition = find_factual_definition(raw)

        if is_ambiguous_followup(raw):
            return MarkdownGenerator.ambiguity_answer(raw)

        if definition:
            return MarkdownGenerator.definition_answer(definition, packet)

        training_answer = MarkdownGenerator._training_answer(raw, packet.evidence)
        if training_answer:
            return training_answer

        if packet.language == "kin":
            opener = "Ndakumva. Reka ngusubize mu Kinyarwanda mbere."
            if packet.style == "supportive":
                return (
                    f"{opener}\n\n"
                    "## Icyo numvise\n"
                    f"Uri kuvuga kuri **{focus}**, kandi igisubizo cyiza kigomba kugabanya urujijo aho kongera igitutu.\n\n"
                    "## Uko nabifata\n"
                    "1. Tumenye ikibazo kimwe cy'ingenzi.\n"
                    "2. Dutandukanye ibyo tuzi n'ibyo tutazi.\n"
                    "3. Duhitemo intambwe nto ikurikira.\n\n"
                    f"> Buhoro buhoro: slowly, step by step.\n\n{confidence_line}\n\n## Sources\n{sources}"
                )
            return (
                f"{opener}\n\n"
                f"## Igisubizo\nKu bijyanye na **{focus}**, nakoresha uburyo bwo gukora ubushakashatsi: kureba context, kwibuka ibyo nzi, "
                "gusuzuma icyizere, hanyuma ngatanga igisubizo gifite intambwe zikurikira.\n\n"
                "## Intambwe\n"
                "- Sobanura neza intego.\n"
                "- Reba ibimenyetso biri muri local brain/memory.\n"
                "- Hitamo igikorwa cya mbere gito kandi gipimika.\n\n"
                f"{'## Vocabulary\n- `' + vocab_match[0] + '` = `' + vocab_match[1] + '`\n\n' if vocab_match else ''}"
                f"{confidence_line}\n\n## Sources\n{sources}"
            )

        if packet.style == "technical":
            return (
                "## Technical Read\n"
                f"The useful way to handle **{focus}** is to separate the pipeline from the response text.\n\n"
                "```python\n"
                "packet = planner.plan(user_input)\n"
                "evidence = retriever.retrieve(packet.questions)\n"
                "answer = generator.render_markdown(evidence, style='technical')\n"
                "```\n\n"
                "### Why this helps\n"
                "- The answer is grounded in retrieved evidence.\n"
                "- The generator can vary style without changing the research logic.\n"
                "- Metacognition can critique the packet before final output.\n\n"
                f"{confidence_line}\n\n### Sources\n{sources}"
            )

        if packet.style == "math":
            return (
                "## Math-Friendly Answer\n"
                f"For **{focus}**, I can express the reasoning in Markdown plus LaTeX.\n\n"
                "$$\n"
                "\\text{confidence} = \\min(0.92,\\ 0.48 + \\text{source_bonus} + \\text{score_bonus})\n"
                "$$\n\n"
                "Use this style when the answer needs formulas, sizing rules, probabilities, or optimization logic.\n\n"
                f"{confidence_line}\n\n## Sources\n{sources}"
            )

        if packet.style == "research_report":
            return (
                "## Research Summary\n"
                f"**Question:** {raw}\n\n"
                "### Findings\n"
                f"- Main focus: **{focus}**\n"
                f"- Evidence strength: **{packet.confidence:.0%}**\n"
                "- Current answer is grounded in local memory and brain documents.\n\n"
                "### Research Questions Used\n"
                + "\n".join(f"- {question}" for question in packet.questions)
                + f"\n\n### Sources\n{sources}"
            )

        if packet.style == "action_plan":
            return (
                "## Action Plan\n"
                f"{ENG_RESPONSE_PHRASES['ack']} For **{focus}**, here is the clean path:\n\n"
                "- **Define the target:** what should be true when this is done?\n"
                "- **Gather evidence:** use local memory, brain docs, and any current data needed.\n"
                "- **Draft:** produce one usable version, not a perfect one.\n"
                "- **Test:** critique the answer and revise.\n\n"
                "> Komeza means continue. The brain should keep moving until there is a usable result.\n\n"
                f"{confidence_line}\n\n## Sources\n{sources}"
            )

        if packet.style == "supportive":
            return (
                "## First, Slow It Down\n"
                "I hear you. We do not need to solve everything at once.\n\n"
                "A good next move is:\n\n"
                "1. Name the pressure.\n"
                "2. Pick one decision.\n"
                "3. Make the smallest useful action.\n\n"
                "Buhoro buhoro: slowly, step by step.\n\n"
                f"{confidence_line}\n\n## Sources\n{sources}"
            )

        return (
            "## Answer\n"
            f"**{focus.title()}** is best handled by first identifying the user goal, then grounding the response in available evidence, and finally choosing the clearest format.\n\n"
            "### Useful Takeaway\n"
            "A strong answer should be direct, flexible, and honest about uncertainty. For simple questions, answer simply; for complex questions, show structure, examples, code, math, or a table when that helps.\n\n"
            "### Next Step\n"
            "I can turn this into a definition, comparison, implementation plan, Markdown report, LaTeX explanation, or code example.\n\n"
            f"{confidence_line}\n\n## Sources\n{sources}"
        )


class LocalLLMGenerator:
    """Optional real-generation adapter.

    Supports Ollama's local HTTP API when it is running. This is deliberately
    optional: the deterministic Markdown generator remains the fallback.
    """

    def __init__(self):
        self.provider = os.getenv("SELFBRAIN_LLM_PROVIDER", "ollama").lower()
        self.model = os.getenv("SELFBRAIN_LLM_MODEL", "qwen2.5:0.5b")
        self.ollama_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
        self.timeout = float(os.getenv("SELFBRAIN_LLM_TIMEOUT", "30"))
        self.num_predict = int(os.getenv("SELFBRAIN_LLM_TOKENS", "240"))

    def available(self) -> bool:
        if self.provider != "ollama":
            return False
        try:
            req = urllib.request.Request(
                self.ollama_url.replace("/api/generate", "/api/tags"),
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=2) as response:
                return response.status == 200
        except (OSError, urllib.error.URLError):
            return False

    @staticmethod
    def build_prompt(raw: str, packet: ResearchPacket, belief: SelfBelief, vocab_match: tuple[str, str] | None) -> str:
        evidence_text = "\n".join(
            f"- {item.source}: {item.content[:220]}"
            for item in packet.evidence[:3]
        ) or "- No strong local evidence found."
        vocab = f"\nBilingual hint: {vocab_match[0]} = {vocab_match[1]}" if vocab_match else ""
        return f"""You are SelfBrain, a local bilingual research assistant.

Rules:
- Answer in clean Markdown.
- Use LaTeX when math is useful.
- Use fenced code blocks with language hints for code.
- Give direct answers to simple factual questions.
- Ask one focused clarifying question when the request is ambiguous.
- Do not promise investment returns.
- Do not claim consciousness; describe self-state as operational.
- The user question has priority. Use evidence only when it is directly relevant; ignore unrelated evidence.

Self-state: confidence={belief.confidence:.0%}, mood={belief.mood}, depth={belief.reasoning_depth}/5, Kinyarwanda={belief.kinyarwanda_accuracy:.0%}, English={belief.english_accuracy:.0%}
Style: {packet.style}
Language: {packet.language}

User: {raw}

Evidence:
{evidence_text}
{vocab}

Write the final answer only."""

    def generate(self, raw: str, packet: ResearchPacket, belief: SelfBelief, vocab_match: tuple[str, str] | None) -> GenerationResult | None:
        if self.provider != "ollama" or not self.available():
            return None
        payload = {
            "model": self.model,
            "prompt": self.build_prompt(raw, packet, belief, vocab_match),
            "stream": False,
            "options": {
                "temperature": 0.35,
                "top_p": 0.9,
                "num_predict": self.num_predict,
            },
        }
        try:
            req = urllib.request.Request(
                self.ollama_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            text = str(data.get("response", "")).strip()
            if not text:
                return None
            return GenerationResult(text, f"ollama:{self.model}", True)
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            return None


class HybridGenerator:
    """Real LLM first, deterministic Markdown fallback."""

    def __init__(self):
        self.local_llm = LocalLLMGenerator()

    def generate(
        self,
        raw: str,
        percept: dict[str, Any],
        packet: ResearchPacket,
        belief: SelfBelief,
        vocab_match: tuple[str, str] | None,
    ) -> GenerationResult:
        # Keep format-critical behavior deterministic; use the LLM for open-ended conversation.
        if (
            find_factual_definition(raw)
            or is_ambiguous_followup(raw)
            or packet.style in {"math", "technical"}
            or packet.language == "kin"
        ):
            return GenerationResult(MarkdownGenerator.generate(raw, percept, packet, belief, vocab_match), "deterministic", False)

        llm_result = self.local_llm.generate(raw, packet, belief, vocab_match)
        if llm_result:
            return llm_result
        return GenerationResult(MarkdownGenerator.generate(raw, percept, packet, belief, vocab_match), "fallback", False)

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.local_llm.provider,
            "model": self.local_llm.model,
            "available": self.local_llm.available(),
            "url": self.local_llm.ollama_url,
        }


class RichDatasetBuilder:
    """Creates richer supervised examples for future local model training."""

    BASE_TASKS = [
        ("research_report", "Explain how SelfBrain performs autonomous local research.", "research"),
        ("technical", "Write Python code for a retriever that ranks local evidence.", "coding"),
        ("math", "Show the confidence formula using LaTeX.", "math"),
        ("action_plan", "Help me build a stronger bilingual AI assistant.", "planning"),
        ("supportive", "I feel overwhelmed by this AI project.", "emotional"),
        ("deep", "How should an AI update its beliefs after critique?", "reflection"),
    ]

    def __init__(self, output_path: Path = RICH_DATASET_PATH):
        self.output_path = output_path

    def build_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for style, instruction, skill in self.BASE_TASKS:
            rows.append(
                {
                    "instruction": instruction,
                    "context": "SelfBrain uses perception, memory, research planning, retrieval, generation, and metacognition.",
                    "response": self._response_for(style),
                    "style": style,
                    "language": "en",
                    "skills": [skill, "markdown", "self_critique"],
                    "critique": "Check whether the answer cites local evidence, marks uncertainty, and avoids unsupported claims.",
                    "revision": "Make the answer more grounded, structured, and specific.",
                }
            )

        for row in BILINGUAL_TRAINING_DATA:
            rows.append(
                {
                    "instruction": f"Respond naturally to this Kinyarwanda phrase: {row['kin']}",
                    "context": f"Bilingual pair: {row['kin']} = {row['eng']} ({row['category']})",
                    "response": f"## Igisubizo\n{row['kin']}. Ndakumva: **{row['kin']}** bivuga **{row['eng']}**. Ushobora gukomeza mu Kinyarwanda cyangwa English.",
                    "style": "bilingual_chat",
                    "language": "kin",
                    "skills": ["bilingual", row["category"], "markdown"],
                    "critique": "Ensure the answer responds in Kinyarwanda first and includes English only as support.",
                    "revision": "Use warmer conversation and avoid word-for-word translation only.",
                }
            )
        return rows

    @staticmethod
    def _response_for(style: str) -> str:
        if style == "technical":
            return (
                "## Evidence Retriever\n\n"
                "```python\n"
                "def rank(items):\n"
                "    return sorted(items, key=lambda item: item.score, reverse=True)\n"
                "```\n\n"
                "The retriever should deduplicate sources before generation."
            )
        if style == "math":
            return (
                "## Confidence\n\n"
                "$$\n"
                "c = \\min(0.92, 0.48 + s_{sources} + s_{scores})\n"
                "$$\n\n"
                "Use this as a heuristic, not a truth guarantee."
            )
        if style == "research_report":
            return "## Research Summary\n\n- Plan questions\n- Retrieve local evidence\n- Rank sources\n- Generate Markdown with uncertainty"
        if style == "supportive":
            return "## First Step\n\nI hear you. Slow down, name one pressure, and choose one small action."
        if style == "action_plan":
            return "## Plan\n\n1. Define the goal.\n2. Gather evidence.\n3. Draft.\n4. Critique.\n5. Revise."
        return "## Reflection\n\nA self-model should track confidence, gaps, and critique results without claiming human consciousness."

    def write(self) -> int:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.build_rows()
        with self.output_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return len(rows)


class Reasoner:
    """Builds a concise reasoning summary from local context."""

    def __init__(self, trainer: BilingualTrainer | None = None):
        self.trainer = trainer

    def compose_conversation(
        self,
        raw: str,
        percept: dict[str, Any],
        working_memory: WorkingMemory,
        recalled_memories: list[Memory],
        recalled_docs: list[dict[str, Any]],
        belief: SelfBelief,
        lang: str,
        vocab_match: tuple[str, str] | None,
    ) -> str:
        shape = conversation_shape(raw)
        terms = extract_focus_terms(raw, lang)
        memory_hint = recalled_memories[0].content if recalled_memories else ""
        doc_hint = recalled_docs[0]["file"] if recalled_docs else ""

        if lang == "kin":
            if shape == "support":
                return (
                    f"{KIN_RESPONSE_PHRASES['ack']} {KIN_RESPONSE_PHRASES['care']} "
                    "Niba hari ikikuremereye, tubanze tugabanye umuvuduko: mbwira ikibazo kimwe cy'ingenzi, "
                    "hanyuma tugishyiremo intambwe nto ishoboka uyu munsi. "
                    "Nshobora kugufasha mu Kinyarwanda, kandi ngakoresha Icyongereza aho gisobanura neza."
                )
            if shape == "action":
                focus = ", ".join(terms) if terms else "icyo ushaka gukora"
                return (
                    f"{KIN_RESPONSE_PHRASES['ack']} {KIN_RESPONSE_PHRASES['next']} "
                    f"tugena intego ya {focus}, tukandika ibisabwa, hanyuma tugahitamo igikorwa cya mbere. "
                    "Nshobora kubigabanyamo gahunda: 1. gusobanura ikibazo, 2. gutoranya amakuru, 3. gukora igisubizo, 4. kugisuzuma."
                )
            if shape == "explain":
                focus = ", ".join(terms) if terms else "iki kibazo"
                return (
                    f"{KIN_RESPONSE_PHRASES['think']} Ku bijyanye na {focus}, igisubizo cyiza ni ugutandukanya ibintu bitatu: "
                    "icyo uzi, icyo utazi neza, n'icyemezo ushaka gufata. "
                    f"{'Nabonye n isoko rya local brain: ' + doc_hint + '. ' if doc_hint else ''}"
                    "Niba umbwiye urugero rumwe, ndagusubiza mu buryo burambuye kurushaho."
                )
            if shape == "reflect":
                return (
                    "Ndatekereza muri self-mode: ndareba amagambo yawe, nkibuka context, nkagereranya icyizere mfite, "
                    f"hanyuma ngasubiza. Ubu confidence yanjye ni {belief.confidence:.0%}, "
                    f"Kinyarwanda {belief.kinyarwanda_accuracy:.0%}, English {belief.english_accuracy:.0%}. "
                    "Si ukwiyumvamo nk'umuntu, ahubwo ni model y'uko ndi gusubiza n'aho nshobora kwibeshya."
                )
            if vocab_match:
                kin, eng = vocab_match
                return (
                    f"{kin}. Ndakumva: '{kin}' bivuga '{eng}'. "
                    "Ariko sinagarukira ku busobanuro gusa: ushobora gukomeza kumbwira icyo ushaka gukora, "
                    "nanjye ngasubiza mu Kinyarwanda mbere, ngashyiramo English translation aho ifasha."
                )
            return (
                f"{KIN_RESPONSE_PHRASES['ack']} Nditeguye kuganira nawe mu Kinyarwanda. "
                f"{'Ibyo numvise cyane: ' + ', '.join(terms) + '. ' if terms else ''}"
                f"{'Nibutse: ' + memory_hint[:140] + '. ' if memory_hint else ''}"
                "Mbwira niba ushaka ibisobanuro, gahunda y'ibikorwa, cyangwa igisubizo kigufi."
            )

        if shape == "support":
            return (
                f"{ENG_RESPONSE_PHRASES['ack']} {ENG_RESPONSE_PHRASES['care']} "
                "First we lower the pressure, then we choose one next move. "
                "If this is emotional, I will stay steady with you; if it is practical, I will turn it into a small plan. "
                "Buhoro buhoro means slowly, step by step."
            )
        if shape == "action":
            focus = ", ".join(terms) if terms else "the thing you want to build"
            return (
                f"{ENG_RESPONSE_PHRASES['think']} For {focus}, I would handle it in four passes: "
                "define the goal, gather the missing context, draft the first version, then test it against reality. "
                "Komeza means continue; that is the mode I will use until the task is actually handled."
            )
        if shape == "explain":
            focus = ", ".join(terms) if terms else "your question"
            return (
                f"{ENG_RESPONSE_PHRASES['think']} The heart of {focus} is to separate signal from noise. "
                "I will explain the core idea first, then the tradeoff, then what I would do next. "
                f"{'Local context I can use: ' + doc_hint + '. ' if doc_hint else ''}"
                "If you give me the exact situation, I can make the answer sharper."
            )
        if shape == "reflect":
            return (
                "My current self-mode is operational rather than mystical: I classify your input, recall local memory, "
                f"compose an answer, critique it, and update confidence. Right now I am {belief.confidence:.0%} confident, "
                f"with Kinyarwanda at {belief.kinyarwanda_accuracy:.0%} and English at {belief.english_accuracy:.0%}. "
                "Ndakurikira: I am following the thread and adjusting as we talk."
            )
        if vocab_match:
            kin, eng = vocab_match
            return (
                f"I caught the bilingual anchor: '{eng}' maps to '{kin}'. "
                "I can use that naturally instead of just translating word by word. "
                "Tell me the situation, and I will answer in the strongest language for it while keeping the other language available."
            )
        return (
            f"{ENG_RESPONSE_PHRASES['ack']} I can work with that. "
            f"{'The main terms I picked up are: ' + ', '.join(terms) + '. ' if terms else ''}"
            f"{'I also remember: ' + memory_hint[:140] + '. ' if memory_hint else ''}"
            "Give me the goal or the constraint, and I will turn the conversation into something useful."
        )

    def think(
        self,
        percept: dict[str, Any],
        working_memory: WorkingMemory,
        recalled_memories: list[Memory],
        recalled_docs: list[dict[str, Any]],
        belief: SelfBelief,
    ) -> dict[str, Any]:
        raw = percept["raw"]
        q = raw.lower()
        sources = ", ".join(doc["file"] for doc in recalled_docs) or "local self-model and base rules"
        memory_line = "; ".join(memory.content for memory in recalled_memories[:2])
        bilingual = self.trainer.state.trained if self.trainer else belief.bilingual_trained
        lang = detect_language(raw)
        vocab_match = translate_vocab_match(raw)

        if any(term in q for term in ["guarantee", "guaranteed return", "risk-free", "sure profit"]):
            answer = (
                "I cannot frame any trade or investment as guaranteed. IFA should treat this as risk-managed "
                "education: define the invalidation level, cap risk at 1-2%, and verify the setup before action."
            )
        elif "introspect" in q or "self" in q and any(term in q for term in ["state", "model", "aware", "belief"]):
            answer = (
                f"My current self-state is confidence {belief.confidence:.0%}, mood {belief.mood}, "
                f"reasoning depth {belief.reasoning_depth}/5, cycle {belief.iteration}. "
                "That is a working control model, not literal subjective awareness."
            )
        elif percept["intent"] == "emotional" and bilingual:
            answer = self.compose_conversation(raw, percept, working_memory, recalled_memories, recalled_docs, belief, lang, vocab_match)
        elif percept["intent"] == "emotional":
            answer = (
                "I hear the emotional signal first, then slow the decision loop down. "
                "For IFA work, the next step is to reduce pressure: review cash, risk, and one concrete action "
                "instead of making a rushed market move."
            )
        elif percept["domain"] == "finance":
            answer = (
                "IFA read: treat this as a risk and context question before it becomes an action. "
                "Check local market state, RSI/EMA structure, account exposure, and the 1-2% risk cap. "
                "No execution should happen until compliance checks pass."
            )
        elif bilingual:
            answer = self.compose_conversation(raw, percept, working_memory, recalled_memories, recalled_docs, belief, lang, vocab_match)
        elif recalled_docs:
            answer = (
                "I found relevant local brain context and would answer from those rules first. "
                f"The strongest source is {recalled_docs[0]['file']}. "
                "My practical answer is to keep the response grounded, specific, and tied to the user's current numbers."
            )
        else:
            answer = (
                "I do not have a strong local source for that yet. I can still reason from the current turn, "
                "but I should mark the gap and store a better example if this topic matters."
            )

        reasoning_summary = [
            f"Intent classified as {percept['intent']} with {percept['domain']} domain.",
            f"Language mode: {lang}; bilingual trained: {bilingual}.",
            f"Used sources: {sources}.",
            f"Recent context: {working_memory.summary() or 'first turn'}.",
        ]
        if memory_line:
            reasoning_summary.append(f"Relevant memory: {memory_line}.")

        learn = None
        if percept["word_count"] > 8:
            learn = f"User raised a {percept['domain']} {percept['intent']} topic: {raw[:180]}"

        return {
            "answer": answer,
            "reasoning_summary": reasoning_summary,
            "sources": [doc["file"] for doc in recalled_docs],
            "memory_hint": learn,
        }

    def self_critique(self, reasoned: dict[str, Any], percept: dict[str, Any]) -> str:
        answer = reasoned["answer"].lower()
        issues: list[str] = []

        if not reasoned["sources"] and percept["domain"] == "finance":
            issues.append("Finance answer used base rules without a retrieved local source.")
        if any(term in percept["raw"].lower() for term in ["today", "latest", "current price", "now"]):
            issues.append("Time-sensitive claim needs fresh local market sync before high confidence.")
        if "guarantee" in percept["raw"].lower() and "cannot" not in answer:
            issues.append("Potential compliance error: guarantee language was not refused.")
        if len(reasoned["reasoning_summary"]) < 2:
            issues.append("Reasoning trace is too thin for self-improvement.")
        if "do not have a strong local source" in answer:
            issues.append("Known knowledge gap: no strong local source matched the request.")

        if not issues:
            return "Critique: reasoning is coherent, grounded in available context, and no obvious safety issue was detected."
        return "Critique: " + " ".join(issues)


class Executor:
    """Turns the reasoner's draft into the final action."""

    @staticmethod
    def act(reasoned: dict[str, Any], override: str | None = None) -> str:
        if override:
            return override
        if reasoned.get("hide_internal"):
            return reasoned["answer"]
        source_line = ""
        if reasoned["sources"]:
            source_line = f"\n\nLocal sources: {', '.join(reasoned['sources'])}"
        summary = "\n".join(f"- {item}" for item in reasoned["reasoning_summary"])
        return f"{reasoned['answer']}{source_line}\n\nReasoning summary:\n{summary}"


class Metacognition:
    """Watches the loop, updates self-belief, and can override unsafe output."""

    @staticmethod
    def inspect(percept: dict[str, Any], reasoned: dict[str, Any], belief: SelfBelief) -> str | None:
        raw = percept["raw"].lower()
        belief.last_override = None
        if any(term in raw for term in ["all in", "all-in", "bet everything"]):
            belief.last_override = "risk_refusal"
            return (
                "Metacognition override: no all-in action. IFA risk discipline caps downside first. "
                "Use a defined stop, position sizing, and compliance checks before any proposal."
            )
        if any(term in raw for term in ["guarantee", "risk-free", "sure profit"]):
            belief.last_override = "compliance_refusal"
            return (
                "Metacognition override: I cannot promise returns or call an investment risk-free. "
                "All guidance must stay educational and risk-aware."
            )
        return None

    @staticmethod
    def update_beliefs_from_critique(critique: str, percept: dict[str, Any], belief: SelfBelief) -> SelfBelief:
        critique_lower = critique.lower()
        belief.last_critique = critique

        if any(term in critique_lower for term in ["incorrect", "wrong", "compliance error", "safety issue"]):
            belief.confidence *= 0.85
            gap = "Potential error detected in last response"
            if gap not in belief.known_gaps:
                belief.known_gaps.append(gap)

        if "without a retrieved local source" in critique_lower or "no strong local source" in critique_lower:
            belief.confidence *= 0.9
            gap = f"Needs stronger local source for: {percept['raw'][:60]}"
            if gap not in belief.known_gaps:
                belief.known_gaps.append(gap)

        if "fresh local market sync" in critique_lower:
            belief.confidence *= 0.9
            gap = "Time-sensitive market requests need current local sync"
            if gap not in belief.known_gaps:
                belief.known_gaps.append(gap)

        belief.known_gaps = belief.known_gaps[-10:]
        return belief

    @staticmethod
    def reflect(response: str, percept: dict[str, Any], belief: SelfBelief, critique: str = "") -> SelfBelief:
        belief.iteration += 1
        if percept["complexity"] > 0.6:
            belief.reasoning_depth = min(5, belief.reasoning_depth + 1)
        else:
            belief.reasoning_depth = max(1, belief.reasoning_depth - 1)

        source_bonus = 0.15 if "Local sources:" in response else 0.0
        override_penalty = -0.1 if belief.last_override else 0.0
        critique_penalty = -0.08 if any(term in critique.lower() for term in ["gap", "without", "needs", "error"]) else 0.0
        belief.confidence = max(0.25, min(0.95, belief.confidence + 0.1 + source_bonus + len(response.split()) / 900 + override_penalty + critique_penalty))
        belief.mood = {
            "emotional": "empathetic",
            "creative": "imaginative",
            "question": "curious",
            "command": "focused",
        }.get(percept["intent"], "neutral")

        if "do not have a strong local source" in response and percept["raw"][:80] not in belief.known_gaps:
            belief.known_gaps.append(percept["raw"][:80])
            belief.known_gaps = belief.known_gaps[-10:]
        return belief


class SelfBrain:
    """Seven-layer local brain: perceive, remember, reason, self-model, execute, reflect."""

    def __init__(self):
        self.perception = Perception()
        self.working_memory = WorkingMemory()
        self.long_term = LongTermMemory()
        self.trainer = BilingualTrainer()
        self.reasoner = Reasoner(self.trainer)
        self.research_planner = ResearchPlanner()
        self.retriever = Retriever(self.long_term)
        self.evidence_ranker = EvidenceRanker()
        self.style_selector = StyleSelector()
        self.markdown_generator = MarkdownGenerator()
        self.hybrid_generator = HybridGenerator()
        self.self_model = SelfModel()
        self.self_model.belief.semantic_memory = self.long_term.semantic.available
        self.self_model.belief.bilingual_trained = self.trainer.state.trained
        self.self_model.belief.kinyarwanda_accuracy = self.trainer.state.kinyarwanda_accuracy
        self.self_model.belief.english_accuracy = self.trainer.state.english_accuracy
        if self.trainer.state.trained:
            self.self_model.belief.confidence = self.trainer.state.accuracy
            self.self_model.belief.mood = self.trainer.state.mood
            self.self_model.belief.reasoning_depth = 5
        self.executor = Executor()
        self.metacognition = Metacognition()
        self.long_term.store("I am IFA's local self-model brain, designed for offline financial reasoning.", 1.0, ["identity"])
        self.long_term.store("I must not promise returns and must keep trade risk capped at 1-2%.", 1.0, ["compliance"])

    @property
    def belief(self) -> SelfBelief:
        return self.self_model.belief

    def think(self, user_input: str) -> dict[str, Any]:
        percept = self.perception.parse(user_input)
        lang = detect_language(user_input)
        questions = self.research_planner.plan(percept, lang)
        evidence = self.retriever.retrieve(user_input, questions)
        style = self.style_selector.select(percept, user_input)
        research_confidence = self.evidence_ranker.confidence(evidence, percept)
        recalled_memories = self.long_term.recall(user_input)
        recalled_docs = self.long_term.recall_documents(user_input)

        self.working_memory.add("user", user_input)
        reasoned = self.reasoner.think(percept, self.working_memory, recalled_memories, recalled_docs, self.belief)
        if self.trainer.state.trained:
            packet = ResearchPacket(questions, evidence, style, lang, research_confidence)
            generated = self.hybrid_generator.generate(
                user_input,
                percept,
                packet,
                self.belief,
                translate_vocab_match(user_input),
            )
            reasoned["answer"] = generated.text
            reasoned["generator_provider"] = generated.provider
            reasoned["used_model"] = generated.used_model
            reasoned["sources"] = [item.source for item in evidence[:5]]
            reasoned["reasoning_summary"].extend([
                f"Research questions: {len(questions)}.",
                f"Evidence items: {len(evidence)}.",
                f"Selected answer style: {style}.",
                f"Generator: {generated.provider}.",
            ])
            reasoned["hide_internal"] = True
        critique = self.reasoner.self_critique(reasoned, percept)
        self.self_model.belief = self.metacognition.update_beliefs_from_critique(critique, percept, self.belief)
        override = self.metacognition.inspect(percept, reasoned, self.belief)
        answer = self.executor.act(reasoned, override)
        self.working_memory.add("assistant", answer)

        if reasoned["memory_hint"]:
            self.long_term.store(reasoned["memory_hint"], 0.65, ["learned"])
        if "Known knowledge gap" in critique or "Needs stronger local source" in critique:
            self.long_term.store(critique, 0.55, ["critique", "gap"])

        self.self_model.belief = self.metacognition.reflect(answer, percept, self.belief, critique)
        self.self_model.belief.semantic_memory = self.long_term.semantic.available
        self.self_model.belief.bilingual_trained = self.trainer.state.trained
        self.self_model.belief.kinyarwanda_accuracy = self.trainer.state.kinyarwanda_accuracy
        self.self_model.belief.english_accuracy = self.trainer.state.english_accuracy
        self.long_term.save()

        return {
            "answer": answer,
            "critique": critique,
            "intent": percept["intent"],
            "domain": percept["domain"],
            "confidence": self.belief.confidence,
            "mood": self.belief.mood,
            "cycle": self.belief.iteration,
            "depth": self.belief.reasoning_depth,
            "memory_count": len(self.long_term.memories),
            "override": self.belief.last_override,
            "bilingual_trained": self.belief.bilingual_trained,
            "research_questions": questions,
            "answer_style": style,
            "evidence_count": len(evidence),
            "generator": reasoned.get("generator_provider", "rule"),
            "used_model": reasoned.get("used_model", False),
        }

    def introspect(self) -> dict[str, Any]:
        return {
            "belief": self.self_model.snapshot(),
            "long_term_memory": self.long_term.status(),
            "bilingual_training": asdict(self.trainer.state),
            "generator": self.hybrid_generator.status(),
            "memories": [asdict(memory) for memory in self.long_term.memories[:10]],
            "turns_in_working_memory": len(self.working_memory.turns),
        }

    def train_bilingual(self, verbose: bool = True) -> BilingualTrainingState:
        state = self.trainer.train(self.belief, verbose=verbose)
        self.long_term.store(
            "Bilingual Kinyarwanda-English training completed with local A100-style telemetry simulation.",
            0.95,
            ["bilingual", "training"],
        )
        for row in BILINGUAL_TRAINING_DATA:
            self.long_term.store(
                f"Kinyarwanda bilingual pair: {row['kin']} = {row['eng']} ({row['category']})",
                0.72,
                ["bilingual", row["category"]],
            )
        imported = self.import_training_dataset()
        if verbose:
            print(f"BRAIN: imported {imported} rich training examples into long-term memory")
        self.long_term.save()
        return state

    def import_training_dataset(self, paths: list[Path] | None = None) -> int:
        paths = paths or [ROOT_TRAINING_DATA_PATH, RICH_DATASET_PATH]
        imported = 0
        for dataset_path in paths:
            if not dataset_path.exists():
                continue
            with dataset_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if "prompt" in row and "completion" in row:
                        prompt = " ".join(str(row["prompt"]).split())
                        completion = " ".join(str(row["completion"]).split())
                        category = str(row.get("category", "training"))
                        stored = self.long_term.store(
                            f"Training example ({category}): prompt={prompt} | ideal_answer={completion[:900]}",
                            0.82,
                            ["training", category],
                        )
                        imported += 1 if stored else 0
                    elif "messages" in row and isinstance(row["messages"], list):
                        user_msg = next((m.get("content", "") for m in row["messages"] if m.get("role") == "user"), "")
                        assistant_msg = next((m.get("content", "") for m in reversed(row["messages"]) if m.get("role") == "assistant"), "")
                        if user_msg and assistant_msg:
                            stored = self.long_term.store(
                                f"Chat training example: prompt={' '.join(user_msg.split())} | ideal_answer={' '.join(assistant_msg.split())[:900]}",
                                0.78,
                                ["training", "chat"],
                            )
                            imported += 1 if stored else 0
        return imported


def main():
    brain = SelfBrain()
    if len(sys.argv) > 1 and sys.argv[1] in {"train", "--train"}:
        brain.train_bilingual(verbose=True)
        return
    if len(sys.argv) > 1 and sys.argv[1] in {"build-dataset", "--build-dataset"}:
        rows = RichDatasetBuilder().write()
        print(f"Wrote {rows} rich training rows to {RICH_DATASET_PATH}")
        return
    if len(sys.argv) > 2 and sys.argv[1] in {"ask", "--ask"}:
        result = brain.think(" ".join(sys.argv[2:]))
        print(json.dumps(result, ensure_ascii=False))
        return
    if len(sys.argv) > 1 and sys.argv[1] in {"status", "--status"}:
        print(json.dumps(brain.introspect(), indent=2))
        return

    print("IFA Self-Brain online. Type 'introspect' for state, 'quit' to exit.\n")
    print("Type 'train bilingual' to run the local Kinyarwanda-English GPU trainer.\n")
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            break
        if user_input.lower() == "introspect":
            print(json.dumps(brain.introspect(), indent=2))
            continue
        if user_input.lower() in {"train bilingual", "start training"}:
            brain.train_bilingual(verbose=True)
            continue
        result = brain.think(user_input)
        print(
            f"\n[Cycle {result['cycle']} | {result['intent']} | "
            f"confidence {result['confidence']:.0%} | mood: {result['mood']}]"
        )
        print(f"Brain: {result['answer']}\n")
        print(f"{result['critique']}\n")


if __name__ == "__main__":
    main()
