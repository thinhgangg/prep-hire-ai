from __future__ import annotations

import re
import threading
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.core.config import BASE_DIR, settings

if TYPE_CHECKING:
    from app.services.question_ranking_v2_service import PairwiseQuestionRanker
    from app.services.weak_supervision_training_service import CandidateAnswerScorer


# Các mẫu ảo giác kinh điển của Whisper ASR trên dữ liệu video/YouTube hoặc spam không liên quan
ASR_HALLUCINATION_PATTERNS = [
    r"(?:hãy|hay)\s*(?:subscribe|subcribe|đăng\s*k[ýí]\s*kênh)",
    r"\b(?:subscribe|subcribe)\b.*\b(?:kênh|channel|video)\b",
    r"la\s*la\s*school",
    r"ghiền\s*mì\s*gõ",
    r"để\s*không\s*bỏ\s*lỡ\s*những\s*video\s*(?:hấp\s*dẫn|mới\s*nhất|tiếp\s*theo)",
    r"cảm\s*ơn\s*(?:các\s*bạn|quý\s*vị)\s*đã\s*(?:theo\s*dõi|xem\s*video|lắng\s*nghe)\b.*\b(?:hẹn\s*gặp\s*lại|đăng\s*ký|subscribe)",
    r"(?:hãy\s*)?(?:like|share|nhấn\s*chuông|bấm\s*chuông)\s*(?:và\s*)?(?:đăng\s*k[ýí]|subscribe)",
    r"\b(?:thanks?\s+for\s+watching|please\s+subscribe|subtitles?\s+by|amara\.org)\b",
]

_TECH_ENGLISH_TOKENS = {
    "api", "rest", "restful", "crud", "crod", "http", "get", "post", "put", "delete",
    "database", "db", "sql", "postgresql", "mysql", "mongodb", "redis", "supabase",
    "react", "frontend", "backend", "fullstack", "javascript", "typescript", "python",
    "java", "node", "nodejs", "fastapi", "django", "flask", "docker", "kubernetes",
    "git", "github", "cloud", "aws", "microservice", "microservices",
    "cache", "caching", "index", "btree", "sharding", "replication", "queue", "kafka",
    "ml", "nlp", "llm", "model", "train", "training", "dataset", "data", "feature",
    "vector", "embedding", "rag", "whisper", "ocr", "cv", "jd", "state", "redux",
    "zustand", "hook", "component", "props", "query", "auth", "jwt", "oauth",
    "token", "security", "bug", "debug", "test", "testing", "unit", "integration",
    "latency", "performance", "optimize", "algorithm", "complexity", "website",
    "app", "mobile", "server", "client", "code", "framework", "library", "pipeline",
    "ai", "prompt", "json", "schema", "endpoint", "proxy", "async",
}

_TECH_VI_PHRASES = (
    "du an", "he thong", "mo hinh", "du lieu", "thuat toan", "khach hang",
    "dong nghiep", "nguoi dung", "giao dien", "trao dien", "xu ly", "phan tich",
    "thiet ke", "trien khai", "toi uu", "hieu nang", "kiem thu", "kinh nghiem",
    "vi du", "ket qua", "giai phap", "quy trinh", "tinh nang", "chuc nang",
    "truy van", "kien truc", "bao mat", "xac thuc", "phan quyen", "dong bo",
    "bat dong bo", "truyen dat", "giai thich", "khai niem", "nguyen ly",
    "phuong phap", "van de", "vai tro", "cong ty", "ung dung", "phan mem",
    "co so du lieu", "tri tue nhan tao", "hoc may", "mang no ron", "lap trinh",
    "cau truc du lieu", "giao tiep", "khong chuyen",
)

_VI_EN_STOPWORDS = {
    "va", "la", "cua", "cho", "voi", "trong", "khi", "ma", "nhu", "the", "nao",
    "hay", "ve", "mot", "nhung", "cac", "nay", "do", "de", "duoc", "bi", "se",
    "da", "dang", "toi", "em", "minh", "ban", "anh", "chi", "ho", "no", "ta",
    "khong", "co", "rat", "nhieu", "it", "hon", "nhat", "neu", "thi", "vi", "boi",
    "nen", "cam", "on", "xin", "chao", "a", "an", "the", "is", "are", "was",
    "were", "be", "to", "of", "and", "or", "in", "on", "for", "with", "that",
    "this", "it", "as", "by", "from", "at", "can", "could", "would", "you",
    "your", "we", "our", "they", "how", "what", "why", "when", "where",
    "bo", "lo", "hap", "dan", "kenh", "video", "ve", "tai", "tu", "su", "dung",
}


def _strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _tokenize_normalized(text: str) -> list[str]:
    ascii_text = _strip_accents(text.lower())
    raw_tokens = re.findall(r"[a-z0-9]+", ascii_text)
    return [tok for tok in raw_tokens if len(tok) >= 2 and tok not in _VI_EN_STOPWORDS]


def is_asr_hallucination(text: str) -> bool:
    """Phát hiện câu ảo giác Whisper ASR (phụ đề YouTube, kêu gọi subscribe/like)."""
    if not text:
        return False
    cleaned = text.strip().lower()
    for pat in ASR_HALLUCINATION_PATTERNS:
        if re.search(pat, cleaned, re.IGNORECASE):
            return True
    ascii_cleaned = _strip_accents(cleaned)
    for pat in ASR_HALLUCINATION_PATTERNS:
        if re.search(pat, _strip_accents(pat) if False else ascii_cleaned, re.IGNORECASE):
            return True
    return False


def assess_answer_relevance(
    question: str,
    answer: str,
    expected_signal: str | None = None,
    required_signals: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Đánh giá nhanh mức độ liên quan thực chất giữa câu trả lời và câu hỏi / tín hiệu kỳ vọng."""
    cleaned_ans = (answer or "").strip()
    if is_asr_hallucination(cleaned_ans):
        return {
            "is_hallucination": True,
            "is_off_topic": True,
            "overlap_count": 0,
            "overlap_ratio": 0.0,
            "signal_match_ratio": 0.0,
            "tech_hits": 0,
            "reason": "asr_hallucination_or_spam",
        }

    ans_tokens = _tokenize_normalized(cleaned_ans)
    ans_set = set(ans_tokens)
    q_tokens = set(_tokenize_normalized(question or ""))

    signal_texts: list[str] = []
    if expected_signal:
        signal_texts.append(expected_signal)
    if required_signals:
        signal_texts.extend(str(s) for s in required_signals if s)

    sig_tokens_all: set[str] = set()
    matched_signals = 0
    for sig in signal_texts:
        stoks = set(_tokenize_normalized(sig))
        sig_tokens_all.update(stoks)
        if stoks and len(stoks & ans_set) / len(stoks) >= 0.2:
            matched_signals += 1

    signal_match_ratio = (
        matched_signals / len(signal_texts) if signal_texts else 0.0
    )

    ref_tokens = q_tokens | sig_tokens_all
    overlap = ans_set & ref_tokens
    overlap_ratio = len(overlap) / max(1, min(len(ans_set), 12)) if ans_set else 0.0
    ascii_ans = " ".join(re.findall(r"[a-z0-9]+", _strip_accents(cleaned_ans.lower())))
    phrase_hits = sum(1 for phrase in _TECH_VI_PHRASES if f" {phrase} " in f" {ascii_ans} ")
    tech_hits = len(ans_set & _TECH_ENGLISH_TOKENS) + phrase_hits

    # Câu bị coi là lạc đề hoàn toàn khi:
    # - Không có thuật ngữ chuyên môn / cụm từ công việc nào (tech_hits == 0)
    # - VÀ có ít hơn 2 token trùng với câu hỏi & tín hiệu kỳ vọng (tránh trùng ngẫu nhiên 1 âm tiết bỏ dấu như viện/viên)
    is_off_topic = len(ans_set) > 0 and tech_hits == 0 and len(overlap) < 2

    return {
        "is_hallucination": False,
        "is_off_topic": is_off_topic,
        "overlap_count": len(overlap),
        "overlap_ratio": round(overlap_ratio, 3),
        "signal_match_ratio": round(signal_match_ratio, 3),
        "tech_hits": tech_hits,
        "reason": "off_topic_irrelevant" if is_off_topic else "on_topic",
    }


NON_ANSWER_PATTERNS = [
    r"^(?:dạ\s+|vâng\s+|à\s+|ừm\s+)?(?:tôi|em|mình)?\s*(?:không\s+biết|ko\s+biết|k\s+biết|chưa\s+biết|không\s+rõ|ko\s+rõ|k\s+rõ|chưa\s+rõ|chưa\s+học|chưa\s+tìm\s+hiểu|không\s+nắm\s+được|không\s+trả\s+lời\s+được|chưa\s+tiếp\s+cận|chưa\s+làm|chưa\s+từng\s+làm)(?:\s+(?:ạ|ạ\s*\.|nhiều|rõ|lắm|phần\s+này|câu\s+này|về\s+cái\s+này|về\s+phần\s+này))?[\.\s]*$",
    r"^(?:dạ\s+|vâng\s+)?(?:xin\s+phép\s+|cho\s+em\s+)?(?:bỏ\s+qua|bo\s+qua|cho\s+qua|qua\s+câu\s+này|bỏ\s+qua\s+câu\s+này)(?:\s+(?:ạ|câu\s+này|ạ\s*\.))?[\.\s]*$",
    r"^(?:dạ\s+)?(?:tôi|em)?\s*(?:chịu|chịu\s+thôi|chịu\s+ạ|không\s+có\s+câu\s+trả\s+lời)[\.\s]*$",
    r"^(?:pass|skip|idk|no\s+idea|no\s+answer|next)[\.\s!]*$",
    r"^[\.\s\?\-,\!_]+$",
]

REFUSAL_PHRASES = (
    "không biết",
    "ko biết",
    "k biết",
    "chưa biết",
    "không rõ",
    "ko rõ",
    "k rõ",
    "chưa rõ",
    "chưa tìm hiểu",
    "chưa học",
    "chưa tiếp cận",
    "chưa từng làm",
    "chưa làm qua",
    "chưa có kinh nghiệm",
    "không có kinh nghiệm",
    "chưa có kinh nghiệm về",
    "không trả lời được",
    "chưa trả lời được",
    "không nắm được",
    "không có câu trả lời",
    "bỏ qua",
    "bo qua",
    "xin phép bỏ qua",
    "cho qua",
    "cho em qua",
    "i don't know",
    "i do not know",
    "no idea",
    "pass",
    "skip",
)


def is_non_answer(text: str) -> bool:
    """Xác định câu trả lời có phải là không biết, từ chối hoặc bỏ qua không."""
    if not text:
        return True
    cleaned = text.strip().lower()
    if len(cleaned) == 0:
        return True

    # 1. Toàn dấu câu hoặc quá ngắn (< 3 ký tự)
    if re.match(r"^[\.\s\?\-,\!_]+$", cleaned) or len(cleaned) < 3:
        return True

    # 2. Khớp các mẫu câu từ chối cụ thể
    for pat in NON_ANSWER_PATTERNS:
        if re.search(pat, cleaned, re.IGNORECASE):
            return True

    # 3. Câu ngắn (dưới 18 từ) chứa cụm từ từ chối mà không có phần giải thích kỹ thuật
    words = cleaned.split()
    if len(words) <= 18:
        has_refusal = any(p in cleaned for p in REFUSAL_PHRASES)
        if has_refusal:
            has_contrast = any(
                c in cleaned
                for c in [
                    "nhưng",
                    "tuy nhiên",
                    "song",
                    "theo em",
                    "em nghĩ",
                    "thực ra là",
                    "thực tế là",
                ]
            )
            if not has_contrast:
                return True

    return False


class InterviewModelService:
    """Lazy, process-local registry for trained realtime interview models."""

    _lock = threading.RLock()
    _ranker: PairwiseQuestionRanker | None = None
    _ranker_path: Path | None = None
    _ranker_error: str | None = None
    _answer_scorer: CandidateAnswerScorer | None = None
    _answer_scorer_path: Path | None = None
    _answer_scorer_error: str | None = None

    @staticmethod
    def _resolve_path(raw_path: str) -> Path:
        path = Path(raw_path).expanduser()
        return path if path.is_absolute() else BASE_DIR / path

    @classmethod
    def reset_cache(cls) -> None:
        with cls._lock:
            cls._ranker = None
            cls._ranker_path = None
            cls._ranker_error = None
            cls._answer_scorer = None
            cls._answer_scorer_path = None
            cls._answer_scorer_error = None

    @classmethod
    def _get_ranker(cls) -> PairwiseQuestionRanker:
        from app.services.question_ranking_v2_service import PairwiseQuestionRanker

        path = cls._resolve_path(settings.INTERVIEW_QUESTION_RANKER_ARTIFACT)
        with cls._lock:
            if cls._ranker is not None and cls._ranker_path == path:
                return cls._ranker
            try:
                cls._ranker = PairwiseQuestionRanker(path)
                cls._ranker_path = path
                cls._ranker_error = None
                return cls._ranker
            except Exception as exc:
                cls._ranker = None
                cls._ranker_path = path
                cls._ranker_error = str(exc)[:500]
                raise

    @classmethod
    def _get_answer_scorer(cls) -> CandidateAnswerScorer:
        from app.services.weak_supervision_training_service import CandidateAnswerScorer

        path = cls._resolve_path(settings.INTERVIEW_ANSWER_SCORER_ARTIFACT)
        with cls._lock:
            if cls._answer_scorer is not None and cls._answer_scorer_path == path:
                return cls._answer_scorer
            try:
                cls._answer_scorer = CandidateAnswerScorer(path)
                cls._answer_scorer_path = path
                cls._answer_scorer_error = None
                return cls._answer_scorer
            except Exception as exc:
                cls._answer_scorer = None
                cls._answer_scorer_path = path
                cls._answer_scorer_error = str(exc)[:500]
                raise

    @classmethod
    def rank_questions(
        cls,
        context_text: str,
        questions: list[str],
        stage: str,
        target_criterion: str,
    ) -> tuple[list[float], str]:
        ranker = cls._get_ranker()
        rows = [
            {
                "context_text": context_text,
                "stage": stage,
                "target_criterion": target_criterion,
                "question_text": question,
            }
            for question in questions
        ]
        scores = ranker.score_rows(rows)
        model_type = str(ranker.artifact.get("model_type") or "unknown")
        return [round(float(score), 6) for score in scores], model_type

    @classmethod
    def score_answer(
        cls,
        context_text: str,
        question: str,
        answer: str,
        stage: str,
        target_criterion: str,
        expected_signal: str | None = None,
        required_signals: list[str] | tuple[str, ...] | None = None,
    ) -> tuple[dict[str, float], str]:
        criteria = (
            "answer_relevance",
            "technical_correctness",
            "expected_signal_coverage",
            "reasoning_quality",
            "evidence_quality",
            "clarity_conciseness",
            "consistency",
        )
        # 1. Xử lý trường hợp không trả lời, bỏ qua hoặc câu trả lời không biết
        if is_non_answer(answer):
            # Điểm sàn tối thiểu 1.0/5.0 cho việc không cung cấp bằng chứng năng lực
            return {criterion: 1.0 for criterion in criteria}, "non_answer_fallback"

        # 2. Kiểm tra ảo giác Whisper ASR (phụ đề YouTube/spam) hoặc câu trả lời hoàn toàn lạc đề
        relevance = assess_answer_relevance(
            question,
            answer,
            expected_signal=expected_signal,
            required_signals=required_signals,
        )
        if relevance["is_hallucination"]:
            return {criterion: 1.0 for criterion in criteria}, "non_answer_hallucination"

        if relevance["is_off_topic"]:
            off_topic_scores = {criterion: 1.0 for criterion in criteria}
            off_topic_scores["clarity_conciseness"] = 1.2
            return off_topic_scores, "off_topic_fallback"

        scorer = cls._get_answer_scorer()
        scores = dict(
            scorer.score(
                context_text,
                question,
                answer,
                stage,
                target_criterion,
            )
        )
        model_type = str(scorer.artifact.get("model_type") or "unknown")

        # 3. Hiệu chỉnh trần điểm khi câu trả lời quá ngắn, không chạm tín hiệu kỳ vọng và ít liên quan
        word_count = len((answer or "").split())
        if (
            required_signals
            and relevance["signal_match_ratio"] == 0.0
            and relevance["overlap_count"] == 0
            and relevance["tech_hits"] <= 1
            and word_count < 25
        ):
            caps = {
                "answer_relevance": 2.2,
                "expected_signal_coverage": 2.0,
                "technical_correctness": 2.3,
                "evidence_quality": 2.0,
                "reasoning_quality": 2.2,
                "clarity_conciseness": 2.8,
                "consistency": 2.5,
            }
            for k, cap in caps.items():
                if k in scores:
                    scores[k] = round(min(float(scores[k]), cap), 3)
            model_type = f"{model_type}_relevance_calibrated"

        return scores, model_type

    @classmethod
    def status(cls, load_models: bool = True) -> dict[str, Any]:
        if load_models:
            for loader in (cls._get_ranker, cls._get_answer_scorer):
                try:
                    loader()
                except Exception:
                    pass
        ranker_path = cls._resolve_path(settings.INTERVIEW_QUESTION_RANKER_ARTIFACT)
        scorer_path = cls._resolve_path(settings.INTERVIEW_ANSWER_SCORER_ARTIFACT)
        configured_providers = []
        from app.services.llm_provider_service import LLMProviderService

        for spec in LLMProviderService.pool_specs():
            if LLMProviderService.is_configured(spec):
                configured_providers.append(spec.provider)
        return {
            "multi_provider_enabled": settings.INTERVIEW_MULTI_PROVIDER_ENABLED,
            "question_candidate_count": max(
                1, min(4, settings.INTERVIEW_QUESTION_CANDIDATE_COUNT)
            ),
            "configured_providers": configured_providers,
            "question_ranker": {
                "ready": cls._ranker is not None,
                "model_type": (
                    cls._ranker.artifact.get("model_type") if cls._ranker else None
                ),
                "artifact_path": ranker_path.name,
                "error": "unavailable" if cls._ranker_error else None,
            },
            "answer_scorer": {
                "ready": cls._answer_scorer is not None,
                "model_type": (
                    cls._answer_scorer.artifact.get("model_type")
                    if cls._answer_scorer
                    else None
                ),
                "artifact_path": scorer_path.name,
                "error": "unavailable" if cls._answer_scorer_error else None,
            },
        }
