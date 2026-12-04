import csv
from datetime import datetime
from pathlib import Path
from typing import Optional
from bot import config


class ChatLogger:
    """Logs conversation turns and user feedback to logs/chat_log.csv."""

    def __init__(self, log_dir: Optional[Path] = None):
        self.log_dir = Path(log_dir) if log_dir else config.LOGS_DIR
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "chat_log.csv"
        self._ensure_header()

    def _ensure_header(self) -> None:
        """Create log file with columns if not existing."""
        if not self.log_file.exists():
            with open(self.log_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "question",
                    "rewritten_query",
                    "top_score",
                    "answer",
                    "sources",
                    "mode",
                    "feedback"
                ])

    def log_interaction(
        self,
        question: str,
        rewritten_query: str,
        top_score: float,
        answer: str,
        sources: str,
        mode: str,
        feedback: str = "none"
    ) -> None:
        """Append a completed chat turn to the log file."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp,
                question.replace("\n", " "),
                rewritten_query.replace("\n", " "),
                f"{top_score:.4f}",
                answer.replace("\n", " "),
                sources.replace("\n", " "),
                mode,
                feedback
            ])

    def update_last_feedback(self, feedback: str) -> None:
        """Update feedback for the most recent log row."""
        if not self.log_file.exists():
            return
        try:
            with open(self.log_file, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            if len(rows) > 1:
                rows[-1][7] = feedback  # Update feedback column
                with open(self.log_file, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerows(rows)
        except Exception:
            pass
