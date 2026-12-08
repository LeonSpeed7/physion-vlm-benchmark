from abc import ABC, abstractmethod


class VLMModel(ABC):
    """Interface all model wrappers implement, so eval.py can swap models freely."""

    name: str

    @abstractmethod
    def load(self) -> None:
        """Load weights onto the appropriate device. Called once before evaluation."""

    @abstractmethod
    def generate(self, messages: list, n_samples: int = 1) -> list[str]:
        """Run the chat-formatted `messages` (see prompts.build_messages) through the
        model and return a list of n_samples raw generated texts (always a list, even
        when n_samples=1). n_samples > 1 samples with temperature > 0 for self-consistency;
        n_samples=1 uses greedy decoding, matching prior single-sample behavior exactly."""
