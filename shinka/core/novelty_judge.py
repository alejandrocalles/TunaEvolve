from typing import Any, Dict, List, Optional, Tuple
import logging
from pathlib import Path
from shinka.database import Program
from shinka.llm import LLMClient, AsyncLLMClient
from shinka.prompts import NOVELTY_SYSTEM_MSG, NOVELTY_USER_MSG

logger = logging.getLogger(__name__)


class _BaseNoveltyJudge:
    """What the synchronous and asynchronous judges share: everything but
    the query to the novelty LLM.

    A judge assesses one candidate per call of `assess_novelty`. Rejection
    sampling (generating a new candidate after a rejection, up to
    `max_novelty_attempts` times) is the caller's loop: the judge has no
    retries of its own, since assessing the same candidate again would only
    repeat the same similarity scores and the same LLM query.
    """

    def __init__(
        self,
        novelty_llm_client=None,
        language: str = "python",
        similarity_threshold: float = 1.0,
    ):
        self.novelty_llm_client = novelty_llm_client
        self.language = language
        self.similarity_threshold = similarity_threshold

    def should_check_novelty(
        self,
        code_embedding: List[float],
        generation: int,
        parent_program: Optional[Program],
        database,
    ) -> bool:
        """
        Check if novelty assessment should be performed.

        Args:
            code_embedding: Embedding vector of the proposed code
            generation: Current generation number
            parent_program: Parent program
            database: Database instance for similarity computation

        Returns:
            Boolean indicating if novelty check should be performed
        """
        if not code_embedding or generation == 0 or not parent_program:
            return False

        # Check if parent program has island information and islands are initialized
        if (
            parent_program.island_idx is not None
            and hasattr(database, "island_manager")
            and database.island_manager is not None
            and hasattr(database.island_manager, "are_all_islands_initialized")
            and database.island_manager.are_all_islands_initialized()
        ):
            return True

        return False

    def _check_similarity(
        self, code_embedding: List[float], parent_program: Program, database
    ) -> Tuple[Optional[bool], Dict[str, Any]]:
        """The similarity part of the assessment, which needs no LLM.

        Returns the verdict (`True` to accept, `None` when the novelty LLM
        must decide) and the metadata of the assessment so far.
        """
        novelty_metadata: Dict[str, Any] = {
            "novelty_checks_performed": 0,
            "novelty_total_cost": 0.0,
            "novelty_explanation": "",
            "max_similarity": 0.0,
            "similarity_scores": [],
        }

        similarity_scores = database.compute_similarity(
            code_embedding, parent_program.island_idx
        )
        if not similarity_scores:
            logger.info("NOVELTY CHECK: Accepting program due to no similarity scores.")
            return True, novelty_metadata

        max_similarity = max(similarity_scores)
        formatted_similarities = [f"{s:.2f}" for s in sorted(similarity_scores, reverse=True)]
        logger.info(f"Top-5 similarity scores: {formatted_similarities[:5]}")

        novelty_metadata["max_similarity"] = max_similarity
        novelty_metadata["similarity_scores"] = similarity_scores

        if max_similarity <= self.similarity_threshold:
            logger.info(
                "NOVELTY CHECK: Accepting program due to low similarity "
                f"({max_similarity:.3f} <= {self.similarity_threshold})"
            )
            return True, novelty_metadata
        return None, novelty_metadata

    def _log_llm_verdict(self, should_accept: bool, novelty_metadata: Dict[str, Any]) -> None:
        max_similarity = novelty_metadata["max_similarity"]
        novelty_cost = novelty_metadata["novelty_total_cost"]
        if should_accept:
            logger.info(
                "NOVELTY CHECK: Accepting program despite high similarity "
                f"({max_similarity:.3f} > {self.similarity_threshold}) "
                f"due to LLM novelty check (cost: {novelty_cost:.4f})."
            )
        else:
            logger.info(
                "NOVELTY CHECK: Rejecting program due to high similarity "
                f"({max_similarity:.3f} > {self.similarity_threshold})"
                + (
                    f" and LLM novelty check (cost: {novelty_cost:.4f})"
                    if novelty_cost > 0
                    else ""
                )
                + "."
            )

    def _user_msg(self, proposed_code: str, most_similar_program: Program) -> str:
        return NOVELTY_USER_MSG.format(
            language=self.language,
            existing_code=most_similar_program.code,
            proposed_code=proposed_code,
        )

    @staticmethod
    def _parse_response(response) -> Tuple[bool, str, float]:
        if response is None or response.content is None:
            logger.warning("Novelty LLM returned empty response")
            return True, "LLM response was empty", 0.0

        content = response.content.strip()
        api_cost = response.cost or 0.0
        is_novel = content.upper().startswith("NOVEL") or content.upper().startswith(
            "**NOVEL**"
        )
        return is_novel, content, api_cost

    def log_novelty_skip_message(self, reason: str) -> None:
        """Log a message about skipping novelty check."""
        logger.info(f"NOVELTY CHECK: Skipping rejection sampling - {reason}")


class NoveltyJudge(_BaseNoveltyJudge):
    """Handles novelty assessment for generated code using LLM-based comparison."""

    def __init__(
        self,
        novelty_llm_client: Optional[LLMClient] = None,
        language: str = "python",
        similarity_threshold: float = 1.0,
    ):
        super().__init__(novelty_llm_client, language, similarity_threshold)

    def assess_novelty(
        self,
        exec_fname: str,
        code_embedding: List[float],
        parent_program: Program,
        database,
    ) -> Tuple[bool, dict]:
        """
        Assess the novelty of one candidate, querying the novelty LLM at most
        once.

        Args:
            exec_fname: Path to the executable file containing the code
            code_embedding: Embedding vector of the proposed code
            parent_program: Parent program for island-based similarity
            database: Database instance for similarity computation

        Returns:
            Tuple of (should_accept, novelty_metadata)
        """
        verdict, novelty_metadata = self._check_similarity(
            code_embedding, parent_program, database
        )
        if verdict is not None:
            return verdict, novelty_metadata

        # High similarity detected - check with LLM if configured
        should_accept = False
        if self.novelty_llm_client is not None:
            most_similar_program = database.get_most_similar_program(
                code_embedding, parent_program.island_idx
            )
            if most_similar_program:
                try:
                    proposed_code = Path(exec_fname).read_text(encoding="utf-8")
                    is_novel, explanation, cost = self.check_llm_novelty(
                        proposed_code, most_similar_program
                    )
                    should_accept = is_novel
                    novelty_metadata["novelty_checks_performed"] += 1
                    novelty_metadata["novelty_total_cost"] += cost
                    novelty_metadata["novelty_explanation"] = explanation
                except Exception as e:
                    logger.warning(f"Error reading code for novelty check: {e}")

        self._log_llm_verdict(should_accept, novelty_metadata)
        return should_accept, novelty_metadata

    def check_llm_novelty(
        self, proposed_code: str, most_similar_program: Program
    ) -> Tuple[bool, str, float]:
        """
        Use LLM to judge if the proposed code is meaningfully different from
        the most similar program.

        Args:
            proposed_code: The newly generated code
            most_similar_program: The most similar existing program

        Returns:
            Tuple of (is_novel, explanation, api_cost)
        """
        if not self.novelty_llm_client:
            logger.debug("Novelty LLM not configured, skipping novelty check")
            return True, "No novelty LLM configured", 0.0

        try:
            response = self.novelty_llm_client.query(
                msg=self._user_msg(proposed_code, most_similar_program),
                system_msg=NOVELTY_SYSTEM_MSG,
                llm_kwargs=self.novelty_llm_client.get_kwargs(),
            )
            return self._parse_response(response)
        except Exception as e:
            logger.error(f"Error in novelty LLM check: {e}")
            return True, f"Error in novelty check: {e}", 0.0


class AsyncNoveltyJudge(_BaseNoveltyJudge):
    """Handles novelty assessment for generated code using LLM-based comparison."""

    def __init__(
        self,
        novelty_llm_client: Optional[AsyncLLMClient] = None,
        language: str = "python",
        similarity_threshold: float = 1.0,
    ):
        super().__init__(novelty_llm_client, language, similarity_threshold)

    async def assess_novelty(
        self,
        exec_fname: str,
        code_embedding: List[float],
        parent_program: Program,
        database,
    ) -> Tuple[bool, dict]:
        """
        Assess the novelty of one candidate, querying the novelty LLM at most
        once.

        Args:
            exec_fname: Path to the executable file containing the code
            code_embedding: Embedding vector of the proposed code
            parent_program: Parent program for island-based similarity
            database: Database instance for similarity computation

        Returns:
            Tuple of (should_accept, novelty_metadata)
        """
        verdict, novelty_metadata = self._check_similarity(
            code_embedding, parent_program, database
        )
        if verdict is not None:
            return verdict, novelty_metadata

        # High similarity detected - check with LLM if configured
        should_accept = False
        if self.novelty_llm_client is not None:
            most_similar_program = database.get_most_similar_program(
                code_embedding, parent_program.island_idx
            )
            if most_similar_program:
                try:
                    proposed_code = Path(exec_fname).read_text(encoding="utf-8")
                    is_novel, explanation, cost = await self.check_llm_novelty(
                        proposed_code, most_similar_program
                    )
                    should_accept = is_novel
                    novelty_metadata["novelty_checks_performed"] += 1
                    novelty_metadata["novelty_total_cost"] += cost
                    novelty_metadata["novelty_explanation"] = explanation
                except Exception as e:
                    logger.warning(f"Error reading code for novelty check: {e}")

        self._log_llm_verdict(should_accept, novelty_metadata)
        return should_accept, novelty_metadata

    async def check_llm_novelty(
        self, proposed_code: str, most_similar_program: Program
    ) -> Tuple[bool, str, float]:
        """
        Use LLM to judge if the proposed code is meaningfully different from
        the most similar program.

        Args:
            proposed_code: The newly generated code
            most_similar_program: The most similar existing program

        Returns:
            Tuple of (is_novel, explanation, api_cost)
        """
        if not self.novelty_llm_client:
            logger.debug("Novelty LLM not configured, skipping novelty check")
            return True, "No novelty LLM configured", 0.0

        try:
            response = await self.novelty_llm_client.query(
                msg=self._user_msg(proposed_code, most_similar_program),
                system_msg=NOVELTY_SYSTEM_MSG,
                llm_kwargs=self.novelty_llm_client.get_kwargs(),
            )
            return self._parse_response(response)
        except Exception as e:
            logger.error(f"Error in novelty LLM check: {e}")
            return True, f"Error in novelty check: {e}", 0.0
