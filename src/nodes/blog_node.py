"""
Blog pipeline nodes — thin orchestrators that wire prompts to LLMs and manage state.

Each node:
1. Loads its prompt from PromptManager
2. Builds the LangChain chain (prompt | llm)
3. Invokes with retry
4. Returns state updates with NEW object instances (no mutation)

Prompt content lives in src/prompts/templates/ — edit there to change LLM behavior.
"""

from src.states.blogstate import BlogState
from src.states.blogstate import Blog, BlogOutline, BlogSection, TitleMeta, TakeawayCTA, ReviewResult
from src.prompts.manager import PromptManager
from src.utils.retry import retry_llm_call
from src.utils.logger import get_logger

logger = get_logger("blog_node")

# Schema registry — maps config.output_schema string to actual Pydantic class
SCHEMA_REGISTRY: dict[str, type] = {
    "BlogOutline": BlogOutline,
    "TitleMeta": TitleMeta,
    "TakeawayCTA": TakeawayCTA,
    "ReviewResult": ReviewResult,
}


class BlogNode:
    """
    Pipeline node class — each method is a LangGraph node function.

    Nodes are thin orchestrators: they load prompts, invoke LLMs, and return state updates.
    All prompt content and inference parameters are managed by PromptManager.

    IMPORTANT: Nodes return NEW object instances rather than mutating existing state.
    This ensures safety under retries, checkpointing, and potential parallelization.
    """

    def __init__(self, fast_llm, quality_llm, prompt_manager: PromptManager | None = None):
        self.fast_llm = fast_llm
        self.quality_llm = quality_llm
        self.prompts = prompt_manager or PromptManager()

    def _get_llm(self, config):
        """Select LLM based on prompt config's model_target."""
        if config.model_target == "fast":
            return self.fast_llm
        return self.quality_llm

    def outline_generation(self, state: BlogState):
        """Generate a structured outline from the topic."""
        logger.info("Generating outline for topic: %s", state["topic"])

        prompt_template, config = self.prompts.get("outline_generation")
        llm = self._get_llm(config)
        structured_llm = llm.with_structured_output(SCHEMA_REGISTRY[config.output_schema])

        chain = prompt_template | structured_llm
        outline = retry_llm_call(lambda: chain.invoke({"topic": state["topic"]}))

        logger.info("Outline generated with %d sections", len(outline.sections))
        return {"outline": outline}

    def title_creation(self, state: BlogState):
        """Generate SEO title and meta description from topic + outline."""
        logger.info("Generating title for topic: %s", state["topic"])

        prompt_template, config = self.prompts.get("title_creation")
        llm = self._get_llm(config)
        structured_llm = llm.with_structured_output(SCHEMA_REGISTRY[config.output_schema])

        chain = prompt_template | structured_llm
        sections_str = ", ".join(s.heading for s in state["outline"].sections)

        response = retry_llm_call(lambda: chain.invoke({
            "topic": state["topic"],
            "sections": sections_str,
        }))

        blog = Blog(
            title=response.title,
            meta_description=response.meta_description,
            introduction="",
            sections=[],
            key_takeaways=[],
            call_to_action="",
        )
        return {"blog": blog}

    def intro_generation(self, state: BlogState):
        """Write an engaging introduction with a hook."""
        blog = state["blog"]
        logger.info("Generating introduction for: %s", blog.title)

        prompt_template, config = self.prompts.get("intro_generation")
        llm = self._get_llm(config)

        chain = prompt_template | llm
        sections_str = ", ".join(s.heading for s in state["outline"].sections)

        response = retry_llm_call(lambda: chain.invoke({
            "title": blog.title,
            "sections": sections_str,
        }))

        # Return a NEW Blog instance with introduction populated (no mutation)
        updated_blog = blog.model_copy(update={"introduction": response.content.strip()})
        return {"blog": updated_blog}

    def section_generation(self, state: BlogState):
        """Generate each blog section using the outline."""
        blog = state["blog"]
        outline = state["outline"]
        review_feedback = state.get("review_feedback", "")

        variant = "rewrite" if review_feedback else "default"
        prompt_template, config = self.prompts.get("section_generation", variant=variant)
        llm = self._get_llm(config)

        logger.info("Generating sections (variant=%s, count=%d)", variant, len(outline.sections))

        sections = []
        previous_headings = []

        for section_data in outline.sections:
            invoke_params = {
                "title": blog.title,
                "heading": section_data.heading,
                "key_points": ", ".join(section_data.key_points),
                "previous_sections": ", ".join(previous_headings) if previous_headings else "None (this is the first section)",
            }

            if review_feedback:
                invoke_params["review_feedback"] = review_feedback

            chain = prompt_template | llm
            response = retry_llm_call(lambda params=invoke_params: chain.invoke(params))

            sections.append(BlogSection(
                heading=section_data.heading,
                content=response.content.strip(),
            ))
            previous_headings.append(section_data.heading)

        # Return a NEW Blog instance with sections populated (no mutation)
        updated_blog = blog.model_copy(update={"sections": sections})
        return {"blog": updated_blog}

    def takeaways_cta(self, state: BlogState):
        """Generate key takeaways and call-to-action from the full blog."""
        blog = state["blog"]
        logger.info("Generating takeaways and CTA")

        prompt_template, config = self.prompts.get("takeaways_cta")
        llm = self._get_llm(config)
        structured_llm = llm.with_structured_output(SCHEMA_REGISTRY[config.output_schema])

        full_content = self._assemble_blog_content(blog)

        chain = prompt_template | structured_llm
        response = retry_llm_call(lambda: chain.invoke({"full_content": full_content}))

        # Return a NEW Blog instance with takeaways and CTA populated (no mutation)
        updated_blog = blog.model_copy(update={
            "key_takeaways": response.key_takeaways,
            "call_to_action": response.call_to_action,
        })
        return {"blog": updated_blog}

    def review(self, state: BlogState):
        """Score blog quality and provide improvement feedback."""
        blog = state["blog"]
        review_count = state.get("review_count", 0)
        logger.info("Reviewing blog (review #%d)", review_count + 1)

        prompt_template, config = self.prompts.get("review")
        llm = self._get_llm(config)
        structured_llm = llm.with_structured_output(SCHEMA_REGISTRY[config.output_schema])

        full_content = self._assemble_blog_content(blog)

        chain = prompt_template | structured_llm
        result = retry_llm_call(lambda: chain.invoke({"full_content": full_content}))

        logger.info("Review score: %d/10", result.review_score)
        return {
            "review_feedback": result.feedback,
            "review_count": review_count + 1,
            "review_score": result.review_score,
        }

    def review_decision(self, state: BlogState) -> str:
        """Routing function: pass if score >= 7 or loop cap reached, else rewrite."""
        if state.get("review_count", 0) >= 2:
            logger.info("Review loop cap reached — passing")
            return "pass"
        if state.get("review_score", 10) >= 7:
            logger.info("Review score >= 7 — passing")
            return "pass"
        logger.info("Review score < 7 — triggering rewrite")
        return "rewrite"

    def translation(self, state: BlogState):
        """Translate the full blog content into the target language."""
        blog = state["blog"]
        target_lang = state.get("current_language", "")

        if not target_lang:
            return {"blog": blog}

        logger.info("Translating blog to: %s", target_lang)

        prompt_template, config = self.prompts.get("translation")
        llm = self._get_llm(config)

        full_blog_markdown = self._assemble_full_markdown(blog)

        chain = prompt_template | llm
        response = retry_llm_call(lambda: chain.invoke({
            "target_language": target_lang,
            "full_blog_markdown": full_blog_markdown,
        }))

        return {
            "translated_content": response.content,
            "blog": blog,
        }

    # ─── Helper Methods ───────────────────────────────────────────────

    @staticmethod
    def _assemble_blog_content(blog: Blog) -> str:
        """Assemble blog sections into a single content string for review/takeaways."""
        return "\n\n".join(
            [blog.introduction]
            + [f"## {section.heading}\n{section.content}" for section in blog.sections]
        )

    @staticmethod
    def _assemble_full_markdown(blog: Blog) -> str:
        """Assemble the complete blog as markdown for translation."""
        parts = [f"# {blog.title}", blog.introduction]
        for section in blog.sections:
            parts.append(f"## {section.heading}\n{section.content}")
        parts.append("## Key Takeaways")
        parts.append("\n".join(f"- {t}" for t in blog.key_takeaways))
        parts.append(blog.call_to_action)
        return "\n\n".join(parts)