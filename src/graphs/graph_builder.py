"""
Graph builder — constructs and caches LangGraph state machines.

The graph topology (nodes + edges) is static and compiled once.
LLM instances are injected per-request via BlogNode.
"""

from langgraph.graph import StateGraph, START, END
from src.llms.groqllm import GroqLLM
from src.states.blogstate import BlogState
from src.nodes.blog_node import BlogNode
from src.prompts.manager import PromptManager
from src.utils.logger import get_logger

logger = get_logger("graph_builder")


class GraphBuilder:
    """
    Builds and compiles LangGraph state machines for blog generation.
    
    Each request creates a new GraphBuilder with its own LLM instances,
    but the graph topology and compilation could be cached in a future
    optimization (see GraphCache below).
    """

    def __init__(self, fast_llm, quality_llm, prompt_manager: PromptManager | None = None):
        self.fast_llm = fast_llm
        self.quality_llm = quality_llm
        self.prompt_manager = prompt_manager or PromptManager()
        self.blog_node_obj: BlogNode | None = None

    def build_topic_graph(self) -> StateGraph:
        """Build graph for topic-only blog generation (no translation)."""
        self.blog_node_obj = BlogNode(self.fast_llm, self.quality_llm, self.prompt_manager)
        graph = StateGraph(BlogState)

        # Nodes
        graph.add_node("outline_generation", self.blog_node_obj.outline_generation)
        graph.add_node("title_creation", self.blog_node_obj.title_creation)
        graph.add_node("intro_generation", self.blog_node_obj.intro_generation)
        graph.add_node("section_generation", self.blog_node_obj.section_generation)
        graph.add_node("takeaways_cta", self.blog_node_obj.takeaways_cta)
        graph.add_node("review", self.blog_node_obj.review)

        # Edges
        graph.add_edge(START, "outline_generation")
        graph.add_edge("outline_generation", "title_creation")
        graph.add_edge("title_creation", "intro_generation")
        graph.add_edge("intro_generation", "section_generation")
        graph.add_edge("section_generation", "takeaways_cta")
        graph.add_edge("takeaways_cta", "review")
        graph.add_conditional_edges(
            "review",
            self.blog_node_obj.review_decision,
            {"pass": END, "rewrite": "section_generation"},
        )

        return graph

    def build_language_graph(self) -> StateGraph:
        """Build graph for blog generation with translation."""
        self.blog_node_obj = BlogNode(self.fast_llm, self.quality_llm, self.prompt_manager)
        graph = StateGraph(BlogState)

        # Nodes
        graph.add_node("outline_generation", self.blog_node_obj.outline_generation)
        graph.add_node("title_creation", self.blog_node_obj.title_creation)
        graph.add_node("intro_generation", self.blog_node_obj.intro_generation)
        graph.add_node("section_generation", self.blog_node_obj.section_generation)
        graph.add_node("takeaways_cta", self.blog_node_obj.takeaways_cta)
        graph.add_node("review", self.blog_node_obj.review)
        graph.add_node("translation", self.blog_node_obj.translation)

        # Edges
        graph.add_edge(START, "outline_generation")
        graph.add_edge("outline_generation", "title_creation")
        graph.add_edge("title_creation", "intro_generation")
        graph.add_edge("intro_generation", "section_generation")
        graph.add_edge("section_generation", "takeaways_cta")
        graph.add_edge("takeaways_cta", "review")
        graph.add_conditional_edges(
            "review",
            self.blog_node_obj.review_decision,
            {"pass": "translation", "rewrite": "section_generation"},
        )
        graph.add_edge("translation", END)

        return graph

    def setup_graph(self, usecase: str):
        """Compile and return a runnable graph for the given use case."""
        if usecase == "topic":
            graph = self.build_topic_graph()
        elif usecase == "language":
            graph = self.build_language_graph()
        else:
            raise ValueError(f"Unknown usecase: {usecase}. Must be 'topic' or 'language'.")

        return graph.compile()


# ─── LangGraph Studio Support ────────────────────────────────────────
# This compiled graph is used by LangGraph Studio / CLI for visualization.
# It requires GROQ_API_KEY in the environment.

try:
    groq = GroqLLM()
    _studio_pm = PromptManager()
    _studio_builder = GraphBuilder(groq.fast_llm(), groq.quality_llm(), _studio_pm)
    graph = _studio_builder.build_language_graph().compile()
except (ValueError, FileNotFoundError) as e:
    logger.warning("LangGraph Studio graph unavailable: %s", e)
    graph = None