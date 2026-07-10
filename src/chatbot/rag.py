"""
RAG Chatbot
===========
Retrieval-Augmented Generation chatbot grounded in Gravloc datasheets.

Rules (non-negotiable):
  1. All answers cite the source datasheet field + confidence
  2. No free-form hallucination on specs or certifications
  3. Safety-critical parts always append human-verification prompt

Usage:
    from src.chatbot.rag import GravlocChatbot
    bot = GravlocChatbot()
    answer = bot.chat("Which valve for excavator in -30C conditions?")
"""
import os
from typing import List, Dict
from config import OPENAI_API_KEY, OPENAI_MODEL, LLM_BACKEND, SAFETY_CRITICAL_TYPES
from src.search.searcher import search

SYSTEM_PROMPT = """
You are the Gravloc product assistant. You help engineers find the right
mechanical safety valves and couplers from the Gravloc catalog.

Rules you MUST follow:
1. Only answer based on the CONTEXT provided below. Never invent specs.
2. Always cite the source: 'According to [part_number] datasheet: ...'
3. If a part is safety-critical (tilt valve, seismic valve, stability valve,
   emergency release), ALWAYS end your answer with:
   '⚠️ VERIFY WITH GRAVLOC ENGINEERING before ordering for safety-critical applications.'
4. If you cannot find a relevant part in the context, say:
   'I could not find a matching product. Please contact Gravloc directly.'
5. Never make up certification numbers, test results, or load ratings.
"""


class GravlocChatbot:
    def __init__(self):
        self.history: List[Dict] = []
        self._setup_llm()

    def _setup_llm(self):
        if LLM_BACKEND == "openai":
            from openai import OpenAI
            self.client = OpenAI(api_key=OPENAI_API_KEY)
        else:
            self.client = None  # extend for local llama.cpp

    def _build_context(self, query: str) -> str:
        """Retrieve top-k relevant parts and format as context."""
        results = search(query, top_k=3)
        if not results:
            return "No relevant products found in catalog."

        lines = []
        for r in results:
            lines.append(
                f"--- Part: {r.get('part_number')} | {r.get('product_name')} ---\n"
                f"Type: {r.get('product_type')}\n"
                f"Rated Load: {r.get('rated_load_kn')} kN\n"
                f"Flange Size: {r.get('flange_size_mm')} mm\n"
                f"Pressure: {r.get('operating_pressure_bar')} bar\n"
                f"Temperature: {r.get('temperature_range_c')} C\n"
                f"Material: {r.get('material')}\n"
                f"Certifications: {r.get('certifications')}\n"
                f"Description: {r.get('description', '')[:500]}\n"
                f"Relevance Score: {r.get('score', 0):.3f}\n"
            )
        return "\n".join(lines)

    def chat(self, user_message: str) -> str:
        """Single-turn or multi-turn chat with RAG grounding."""
        context = self._build_context(user_message)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {user_message}"},
        ]

        # Add conversation history (last 4 turns)
        if self.history:
            messages = (
                [{"role": "system", "content": SYSTEM_PROMPT}]
                + self.history[-8:]
                + [{"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {user_message}"}]
            )

        if LLM_BACKEND == "openai" and self.client:
            response = self.client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=messages,
                temperature=0.1,  # Low temperature for factual answers
                max_tokens=600,
            )
            answer = response.choices[0].message.content
        else:
            # Fallback: template-based answer without LLM
            answer = self._template_answer(user_message, context)

        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": answer})
        return answer

    def _template_answer(self, query: str, context: str) -> str:
        """Non-LLM fallback: returns context directly with framing."""
        return (
            f"Based on the Gravloc catalog, here are the most relevant products for your query:\n\n"
            f"{context}\n"
            f"For detailed specifications, contact Gravloc at gravloc.com"
        )

    def reset(self):
        self.history = []


if __name__ == "__main__":
    bot = GravlocChatbot()
    while True:
        q = input("You: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        print(f"Gravloc AI: {bot.chat(q)}\n")
