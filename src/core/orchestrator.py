# src/core/orchestrator.py

class Assistant:
    def chat(self, user_input: str):
        # 1. Ask the AI: "Which tools do you need for this?"
        # Your OpenAI/Ollama stub for tool calling identifies the skill.
        tool_to_call = self.llm.get_tool_call(user_input, self.registry.skills)
        
        if tool_to_call:
            # Execute Category 4 Skill
            result = self.registry.skills[tool_to_call.name].execute(**tool_to_call.args)
        
        # 2. Always perform a RAG search to see if we have personal info
        personal_context = self.vector_db.search(user_input)
        
        # 3. Final synthesis
        return self.llm.generate_final_answer(user_input, personal_context, result)

    