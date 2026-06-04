import json
import re
import time
from google import genai
from google.genai import types

class AgentConfig:
    def __init__(self, use_planner=True, use_reflector=True, use_verifier=True, use_hybrid=True, use_semantic=True):
        self.use_planner = use_planner
        self.use_reflector = use_reflector
        self.use_verifier = use_verifier
        self.use_hybrid = use_hybrid
        self.use_semantic = use_semantic

    def to_dict(self):
        return {
            'use_planner': self.use_planner,
            'use_reflector': self.use_reflector,
            'use_verifier': self.use_verifier,
            'use_hybrid': self.use_hybrid,
            'use_semantic': self.use_semantic
        }

class LLMWrapper:
    def __init__(self, client=None):
        self.client = client
        self.tool_call_count = 0
        self.total_latency = 0.0

    def generate(self, system_instruction, prompt):
        self.tool_call_count += 1
        start_time = time.time()
        
        if self.client:
            try:
                config = types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,
                    max_output_tokens=2048
                )
                response = self.client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=prompt,
                    config=config
                )
                latency = time.time() - start_time
                self.total_latency += latency
                return response.text, latency
            except Exception as e:
                print(f"LLM call failed: {e}. Falling back to mock response.")
                
        # Mock LLM Fallback (for zero-cost/offline execution or testing)
        latency = time.time() - start_time
        self.total_latency += latency
        
        # Determine fallback based on prompt content
        if "decompose" in prompt.lower() or "planner" in system_instruction.lower():
            # Mock planner response
            return json.dumps([
                "What are the main architectural designs of LLM agents?",
                "How is retrieval-augmented generation (RAG) evaluated?",
                "What is the impact of tool use on agent reliability?"
            ]), latency
            
        elif "sufficient" in prompt.lower() or "reflection" in system_instruction.lower():
            # Mock reflection response
            return "SUFFICIENT", latency
            
        elif "verify" in prompt.lower() or "verifier" in system_instruction.lower():
            # Mock verifier response
            return "VERIFIED", latency
            
        else:
            # Mock synthesizer response
            return "Based on retrieved documents, agentic deep research systems decompose user queries to improve retrieval [arXiv:2506.18096]. LLM-as-a-judge provides a scalable evaluation method for RAG pipelines [arXiv:2306.05685]. Metrics like faithfulness are evaluated by checking if outputs match retrieved sources [arXiv:2309.15217].", latency

class DeepResearchAgent:
    def __init__(self, index, gemini_client=None):
        self.index = index
        self.llm = LLMWrapper(gemini_client)
        self.trace = []

    def reset_stats(self):
        self.llm.tool_call_count = 0
        self.llm.total_latency = 0.0
        self.trace = []

    def log_trace(self, step, data):
        self.trace.append({'step': step, 'data': data})
        print(f"\n--- [AGENT TRACE: {step}] ---")
        print(json.dumps(data, indent=2)[:500] + ("..." if len(json.dumps(data)) > 500 else ""))

    def plan_step(self, question):
        system_instruction = "You are a research planning assistant. Decompose a complex research question into 2 to 3 simpler sub-questions."
        prompt = (
            f"Question: {question}\n\n"
            "Decompose this question. Return ONLY a JSON list of strings representing the sub-questions. "
            "Do not include any Markdown formatting or extra text."
        )
        response_text, _ = self.llm.generate(system_instruction, prompt)
        
        try:
            # Extract JSON list
            match = re.search(r'\[.*\]', response_text.replace('\n', ' '))
            if match:
                sub_questions = json.loads(match.group(0))
            else:
                sub_questions = json.loads(response_text)
        except Exception:
            # Fallback if parsing fails
            sub_questions = [question]
            
        return sub_questions

    def retrieve_step(self, queries, config, k=4):
        retrieved_chunks = {}
        
        for query in queries:
            chunks = self.index.search(
                query, 
                k=k, 
                hybrid=config.use_hybrid, 
                use_semantic=config.use_semantic
            )
            for chunk in chunks:
                retrieved_chunks[chunk['chunk_id']] = chunk
                
        return list(retrieved_chunks.values())

    def reflect_step(self, question, sub_questions, chunks):
        system_instruction = "You are a research reflection assistant. Decide if the current retrieved papers provide enough evidence to fully answer the question."
        
        context_str = "\n".join([f"Source [{c['paper_id']}]: {c['text']}" for c in chunks])
        prompt = (
            f"Original Question: {question}\n"
            f"Planned Sub-questions: {sub_questions}\n\n"
            f"Retrieved Passages:\n{context_str}\n\n"
            "Is the retrieved evidence sufficient to answer the original question? "
            "Reply with exactly 'SUFFICIENT' if it is. "
            "Otherwise, reply with 'INSUFFICIENT: <new search query>' to look for more information. "
            "Keep the response short."
        )
        
        response_text, _ = self.llm.generate(system_instruction, prompt)
        response_text = response_text.strip()
        
        if response_text.startswith("SUFFICIENT"):
            return True, None
        else:
            # Extract new query
            new_query = response_text.replace("INSUFFICIENT:", "").strip()
            if not new_query:
                new_query = question
            return False, new_query

    def synthesize_step(self, question, chunks):
        system_instruction = (
            "You are a scientific synthesis assistant. Write a comprehensive, detailed, "
            "and factual answer to the research question using ONLY the provided retrieved passages. "
            "You must cite the source papers inline using their arXiv ID as [arXiv:ID] (e.g. [arXiv:2406.11200]). "
            "Do not hallucinate or make claims outside the context. Be academic and rigorous."
        )
        
        context_str = "\n".join([f"Source [{c['paper_id']}] (Title: {c['title']}): {c['text']}" for c in chunks])
        prompt = (
            f"Research Question: {question}\n\n"
            f"Retrieved Context:\n{context_str}\n\n"
            "Write the final cited report:"
        )
        
        response_text, _ = self.llm.generate(system_instruction, prompt)
        return response_text

    def verify_citations_step(self, answer, chunks):
        system_instruction = (
            "You are a citation verifier. Check whether claims citing specific papers "
            "are actually supported by the retrieved passages for those papers."
        )
        
        # Find citations like [arXiv:2406.11200]
        citations = re.findall(r'\[arXiv:([^\]\s]+)\]', answer)
        if not citations:
            return answer # No citations to verify
            
        verified_answer = answer
        for cit in set(citations):
            # Find chunks for this paper
            paper_chunks = [c for c in chunks if c['paper_id'] == cit]
            if not paper_chunks:
                # No chunks found for this citation! Flag it
                print(f"Warning: No retrieved chunks found for cited paper {cit}")
                # Remove citation or flag it
                verified_answer = verified_answer.replace(f" [arXiv:{cit}]", "")
                verified_answer = verified_answer.replace(f"[arXiv:{cit}]", "")
                continue
                
            paper_context = "\n".join([c['text'] for c in paper_chunks])
            
            # Find sentences containing the citation
            # Simple sentence splitting
            sentences = re.split(r'(?<=[.!?])\s+', answer)
            cit_sentences = [s for s in sentences if f"[arXiv:{cit}]" in s]
            
            for s in cit_sentences:
                prompt = (
                    f"Claim to verify: {s}\n\n"
                    f"Retrieved context for paper [arXiv:{cit}]:\n{paper_context}\n\n"
                    "Does the context support the claim? Answer exactly 'VERIFIED' or 'UNVERIFIED'. "
                    "If UNVERIFIED, explain in one short sentence."
                )
                response_text, _ = self.llm.generate(system_instruction, prompt)
                response_text = response_text.strip()
                
                if "UNVERIFIED" in response_text:
                    print(f"Citation [arXiv:{cit}] failed verification: {response_text}")
                    # Remove the citation from the sentence
                    s_cleaned = s.replace(f" [arXiv:{cit}]", "").replace(f"[arXiv:{cit}]", "")
                    verified_answer = verified_answer.replace(s, s_cleaned)
                    
        return verified_answer

    def run_research(self, question, config=None):
        if config is None:
            config = AgentConfig()
            
        self.reset_stats()
        self.log_trace("START", {"question": question, "config": config.to_dict()})
        
        # 1. Planning Step
        if config.use_planner:
            sub_questions = self.plan_step(question)
            self.log_trace("PLAN", {"sub_questions": sub_questions})
        else:
            sub_questions = [question]
            self.log_trace("PLAN_SKIPPED", {"sub_questions": sub_questions})
            
        # 2. Retrieval Step
        retrieved_chunks = self.retrieve_step(sub_questions, config)
        self.log_trace("RETRIEVAL", {"num_chunks": len(retrieved_chunks), "chunks": [{"id": c['chunk_id'], "paper": c['paper_id']} for c in retrieved_chunks]})
        
        # 3. Reflection Loop (Dynamic Search)
        rounds = 0
        max_rounds = 2 # max 2 extra searches if reflection fails
        
        if config.use_reflector and len(retrieved_chunks) > 0:
            while rounds < max_rounds:
                sufficient, new_query = self.reflect_step(question, sub_questions, retrieved_chunks)
                self.log_trace(f"REFLECTION_ROUND_{rounds+1}", {"sufficient": sufficient, "new_query": new_query})
                
                if sufficient:
                    break
                else:
                    # Retrieve again with new query and add to context
                    more_chunks = self.retrieve_step([new_query], config, k=3)
                    existing_ids = {c['chunk_id'] for c in retrieved_chunks}
                    added = 0
                    for c in more_chunks:
                        if c['chunk_id'] not in existing_ids:
                            retrieved_chunks.append(c)
                            added += 1
                    self.log_trace(f"RETRIEVAL_ROUND_{rounds+1}", {"added_chunks": added, "total_chunks": len(retrieved_chunks)})
                    rounds += 1
        else:
            self.log_trace("REFLECTION_SKIPPED", {})
            
        # 4. Synthesis Step
        if not retrieved_chunks:
            # Fallback if no context found
            return "No relevant papers found in the corpus to answer this question.", self.llm.tool_call_count, self.llm.total_latency
            
        raw_answer = self.synthesize_step(question, retrieved_chunks)
        self.log_trace("SYNTHESIS", {"answer_len": len(raw_answer), "preview": raw_answer[:300] + "..."})
        
        # 5. Citation Verification Step
        if config.use_verifier:
            final_answer = self.verify_citations_step(raw_answer, retrieved_chunks)
            self.log_trace("VERIFICATION", {"answer_len": len(final_answer), "preview": final_answer[:300] + "..."})
        else:
            final_answer = raw_answer
            self.log_trace("VERIFICATION_SKIPPED", {})
            
        return final_answer, self.llm.tool_call_count, self.llm.total_latency
