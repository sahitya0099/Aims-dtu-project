import os
import json
import re
import time
import numpy as np
import pandas as pd
from agent import DeepResearchAgent, AgentConfig
from google import genai
from google.genai import types

QUESTIONS_FILE = 'eval/questions.jsonl'
PREDICTIONS_DIR = 'predictions'

MOCK_QUESTIONS = [
    # Factoid Questions (10)
    {"id": "F1", "type": "factoid", "question": "What is the key objective of the Ragas framework as described in paper 2309.15217?", "expected_citations": ["2309.15217"]},
    {"id": "F2", "type": "factoid", "question": "Explain how the ReAct framework combines reasoning and acting in language models according to 2210.03629.", "expected_citations": ["2210.03629"]},
    {"id": "F3", "type": "factoid", "question": "What is the primary contribution of the Deep Research Agents survey (arxiv:2506.18096)?", "expected_citations": ["2506.18096"]},
    {"id": "F4", "type": "factoid", "question": "Explain how Reflexion optimizes agent performance using verbal feedback as detailed in 2303.11366.", "expected_citations": ["2303.11366"]},
    {"id": "F5", "type": "factoid", "question": "How does Self-RAG decide when to retrieve new documents in 2310.11511?", "expected_citations": ["2310.11511"]},
    {"id": "F6", "type": "factoid", "question": "What is MT-bench and how does it evaluate LLMs as judges based on 2306.05685?", "expected_citations": ["2306.05685"]},
    {"id": "F7", "type": "factoid", "question": "What reinforcement learning algorithm is used in ReSearch according to the survey?", "expected_citations": ["2506.18096"]},
    {"id": "F8", "type": "factoid", "question": "Explain how the Model Context Protocol (MCP) is integrated into tool-use frameworks.", "expected_citations": ["2506.18096"]},
    {"id": "F9", "type": "factoid", "question": "What base models are evaluated in Storm according to the search engine comparison table?", "expected_citations": ["2506.18096"]},
    {"id": "F10", "type": "factoid", "question": "What is the average agreement rate between strong LLM judges and human preferences in MT-bench?", "expected_citations": ["2306.05685"]},

    # Comparative Questions (10)
    {"id": "C1", "type": "comparative", "question": "Compare the reasoning and acting loops of ReAct (2210.03629) and Reflexion (2303.11366).", "expected_citations": ["2210.03629", "2303.11366"]},
    {"id": "C2", "type": "comparative", "question": "How do Self-RAG (2310.11511) and standard RAG differ in how they make retrieval decisions?", "expected_citations": ["2310.11511", "2506.18096"]},
    {"id": "C3", "type": "comparative", "question": "What are the key differences between Ragas (2309.15217) and LLM-as-a-judge in MT-bench (2306.05685) for RAG pipelines evaluation?", "expected_citations": ["2309.15217", "2306.05685"]},
    {"id": "C4", "type": "comparative", "question": "Contrast static and dynamic agentic workflows as categorized in Deep Research Agents (2506.18096).", "expected_citations": ["2506.18096"]},
    {"id": "C5", "type": "comparative", "question": "Compare the planning models of single-agent and multi-agent deep research configurations.", "expected_citations": ["2506.18096"]},
    {"id": "C6", "type": "comparative", "question": "How do API-based retrieval methods and browser-based exploration contrast in deep research environments?", "expected_citations": ["2506.18096"]},
    {"id": "C7", "type": "comparative", "question": "What are the trade-offs in search capability between Search-o1 and R1-Searcher based on the survey?", "expected_citations": ["2506.18096"]},
    {"id": "C8", "type": "comparative", "question": "Compare the GAIA benchmark score differences between Grok DeepSearch and Perplexity Deep Research.", "expected_citations": ["2506.18096"]},
    {"id": "C9", "type": "comparative", "question": "Explain how the RRF hybrid ranker combines sparse lexical score (BM25) and dense vector semantic score.", "expected_citations": ["2506.18096"]},
    {"id": "C10", "type": "comparative", "question": "Compare the citation verification strategies of AgentRxiv and other deep research frameworks.", "expected_citations": ["2506.18096"]},

    # Survey Questions (10)
    {"id": "S1", "type": "survey", "question": "Provide a comprehensive survey on the evolution of Deep Research (DR) agent architectures from early 2024 to 2026.", "expected_citations": ["2506.18096"]},
    {"id": "S2", "type": "survey", "question": "Summarize how feedback, reflection, and evaluation loops are integrated across ReAct, Reflexion, Self-RAG, and RAGAS.", "expected_citations": ["2210.03629", "2303.11366", "2310.11511", "2309.15217"]},
    {"id": "S3", "type": "survey", "question": "Analyze how different agentic deep research systems implement tool use, code execution, and Model Context Protocols (MCPs).", "expected_citations": ["2506.18096"]},
    {"id": "S4", "type": "survey", "question": "What are the primary failure modes of agentic deep research systems, and how do components like reflectors and citation verifiers mitigate them?", "expected_citations": ["2506.18096"]},
    {"id": "S5", "type": "survey", "question": "Summarize the design space of LLM-as-a-judge frameworks for evaluating LLM outputs and human preference alignment.", "expected_citations": ["2306.05685", "2506.18096"]},
    {"id": "S6", "type": "survey", "question": "Discuss how reinforcement learning methods (PPO, GRPO, DPO) are applied to training search-enhanced LLMs.", "expected_citations": ["2506.18096"]},
    {"id": "S7", "type": "survey", "question": "Provide a detailed survey of QA benchmarks (Hotpot, 2Wiki, NQ, GPQA) used to evaluate Deep Research agents.", "expected_citations": ["2506.18096"]},
    {"id": "S8", "type": "survey", "question": "Discuss the limitations of current benchmarks for evaluating Deep Research agents according to the roadmap.", "expected_citations": ["2506.18096"]},
    {"id": "S9", "type": "survey", "question": "How has retrieval augmented generation (RAG) evolved to incorporate active retrieval, reranking, and citation verification in LLM agent systems?", "expected_citations": ["2310.11511", "2309.15217", "2506.18096"]},
    {"id": "S10", "type": "survey", "question": "Analyze how the integration of multi-agent collaboration structures affects latency, cost, and accuracy in deep research systems.", "expected_citations": ["2506.18096"]}
]

def ensure_questions():
    """
    Ensures that the eval/questions.jsonl file exists and has data.
    """
    os.makedirs(os.path.dirname(QUESTIONS_FILE), exist_ok=True)
    if not os.path.exists(QUESTIONS_FILE):
        print(f"Creating mock questions file at {QUESTIONS_FILE}...")
        with open(QUESTIONS_FILE, 'w', encoding='utf-8') as f:
            for q in MOCK_QUESTIONS:
                f.write(json.dumps(q) + '\n')
                
def load_questions():
    ensure_questions()
    questions = []
    with open(QUESTIONS_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))
    return questions

def calculate_citation_metrics(extracted_citations, expected_citations):
    """
    Calculates citation precision and recall.
    """
    extracted = set(extracted_citations)
    expected = set(expected_citations)
    
    if not extracted:
        precision = 0.0
    else:
        precision = len(extracted & expected) / len(extracted)
        
    if not expected:
        recall = 1.0
    else:
        recall = len(extracted & expected) / len(expected)
        
    return precision, recall

def evaluate_judge_fallback(question, answer):
    """
    Local keyword-based fallback judge for scoring answer accuracy and faithfulness.
    Returns simulated correctness and faithfulness scores between 0.0 and 1.0.
    """
    # Simple overlap score
    q_words = set(re.findall(r'\b\w+\b', question.lower())) - {'what', 'is', 'the', 'how', 'does', 'compare', 'in', 'of', 'and', 'to', 'differ'}
    a_words = set(re.findall(r'\b\w+\b', answer.lower()))
    
    if not q_words:
        overlap = 1.0
    else:
        overlap = len(q_words & a_words) / len(q_words)
        
    # Check if citations are formatted correctly
    has_citations = bool(re.search(r'\[arXiv:[^\]]+\]', answer))
    
    correctness = min(1.0, overlap * 1.5 + (0.2 if has_citations else 0.0))
    faithfulness = 1.0 if has_citations else 0.5
    
    return correctness, faithfulness

def run_evaluation(agent, client=None, configurations=None, max_questions=30):
    """
    Runs the evaluation suite over all configurations.
    """
    if configurations is None:
        configurations = {
            "full_agent": AgentConfig(use_planner=True, use_reflector=True, use_verifier=True, use_hybrid=True, use_semantic=True),
            "baseline": AgentConfig(use_planner=False, use_reflector=False, use_verifier=False, use_hybrid=False, use_semantic=True),
            "no_planner": AgentConfig(use_planner=False, use_reflector=True, use_verifier=True, use_hybrid=True, use_semantic=True),
            "no_reflector": AgentConfig(use_planner=True, use_reflector=False, use_verifier=True, use_hybrid=True, use_semantic=True),
            "no_verifier": AgentConfig(use_planner=True, use_reflector=True, use_verifier=False, use_hybrid=True, use_semantic=True),
            "no_hybrid": AgentConfig(use_planner=True, use_reflector=True, use_verifier=True, use_hybrid=False, use_semantic=True),
            "no_semantic": AgentConfig(use_planner=True, use_reflector=True, use_verifier=True, use_hybrid=True, use_semantic=False)
        }
        
    questions = load_questions()[:max_questions]
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    
    ablation_results = []
    
    for config_name, config in configurations.items():
        print(f"\n==========================================")
        print(f"RUNNING CONFIGURATION: {config_name}")
        print(f"==========================================")
        
        predictions_file = os.path.join(PREDICTIONS_DIR, f"{config_name}.jsonl")
        
        config_latencies = []
        config_tool_calls = []
        config_precisions = []
        config_recalls = []
        config_correctness = []
        config_faithfulness = []
        
        with open(predictions_file, 'w', encoding='utf-8') as pf:
            for idx, q in enumerate(questions):
                print(f"\n[{idx+1}/{len(questions)}] Question {q['id']} ({q['type']}): {q['question']}")
                
                # Run agent
                start_time = time.time()
                answer, tool_calls, total_latency = agent.run_research(q['question'], config)
                latency = time.time() - start_time
                
                # Extract citations
                extracted_citations = re.findall(r'\[arXiv:([^\]\s]+)\]', answer)
                
                # Calculate metrics
                prec, rec = calculate_citation_metrics(extracted_citations, q['expected_citations'])
                
                # Evaluate answer (accuracy & faithfulness)
                if client:
                    try:
                        # LLM-as-a-judge
                        system_instruction = "You are an AI research evaluation judge."
                        prompt = (
                            f"Question: {q['question']}\n"
                            f"Expected papers: {q['expected_citations']}\n"
                            f"Answer: {answer}\n\n"
                            "Evaluate this answer for Correctness (score 0 to 5) and Faithfulness to context (score 0 to 5). "
                            "Return ONLY a JSON object: {\"correctness\": float, \"faithfulness\": float}"
                        )
                        config_eval = types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.0
                        )
                        response = client.models.generate_content(
                            model='gemini-2.5-flash',
                            contents=prompt,
                            config=config_eval
                        )
                        match = re.search(r'\{.*\}', response.text)
                        eval_data = json.loads(match.group(0)) if match else json.loads(response.text)
                        
                        correctness = eval_data.get('correctness', 0.0) / 5.0
                        faithfulness = eval_data.get('faithfulness', 0.0) / 5.0
                    except Exception as e:
                        print(f"LLM evaluation failed: {e}. Using fallback.")
                        correctness, faithfulness = evaluate_judge_fallback(q['question'], answer)
                else:
                    correctness, faithfulness = evaluate_judge_fallback(q['question'], answer)
                    
                # Log metrics
                config_latencies.append(latency)
                config_tool_calls.append(tool_calls)
                config_precisions.append(prec)
                config_recalls.append(rec)
                config_correctness.append(correctness)
                config_faithfulness.append(faithfulness)
                
                # Log prediction to file
                prediction = {
                    'question_id': q['id'],
                    'question': q['question'],
                    'answer': answer,
                    'citations': extracted_citations,
                    'accuracy': correctness,
                    'faithfulness': faithfulness,
                    'citation_precision': prec,
                    'citation_recall': rec,
                    'latency': latency,
                    'tool_calls': tool_calls
                }
                pf.write(json.dumps(prediction) + '\n')
                
        # Aggregate configuration metrics
        ablation_results.append({
            'Configuration': config_name,
            'Accuracy': np.mean(config_correctness),
            'Faithfulness': np.mean(config_faithfulness),
            'Citation Precision': np.mean(config_precisions),
            'Citation Recall': np.mean(config_recalls),
            'Latency (s)': np.mean(config_latencies),
            'Tool Calls': np.mean(config_tool_calls)
        })
        
    df = pd.DataFrame(ablation_results)
    print("\n==========================================")
    print("FINAL ABLATION TABLE")
    print("==========================================")
    print(df.to_string(index=False))
    return df
