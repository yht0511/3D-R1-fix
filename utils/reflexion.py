import json
from abc import ABC, abstractmethod
from typing import Callable, List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed

# LangChain components for building blocks
from langchain_core.language_models.base import BaseLanguageModel
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain.vectorstores.base import VectorStoreRetriever
from langchain_core.runnables import Runnable
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import Generation, LLMResult
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI

# --- Data Structures ---
# Use dataclasses to define clear data structures for inputs and outputs.

@dataclass
class Trajectory:
    """Represents a single attempt or 'trajectory' by the actor."""
    instruction: str
    answer: str
    memories: List[str] = field(default_factory=list)

@dataclass
class EvaluationResult:
    """Represents the outcome of an evaluation."""
    passed: bool
    score: float
    critique: str

@dataclass
class Trial:
    """Represents a full trial, including trajectory, evaluation, and reflection."""
    trajectory: Trajectory
    evaluation: EvaluationResult
    reflection: Optional[str] = None


# --- Abstract Base Classes for Extensibility ---
# Define interfaces to allow for easy swapping of components.

class BaseEvaluator(ABC):
    """Abstract base class for all evaluators."""
    @abstractmethod
    def evaluate(self, trajectories: List[Trajectory]) -> List[EvaluationResult]:
        """Evaluates a batch of trajectories and returns a list of results."""
        pass

class BaseSelfReflector(ABC):
    """Abstract base class for all self-reflectors."""
    @abstractmethod
    def reflect(self, trajectories: List[Trajectory], evaluations: List[EvaluationResult]) -> List[str]:
        """Generates reflections for a batch of failed trajectories."""
        pass


# --- Core Components ---

class Actor:
    """
    The Actor is responsible for generating a response to an instruction.
    It uses memory (reflections) to improve its performance over trials.
    """
    def __init__(
        self,
        vlm_callable: Callable[[List[str], List[int]], List[str]],
        memory_retriever: VectorStoreRetriever,
    ):
        """
        Initializes the Actor.
        
        Args:
            vlm_callable: A function that takes a batch of prompts and their original indices,
                          and returns a batch of answers.
            memory_retriever: A retriever to fetch relevant memories/reflections.
        """
        self.vlm_callable = vlm_callable
        self.memory_retriever = memory_retriever

    def step(self, instructions: List[str], short_term_memories: List[List[str]], indices: List[int]) -> List[Trajectory]:
        """
        Performs one step of action generation for a batch of instructions.
        
        Args:
            instructions: A list of primary instructions.
            short_term_memories: A list of lists, where each inner list contains reflections.
            indices: The original indices of the instructions in the full batch.

        Returns:
            A list of Trajectory objects for the batch.
        """
        prompts = []
        all_memories_list = []
        for i, instruction in enumerate(instructions):
            # Retrieve relevant long-term memories (inefficient, but correct for now)
            retrieved_docs = self.memory_retriever.invoke(instruction)
            long_term_memories = [doc.page_content for doc in retrieved_docs]
            
            # Combine memories
            all_memories = short_term_memories[i] + long_term_memories
            all_memories_list.append(all_memories)
            formatted_memories = "\n- ".join(all_memories)

            # Formulate the prompt for the VLM
            if formatted_memories:
                prompt = (
                    f"Instruction: {instruction}\n\n"
                    f"Based on past attempts, consider the following insights:\n- {formatted_memories}\n\n"
                    f"Now, attempt the instruction again."
                )
            else:
                prompt = f"Instruction: {instruction}"
            prompts.append(prompt)

        # Call the external VLM function with the batch of prompts and original indices
        answers = self.vlm_callable(prompts, indices)

        # Create a list of Trajectory objects
        trajectories = []
        for i, instruction in enumerate(instructions):
            trajectories.append(Trajectory(
                instruction=instruction,
                answer=answers[i],
                memories=all_memories_list[i]
            ))
        return trajectories

class LLMEvaluator(BaseEvaluator):
    """
    An Evaluator that uses a Language Model to assess a trajectory.
    """
    def __init__(self, llm: BaseLanguageModel):
        """
        Initializes the LLM-based evaluator.
        
        Args:
            llm: A LangChain-compatible language model.
        """
        prompt = PromptTemplate(
            input_variables=["instruction", "answer"],
            template=(
                "You are an impartial evaluator. Evaluate if the provided answer successfully "
                "fulfills the given instruction.\n"
                "Instruction: {instruction}\n"
                "Answer: {answer}\n\n"
                "Provide your evaluation as a JSON object with three keys: "
                "'passed' (boolean), 'score' (float from 0.0 to 1.0), and "
                "'critique' (a brief explanation).\n"
                "JSON:"
            )
        )
        self.chain: Runnable = prompt | llm | StrOutputParser()

    def evaluate(self, trajectories: List[Trajectory]) -> List[EvaluationResult]:
        """
        Evaluates a batch of trajectories using the LLM.
        """
        results = []
        for trajectory in trajectories:
            response = self.chain.invoke({
                "instruction": trajectory.instruction,
                "answer": trajectory.answer
            })
            try:
                result = json.loads(response)
                results.append(EvaluationResult(
                    passed=result.get("passed", False),
                    score=result.get("score", 0.0),
                    critique=result.get("critique", "No critique provided.")
                ))
            except json.JSONDecodeError:
                results.append(EvaluationResult(
                    passed=False,
                    score=0.0,
                    critique=f"Evaluation failed due to invalid JSON response: {response}"
                ))
        return results

class LLMSelfReflector(BaseSelfReflector):
    """
    A Self-Reflector that uses a Language Model to generate insights from failures.
    """
    def __init__(self, llm: BaseLanguageModel):
        """
        Initializes the LLM-based self-reflector.
        
        Args:
            llm: A LangChain-compatible language model.
        """
        prompt = PromptTemplate(
            input_variables=["instruction", "answer", "critique"],
            template=(
                "You are a self-reflection expert. You analyze a failed attempt to "
                "complete an instruction and generate a concise, actionable insight to "
                "guide the next attempt.\n"
                "Instruction: {instruction}\n"
                "Answer: {answer}\n"
                "Critique of Failure: {critique}\n\n"
                "Based on this, provide a short, memorable reflection (1-2 sentences) "
                "on what to do differently next time.\n"
                "Reflection:"
            )
        )
        self.chain: Runnable = prompt | llm | StrOutputParser()

    def reflect(self, trajectories: List[Trajectory], evaluations: List[EvaluationResult]) -> List[str]:
        """
        Generates reflections for a batch of failed trajectories.
        """
        reflections = []
        for traj, eval_res in zip(trajectories, evaluations):
            if eval_res.passed:
                reflections.append("")  # Placeholder for successful trials
                continue

            reflection = self.chain.invoke({
                "instruction": traj.instruction,
                "answer": traj.answer,
                "critique": eval_res.critique
            })
            reflections.append(reflection.strip())
        return reflections


# --- Main Agent Orchestrator ---

class ReflexionAgent:
    """
    The main agent that orchestrates the entire Reflexion process.
    """
    def __init__(
        self,
        actor: Actor,
        evaluator: BaseEvaluator,
        self_reflector: BaseSelfReflector,
        long_term_memory_retriever: VectorStoreRetriever,
        max_iterations: int = 5
    ):
        """
        Initializes the Reflexion Agent.
        
        Args:
            actor: The actor component.
            evaluator: The evaluator component.
            self_reflector: The self-reflector component.
            long_term_memory_retriever: The retriever for long-term memory.
        """
        self.actor = actor
        self.evaluator = evaluator
        self.self_reflector = self_reflector
        self.long_term_memory = long_term_memory_retriever.vectorstore
        self.max_iterations = max_iterations

    def run(self, instructions: List[str], max_trials: Optional[int] = None) -> List[List[Trial]]:
        """
        Executes the Reflexion loop for a batch of instructions.
        
        Args:
            instructions: The list of instructions to be executed.
            max_trials: The maximum number of attempts per instruction.

        Returns:
            A list of lists of all trials, one list per instruction.
        """
        if max_trials is None:
            max_trials = self.max_iterations

        num_instructions = len(instructions)
        short_term_memories = [[] for _ in range(num_instructions)]
        trials: List[List[Trial]] = [[] for _ in range(num_instructions)]
        active_indices = list(range(num_instructions))

        for t in range(max_trials):
            if not active_indices:
                break  # All instructions have succeeded

            print(f"--- Trial {t+1}/{max_trials} | Active Instructions: {len(active_indices)}/{num_instructions} ---")

            # 1. Gather active instructions and memories
            active_instructions = [instructions[i] for i in active_indices]
            active_memories = [short_term_memories[i] for i in active_indices]

            # 2. Actor step for the active batch
            trajectories = self.actor.step(active_instructions, active_memories, active_indices)

            # 3. Evaluate the trajectories
            evaluations = self.evaluator.evaluate(trajectories)

            # 4. Reflect on failures
            reflections = self.self_reflector.reflect(trajectories, evaluations)

            # 5. Process results and update states for the next iteration
            newly_passed_indices = set()
            reflections_for_ltm = []
            
            for i, active_idx in enumerate(active_indices):
                trial = Trial(trajectory=trajectories[i], evaluation=evaluations[i])
                trials[active_idx].append(trial)
                
                if evaluations[i].passed:
                    print(f"  Instruction {active_idx}: PASSED")
                    newly_passed_indices.add(active_idx)
                else:
                    reflection = reflections[i]
                    trial.reflection = reflection
                    short_term_memories[active_idx].append(reflection)
                    reflections_for_ltm.append(Document(page_content=reflection))
                    print(f"  Instruction {active_idx}: FAILED. Critique: {evaluations[i].critique}")

            # Add all reflections from this batch to long-term memory
            if reflections_for_ltm:
                self.long_term_memory.add_documents(reflections_for_ltm)

            # Update the list of active indices for the next trial
            active_indices = [i for i in active_indices if i not in newly_passed_indices]
        
        return trials


def get_model_by_name(name: str) -> BaseLanguageModel:
    """Utility function to get a LangChain LLM by name.
    Currently supports 'openai-gpt-3.5-turbo' and 'openai-gpt-4' models.
    """
    if name.startswith("openai-"):
        model_name = name[len("openai-"):]
        return ChatOpenAI(name=model_name, temperature=0)
    else:
        raise ValueError(f"Unsupported model name: {name}")

def build_agent(actor_vlm_callable: Callable[[List[str], List[int]], List[str]],
          evaluator_llm: Union[BaseLanguageModel, str],
          reflector_llm: Union[BaseLanguageModel, str],
          max_iterations: int = 5,
          vector_store_path: Optional[str] = None) -> ReflexionAgent:
    """Builds a ReflexionAgent instance with the given components.
    """
    # Resolve string model names to LLM instances if necessary
    if isinstance(evaluator_llm, str):
        evaluator_llm = get_model_by_name(evaluator_llm)
    if isinstance(reflector_llm, str):
        reflector_llm = get_model_by_name(reflector_llm)
    # Setup embeddings for vector store
    embeddings = OpenAIEmbeddings()
    # Setup long-term memory vector store
    if vector_store_path:
        long_term_memory = FAISS.load_local(vector_store_path, embeddings)
    else:
        long_term_memory = FAISS.from_documents([], embeddings)
    # Create retriever
    memory_retriever = long_term_memory.as_retriever(search_kwargs={"k": 5})
    # Initialize components
    actor = Actor(actor_vlm_callable, memory_retriever)
    # Initialize evaluator and self-reflector
    evaluator = LLMEvaluator(evaluator_llm)
    self_reflector = LLMSelfReflector(reflector_llm)
    # Build the agent
    agent = ReflexionAgent(actor, evaluator, self_reflector, memory_retriever, max_iterations=max_iterations)
    return agent
