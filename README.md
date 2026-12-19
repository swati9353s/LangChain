# LangChain Learning Repository

<p align="center">
  <img src="image/image.jpg" width="600"/>
</p>

This repository contains my notes and code for learning LangChain.
Below is a GitHub-ready `README.md` based on the uploaded **Generative AI with LangChain – Contents** PDF. It follows the four main sections and the 19-chapter learning structure.&#x20;

0_Contents.pdf



# Generative AI with LangChain

A structured learning and revision repository covering **Generative AI, LangChain, LLM application development, Retrieval-Augmented Generation (RAG), Tools, and AI Agents**.

This repository contains topic-wise notes, Python code examples, practical implementations, and important concepts for understanding how to build LLM-powered applications using LangChain.

## 📚 Learning Roadmap

The repository is organized into four major sections:

1. **Foundations**
2. **Core Components**
3. **Retrieval-Augmented Generation (RAG)**
4. **Tools and Agents**

---

## 1. Foundations

Understand Generative AI, foundation models, LLMs, and the role of LangChain in building AI applications.

- Generative AI landscape
- Foundation Models and Large Language Models (LLMs)
- Traditional Machine Learning vs. Foundation Models
- Large Multimodal Models (LMMs)
- Builder vs. User perspective of Generative AI
- Prompt Engineering
- Retrieval-Augmented Generation (RAG)
- AI Agents
- Vector Databases
- Open-source vs. Closed-source LLMs
- Techniques to improve LLM responses:
  - Prompt Engineering
  - RAG
  - Fine-tuning
- Introduction to LangChain
- Why LangChain is needed
- LangChain architecture and core components
- Keyword Search vs. Semantic Search
- Embeddings and Vector Search
- LangChain use cases and ecosystem

## 2. Core Components

Learn the building blocks used to create LLM applications and compose reusable AI workflows.

### 2.1 LangChain Models

- Language Models (LLMs)
- Chat Models
- Embedding Models
- Open-source and Closed-source Models
- API-based and Local Model Integration
- Hugging Face Model Integration

### 2.2 Prompts

- Prompt Templates
- Chat Prompt Templates
- Dynamic Prompts
- Role-based Prompts
- Few-shot Prompting
- Static vs. Dynamic Prompts
- Multimodal Prompts

### 2.3 Structured Output

- Structured vs. Unstructured Output
- Native Structured Output
- JSON Schema
- TypedDict
- Pydantic
- `with_structured_output()`
- Function Calling vs. Structured Output
- Output Validation

### 2.4 Output Parsers

- Introduction to Output Parsers
- StrOutputParser
- JsonOutputParser
- PydanticOutputParser
- Parsing and Validating LLM Responses

### 2.5 Chains

- Introduction to Chains
- Sequential Chains
- Parallel Chains
- Conditional Chains
- Chain Composition
- Building Reusable LLM Pipelines

### 2.6 Runnables and LCEL

- Runnable Interface
- RunnableSequence
- RunnableParallel
- RunnablePassthrough
- RunnableLambda
- RunnableBranch
- Runnable Configuration
- LangChain Expression Language (LCEL)
- Pipeline Composition and Execution

## 3. Retrieval-Augmented Generation (RAG)

Learn how to connect LLMs with external knowledge sources and build document-based question-answering applications.

### 3.1 Document Loaders

- Introduction to Document Loaders
- Loading Documents
- PDF and Text Document Loading
- Document Objects and Metadata
- Multiple Document Sources

### 3.2 Text Splitters

- Why Text Splitting Is Required
- Character Text Splitter
- Recursive Character Text Splitter
- Chunk Size and Chunk Overlap
- Document Chunking Strategies

### 3.3 Embeddings and Vector Stores

- Introduction to Embeddings
- Text-to-Vector Conversion
- Embedding Models
- Vector Database Concepts
- Storing and Searching Embeddings
- Similarity Search

### 3.4 Retrievers

- Introduction to Retrievers
- Vector Store Retrievers
- Similarity Search
- Maximum Marginal Relevance (MMR)
- Multi-Query Retrieval
- Contextual Compression
- Retriever Configuration and Optimization

### 3.5 Building RAG Applications

- RAG Architecture
- Document Ingestion
- Embedding Generation
- Vector Store Integration
- Retriever Creation
- Context Retrieval
- Prompt Augmentation
- LLM Response Generation
- Building an End-to-End RAG Pipeline
- RAG Evaluation and Optimization
- RAGAS Evaluation Metrics:
  - Faithfulness
  - Answer Relevance
  - Context Precision
  - Context Recall

## 4. Tools and Agents

Understand how LLMs can interact with external systems, execute actions, and complete multi-step tasks.

### 4.1 Tools in LangChain

- What Are Tools?
- Built-in Tools
- Custom Tools
- Creating Tools Using Decorators
- BaseTool
- Toolkits
- Tool Schemas and Arguments
- Integrating External APIs

### 4.2 Tool Calling

- What Is Tool Calling?
- Binding Tools to LLMs
- Tool Calling Workflow
- Tool Selection and Execution
- Tool Responses
- Handling Tool Calls and Results

### 4.3 AI Agents

- Introduction to AI Agents
- LLM + Tools = AI Agent
- Agent Architecture
- Agent Reasoning and Decision-Making
- Thought–Action–Observation Loop
- ReAct Agent Pattern
- Agent Execution Workflow
- Building an End-to-End AI Agent

---

## 🛠️ Technologies and Concepts

| Category             | Technologies / Concepts                 |
| -------------------- | --------------------------------------- |
| Language             | Python                                  |
| LLM Framework        | LangChain                               |
| LLM Providers        | OpenAI and other model providers        |
| Embeddings           | Embedding Models                        |
| Vector Databases     | FAISS and other vector stores           |
| Data Validation      | Pydantic, TypedDict                     |
| Retrieval            | Semantic Search, Similarity Search, MMR |
| Application Patterns | Chains, LCEL, RAG                       |
| Agent Development    | Tools, Tool Calling, AI Agents          |
| Evaluation           | RAGAS                                   |

## 🎯 Learning Objectives

By completing the topics in this repository, you should be able to:

- Understand the fundamentals of Generative AI and LLMs.
- Integrate different language and embedding models.
- Create reusable prompts and structured LLM outputs.
- Build composable workflows using Chains and LCEL.
- Load, split, embed, and retrieve information from documents.
- Implement end-to-end RAG applications.
- Evaluate and improve RAG pipelines.
- Create custom tools and integrate external APIs.
- Build AI agents capable of reasoning and executing tasks.

## 📖 How to Use This Repository

1. Follow the topics in the order presented in the learning roadmap.
2. Read the notes for each concept.
3. Practice the Python code examples.
4. Implement small applications using the concepts learned.
5. Revise the important concepts and interview questions.

## 👩‍💻 Intended Audience

- Aspiring Generative AI Engineers
- AI Engineers
- Python Developers
- Machine Learning Engineers
- Developers preparing for LangChain and Agentic AI interviews

---

**Goal:** Build a strong foundation in LangChain and understand how to develop practical LLM-powered applications, RAG systems, and AI agents.
