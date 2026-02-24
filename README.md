# Document Reasoning System
![Document Reasoning System Demo](images/demo_screenshot.png)
## Overview
In many institutions, retrieving specific decisions, policies, or articles from past meeting minutes is a highly manual and time-consuming process. Traditionally, this task falls to administrative staff who must read through hundreds of pages of archived PDF documents to find a single relevant clause. 

The Document Reasoning System is an AI-powered assistant designed to automate this exact workflow. Utilizing RAG architecture, it searches through official decision documents. Rather than simply returning raw search results, the system reasons over the retrieved context to formulate a coherent answer. It strictly grounds its responses in the loaded documents and provides exact page number citations for every claim, ensuring reliability for corporate or academic use cases.

## Tech Stack and Architecture Decisions
The project is built on a modular architecture to ensure clean code and maintainability. The LLM integration is provider-agnostic and can easily switch between cloud APIs (like OpenAI) and local inference.

* **LangGraph:** Chosen specifically over standard linear chains for its robust state management and graph-based workflow. It allows the agent to iteratively evaluate if it needs to call the retrieval tool multiple times before answering. Its modular structure makes it highly straightforward to customize the agent for specific projects by seamlessly adding new domain-specific tools or integrating multi-agent setups.
* **Qdrant:** Serves as the vector database for storing document chunks and performing similarity search.
* **Chainlit:** Provides a user interface that natively supports streaming responses and interactive chat sessions.
* **LangChain & LLMs:** Used for document parsing, text chunking, and orchestration. While compatible with OpenAI, the system was actively developed and tested using **LM Studio** as an optional local backend for hosting LLMs and embedding models (nomic-embed-text-v2-moe). This optional local setup ensures complete data privacy and offline inference capabilities.

## System Architecture
The core logic relies on a LangGraph StateGraph that manages the conversation state and tool execution.
1. A human user provides an input query via the Chainlit UI.
2. The LangGraph agent evaluates the current state to determine if it needs to fetch external context using the retriever_tool.
3. If required, the tool queries the Qdrant database to retrieve the most relevant document chunks based on vector similarity.
4. The LLM processes the retrieved context, reasons over the provided rules or decisions, and streams the final response back to the user, strictly citing the source document and page numbers.

## Local Setup and Installation

**1. Clone the repository**
~~~bash
git clone https://github.com/yourusername/Document-Reasoning-System.git
cd Document-Reasoning-System
~~~

**2. Create and activate a virtual environment**
~~~bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
~~~

**3. Install dependencies**
~~~bash
pip install -r requirements.txt
~~~

**4. Configure Environment Variables**
Create a .env file in the root directory. Configure your local or remote LLM and embedding models here. If using the optional LM Studio setup, ensure the local server is running:
~~~env
OPENAI_API_KEY=lm-studio
EMBEDDINGS_API_KEY=lm-studio
LLM_BASE_URL=http://127.0.0.1:1234/v1
QDRANT_URL=http://localhost:6333
COLLECTION_NAME=policy_documents
PDF_PATH=data/your_document.pdf
~~~

**5. Data Ingestion**
Place your target PDF document in the data/ folder and update the PDF_PATH in your .env file. Then, run the ingestion script to parse, chunk, and load the document embeddings into the vector database.
~~~bash
python ingest.py
~~~

**6. Run the Application**
Start the Chainlit server to interact with the agent.
~~~bash
chainlit run app.py -w
~~~