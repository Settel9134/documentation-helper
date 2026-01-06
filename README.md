# LangChain Documentation Helper

Un'applicazione web interattiva basata su Streamlit che utilizza RAG (Retrieval-Augmented Generation) per rispondere a domande sulla documentazione di LangChain.

## Caratteristiche

- **Interfaccia Chat Intuitiva**: Interfaccia utente pulita e moderna costruita con Streamlit
- **RAG Pipeline**: Utilizza retrieval semantico da un vector store per fornire risposte accurate
- **Citazione delle Fonti**: Ogni risposta include automaticamente le fonti dalla documentazione
- **Ingestion Asincrona**: Pipeline efficiente per crawling e indicizzazione della documentazione
- **Agent-based Architecture**: Utilizza LangChain agents per orchestrare il processo di retrieval e generazione

## Architettura

Il progetto è composto da tre componenti principali:

1. **Frontend (main.py)**: Interfaccia Streamlit per l'interazione con l'utente
2. **Backend (backend/core.py)**: Logica RAG con agent e retrieval tool
3. **Ingestion Pipeline (ingestion.py)**: Crawling e indicizzazione della documentazione usando Tavily

## Requisiti

- Python 3.11+
- OpenAI API Key
- Pinecone API Key (o Chroma per vector store locale)
- Tavily API Key (per crawling della documentazione)

## Installazione

1. Clona il repository:
```bash
git clone <repository-url>
cd documentation-helper
```

2. Installa le dipendenze con pipenv:
```bash
pipenv install
```

3. Crea un file `.env` nella root del progetto con le tue API keys:
```env
OPENAI_API_KEY=your_openai_api_key
PINECONE_API_KEY=your_pinecone_api_key
TAVILY_API_KEY=your_tavily_api_key
```

## Utilizzo

### 1. Ingestion della Documentazione

Prima di utilizzare l'applicazione, devi eseguire la pipeline di ingestion per crawlare e indicizzare la documentazione di LangChain:

```bash
pipenv run python ingestion.py
```

Questo processo:
- Utilizza Tavily Crawl per navigare la documentazione di LangChain
- Divide i documenti in chunks ottimizzati
- Indicizza i chunks nel vector store (Pinecone o Chroma)

### 2. Avvia l'Applicazione

Dopo aver completato l'ingestion, avvia l'applicazione Streamlit:

```bash
pipenv run streamlit run main.py
```

L'applicazione sarà disponibile su `http://localhost:8501`

### 3. Interagisci con l'Assistente

- Digita le tue domande su LangChain nella chat
- L'assistente recupererà i documenti rilevanti e genererà una risposta
- Espandi la sezione "Sources" per vedere i link alla documentazione utilizzata

## Struttura del Progetto

```
documentation-helper/
├── main.py                 # Frontend Streamlit
├── ingestion.py           # Pipeline di crawling e indicizzazione
├── logger.py              # Utility per logging colorato
├── backend/
│   ├── __init__.py
│   └── core.py           # Logica RAG e agent
├── Pipfile               # Dipendenze Python
├── Pipfile.lock
├── .env                  # Variabili d'ambiente (non committato)
├── .gitignore
└── README.md
```

## Tecnologie Utilizzate

- **LangChain**: Framework per costruire applicazioni LLM
- **Streamlit**: Framework per web app Python
- **OpenAI GPT**: Modello di linguaggio per generazione risposte
- **Pinecone**: Vector database per semantic search
- **Tavily**: Tool per web crawling e extraction
- **OpenAI Embeddings**: text-embedding-3-small per la generazione di embeddings

## Configurazione Vector Store

Il progetto supporta due opzioni per il vector store:

### Pinecone (default)
```python
vectorestore = Pinecone(index_name="langchain-docs-2025", embedding=embeddings)
```

### Chroma (locale)
```python
vectorestore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
```

Per cambiare vector store, modifica la configurazione in `ingestion.py` e `backend/core.py`.

## Note

- Il processo di ingestion può richiedere diversi minuti a seconda della quantità di documentazione
- I notebooks Jupyter inclusi (`Tavily Demo Tutorial.ipynb` e `Tavily Crawl Demo Tutorial.ipynb`) forniscono esempi di utilizzo delle API Tavily
- Il logger personalizzato fornisce output colorato per un migliore debugging

## Licenza

Vedi il file [LICENSE](LICENSE) per i dettagli.

## Contatti

Per domande o supporto, contatta: andreasetti9134@gmail.com
