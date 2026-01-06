import asyncio
import os
import ssl
from typing import Any, Dict, List

import certifi
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
#croma vetor store
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
#pinecone vetor store
from langchain_pinecone import Pinecone 

#Crawling is the way to navigate through web pages and collect data going to a page and following links to other pages.
#Extraction is the process of pulling out specific pieces of information from the crawled web pages.
#Mapping is the process of organizing and structuring the extracted data into a usable format.
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap



from logger import (Colors,log_error, log_header, log_info, log_success,
                    log_warning)


load_dotenv()

# configure SSL context to use certifi's certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()

#chunk size to limit the number of chunks to be processed at once
#chuch_size=50 means that the embedding model will process 50 chunks of text at a time.
#retry_min_seconds=10 means that if the embedding model encounters an error while processing a chunk, it will wait for 10 seconds before retrying.
embeddings=OpenAIEmbeddings(
    model="text-embedding-3-small", show_progress_bar=False, chunk_size=50, retry_min_seconds=10
)


vectorestore = Pinecone(index_name="langchain-docs-2025", embedding=embeddings)
# vectorestore=Chroma(persist_directory="chroma_db", embedding_function=embeddings)
tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()


async def index_documents_async(documents: List[Document], batch_size: int = 50):
    """Asynchronously index documents in batches."""
    log_header("VECTOR STORAGE PHASE")
    log_info(
        f" Vector Store: Indexing {len(documents)} documents into the vector store in batches of {batch_size}",
        Colors.DARKCYAN,
    )

    #create batches of documents
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]
    
    log_info(f" Vector Store: Created {len(batches)} batches for indexing")
    
    #Process all batches concurrently
    async def add_batch(batch: List[Document], batch_num: int):
        try:
            # Run synchronous add_documents in executor to avoid blocking
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, vectorestore.add_documents, batch)
            log_success(f" Vector Store: Successfully indexed batch {batch_num}/{len(batches)} with {len(batch)} documents")
        except Exception as e:
            log_error(f" Vector Store: Error indexing batch {batch_num}: {str(e)}")
            return False
        return True
    
    #Process batches concurrently
    tasks = [
        add_batch(batch, i + 1) for i, batch in enumerate(batches)
    ]
    #list of booleans indicating success or failure of each batch
    results = await asyncio.gather(*tasks, return_exceptions=True)

    #Count successful batches
    successful = sum(1 for result in results if result is True)
    
    if successful == len(batches):
        log_success(f" Vector Store: Successfully indexed all {len(documents)} documents")
    else:
        log_warning(f" Vector Store: Indexed {successful} out of {len(batches)} batches successfully")
        
        

async def main():
    """Main async function to run the ingestion process."""
    log_header("DOCUMENTATION INGESTION PIPELINE")
    
    log_info(
        "** Tabvily Crawl: Starting to Crawl documentation from https://python.langchain.com", Colors.PURPLE
    )
    
    # STEP 1: CRAWL DOCUMENTATION
    res = tavily_crawl.invoke({
        "url": "https://python.langchain.com",
        "max_depth": 5, #how far to go from the starting page
        #"max_breadth": 20, #how many links to follow from each page
        #"max_pages": 1000, #total number of pages to crawl
        "extract_depth": "advanced", #level of detail to extract from each page, retrieves more content with higher success but heavier on resources
        "instructions": "definition of deep agent in LangChain documentation", #specific info to look for
    })

    # Check if there's an error in the response
    if "error" in res:
        log_error(f"** Tavily Crawl Error: {res['error']}")
        log_warning("** Please set TAVILY_API_KEY in your .env file")
        return

    # The response from TavilyCrawl is a list of documents, not a dict with "results" key
    # Filter out results with missing or empty raw_content
    all_docs = []
    skipped = 0

    for result in res["results"]:
        raw_content = result.get('raw_content')
        if raw_content and raw_content.strip():
            all_docs.append(Document(
                page_content=raw_content,
                metadata={"source": result.get('url', 'unknown')}
            ))
        else:
            skipped += 1

    log_success(f"** Tavily Crawl: Successfully processed {len(all_docs)} documents")
    if skipped > 0:
        log_warning(f"** Tavily Crawl: Skipped {skipped} results with missing/empty content")

    # Debug: Inspect all_docs content
   #  import pdb; pdb.set_trace()

    # STEP 2: SPLIT DOCUMENTS INTO CHUNKS
    log_header("SPLITTING DOCUMENTS INTO CHUNKS")
    log_info(
        f" Text Splitter: Splitting {len(all_docs)} documents into smaller chunks", Colors.YELLOW,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    )
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(f" Text Splitter: Created {len(splitted_docs)} chunks from {len(all_docs)} documents")
    #there are many stratefues to chunk text, this one uses recursive character splitting, but there are others like sentence or word splitting, semnatic chunking, etc.
    #RAG may be seen as obsolete due to the increasing windows size of LLMs, but it's evolving to handle larger contexts and improve efficiency, especially for real-time data and cost reduction. It handles up-to-date info and specific domains better than traditional methods.
    
    #Process documents asynchronously
    await index_documents_async(splitted_docs, batch_size=50)
    
    log_header("PIPELINE COMPLETED")
    log_success("Documentation ingestion pipeline completed successfully!")
    log_info("Summary:", Colors.BOLD)
    #log_info(f" -URLs mapped: {len(site_map['results'])}")
    log_info(f" -Documents extracted: {len(all_docs)}")
    log_info(f" -Chunks create: {len(splitted_docs)}")


    
if __name__ == "__main__":
    asyncio.run(main())    
