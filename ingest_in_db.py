# import basics
import os
import json
from pathlib import Path
from dotenv import load_dotenv

# import langchain
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain.docstore.document import Document

# import supabase
from supabase.client import Client, create_client

# load environment variables
load_dotenv()  

# initiate supabase db
supabase_url = os.environ.get("SUPABASE_URL")
supabase_key = os.environ.get("SUPABASE_SERVICE_KEY")
supabase: Client = create_client(supabase_url, supabase_key)

# initiate embeddings model
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

def load_jsonl_documents(file_path):
    """Load documents from JSONL file"""
    documents = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            for line_num, line in enumerate(file, 1):
                try:
                    # Parse each line as JSON
                    data = json.loads(line.strip())
                    
                    # Create comprehensive content for better searchability
                    content_parts = []
                    
                    # Add instruction as a question
                    if data.get('instruction'):
                        content_parts.append(f"Question: {data['instruction']}")
                    
                    # Add input if it exists and is not empty
                    if data.get('input') and data['input'].strip():
                        content_parts.append(f"Context: {data['input']}")
                    
                    # Add output as the answer
                    if data.get('output'):
                        content_parts.append(f"Answer: {data['output']}")
                    
                    # Add system context for additional searchable content
                    if data.get('system'):
                        content_parts.append(f"System Context: {data['system']}")
                    
                    # Combine all parts
                    content = "\n\n".join(content_parts)
                    
                    # Create metadata
                    metadata = {
                        "source": str(file_path),
                        "line_number": line_num,
                        "type": "jsonl_qa_pair",
                        "instruction": data.get('instruction', ''),
                        "has_input": bool(data.get('input', '').strip()),
                        "system": data.get('system', '')[:100] + "..." if len(data.get('system', '')) > 100 else data.get('system', '')
                    }
                    
                    # Create Document object
                    doc = Document(
                        page_content=content,
                        metadata=metadata
                    )
                    documents.append(doc)
                    
                except json.JSONDecodeError as e:
                    print(f"Error parsing JSON at line {line_num} in {file_path}: {e}")
                    continue
                    
    except FileNotFoundError:
        print(f"JSONL file not found: {file_path}")
        return []
    except Exception as e:
        print(f"Error reading JSONL file {file_path}: {e}")
        return []
    
    print(f"Loaded {len(documents)} documents from {file_path}")
    return documents

def find_jsonl_files():
    """Find all JSONL files in current directory and documents folder"""
    jsonl_files = []
    
    # Check current directory
    current_dir = Path(".")
    jsonl_files.extend(current_dir.glob("*.jsonl"))
    
    # Check documents directory
    documents_dir = Path("documents")
    if documents_dir.exists():
        jsonl_files.extend(documents_dir.glob("*.jsonl"))
    
    return jsonl_files

# Load PDF docs from folder 'documents'
print("Loading PDF documents...")
pdf_loader = PyPDFDirectoryLoader("documents")
pdf_documents = pdf_loader.load()
print(f"Loaded {len(pdf_documents)} PDF pages")

# Load JSONL documents
print("Loading JSONL documents...")
jsonl_files = find_jsonl_files()
jsonl_documents = []

for jsonl_file in jsonl_files:
    docs = load_jsonl_documents(jsonl_file)
    jsonl_documents.extend(docs)

print(f"Loaded {len(jsonl_documents)} JSONL entries")

# Combine all documents
all_documents = pdf_documents + jsonl_documents
print(f"Total documents to process: {len(all_documents)}")

# Split PDF documents (JSONL documents are already in good chunks)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

# Only split PDF documents, keep JSONL documents as they are
pdf_chunks = []
if pdf_documents:
    pdf_chunks = text_splitter.split_documents(pdf_documents)
    print(f"Created {len(pdf_chunks)} PDF chunks")

# Combine PDF chunks with JSONL documents
final_documents = pdf_chunks + jsonl_documents
print(f"Total document chunks to store: {len(final_documents)}")

# Store chunks in vector store
if final_documents:
    print("Storing documents in vector database...")
    try:
        vector_store = SupabaseVectorStore.from_documents(
            final_documents,
            embeddings,
            client=supabase,
            table_name="documents",
            query_name="match_documents",
            chunk_size=1000,
        )
        print("Successfully stored all documents in vector database!")
        
        # Print summary
        pdf_count = len(pdf_chunks)
        jsonl_count = len(jsonl_documents)
        print(f"\nStorage Summary:")
        print(f"- PDF chunks: {pdf_count}")
        print(f"- JSONL entries: {jsonl_count}")
        print(f"- Total stored: {len(final_documents)}")
        
    except Exception as e:
        print(f"Error storing documents in vector database: {e}")
else:
    print("No documents found to store.")