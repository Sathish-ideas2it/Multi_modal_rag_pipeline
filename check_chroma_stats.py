#!/usr/bin/env python3
"""
Script to check ChromaDB collection statistics and unique file names.
"""

import os
import sys
from collections import Counter
from typing import List, Dict, Any

# Add the current directory to Python path
sys.path.append(os.path.dirname(__file__))

from config import load_config_from_yaml
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

def get_chroma_stats():
    """Get ChromaDB collection statistics and unique file names."""
    
    # Configuration
    config_path = "config.yaml"
    
    print("🔍 Checking ChromaDB collection statistics...")
    
    # Check if config exists
    if not os.path.exists(config_path):
        print(f"❌ Config file not found: {config_path}")
        return
    
    # Load configuration
    try:
        config = load_config_from_yaml(config_path)
        print("✅ Configuration loaded successfully")
    except Exception as e:
        print(f"❌ Error loading configuration: {e}")
        return
    
    # Check if ChromaDB directory exists
    db_dir = config.chroma.persist_directory
    collection_name = config.chroma.collection_name
    
    if not os.path.exists(db_dir):
        print(f"❌ ChromaDB directory not found: {db_dir}")
        return
    
    print(f"📁 ChromaDB Directory: {db_dir}")
    print(f"📚 Collection Name: {collection_name}")
    
    try:
        # Create embeddings client
        embeddings = OpenAIEmbeddings(
            model=config.chroma.embedding_model,
            openai_api_key=config.llm.api_key
        )
        
        # Connect to ChromaDB
        vectorstore = Chroma(
            persist_directory=db_dir,
            collection_name=collection_name,
            embedding_function=embeddings
        )
        
        # Get collection
        collection = vectorstore._collection
        
        # Get total document count
        total_docs = collection.count()
        print(f"\n📊 Total Documents: {total_docs}")
        
        if total_docs > 0:
            # Get all documents to analyze file names
            results = collection.get()
            
            # Extract file names from metadata
            file_names = []
            for metadata in results['metadatas']:
                if metadata and 'filename' in metadata:
                    file_names.append(metadata['filename'])
                elif metadata and 'source' in metadata:
                    # Extract filename from source path
                    source = metadata['source']
                    filename = os.path.basename(source)
                    file_names.append(filename)
            
            # Count unique files
            file_counter = Counter(file_names)
            unique_files = len(file_counter)
            
            print(f"📄 Unique Files: {unique_files}")
            
            # Show file breakdown
            print(f"\n📋 File Breakdown:")
            for filename, count in file_counter.most_common():
                print(f"   • {filename}: {count} documents")
            
            # Show some sample metadata
            print(f"\n🔍 Sample Document Metadata:")
            if results['metadatas'] and len(results['metadatas']) > 0:
                sample_metadata = results['metadatas'][0]
                for key, value in sample_metadata.items():
                    if isinstance(value, str) and len(value) > 100:
                        print(f"   • {key}: {value[:100]}...")
                    else:
                        print(f"   • {key}: {value}")
        
        else:
            print("📭 Collection is empty")
            
    except Exception as e:
        print(f"❌ Error accessing ChromaDB: {e}")

if __name__ == "__main__":
    get_chroma_stats()
