#!/usr/bin/env python3
"""
Script to append JSON documents to existing ChromaDB collection.
"""

import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add the current directory to Python path
sys.path.append(os.path.dirname(__file__))

from config import load_config_from_yaml
from main import process_chroma_ingestion

def load_json_documents(json_path: str) -> List[Dict[str, Any]]:
    """
    Load documents from JSON file.
    
    Args:
        json_path: Path to the JSON file
        
    Returns:
        List of document dictionaries
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        print(f"✅ Loaded {len(documents)} documents from {json_path}")
        return documents
        
    except FileNotFoundError:
        print(f"❌ JSON file not found: {json_path}")
        return []
    except json.JSONDecodeError as e:
        print(f"❌ Invalid JSON format: {e}")
        return []
    except Exception as e:
        print(f"❌ Error loading JSON file: {e}")
        return []

def main():
    """Main function to append JSON documents to ChromaDB."""
    
    # Configuration
    config_path = "config.yaml"
    json_path = "outputs/chunked_texts_latest.json"
    
    print("🔄 Starting JSON to ChromaDB append process...")
    
    # Check if files exist
    if not os.path.exists(config_path):
        print(f"❌ Config file not found: {config_path}")
        return
    
    if not os.path.exists(json_path):
        print(f"❌ JSON file not found: {json_path}")
        return
    
    # Load configuration
    try:
        config = load_config_from_yaml(config_path)
        print("✅ Configuration loaded successfully")
    except Exception as e:
        print(f"❌ Error loading configuration: {e}")
        return
    
    # Load documents from JSON
    documents = load_json_documents(json_path)
    if not documents:
        print("❌ No documents to process")
        return
    
    # Check document format
    print("\n📋 Document format check:")
    if documents and len(documents) > 0:
        first_doc = documents[0]
        if 'page_content' in first_doc and 'metadata' in first_doc:
            print("✅ Documents are in correct LangChain format")
            print(f"   - page_content: {len(first_doc['page_content'])} characters")
            print(f"   - metadata keys: {list(first_doc['metadata'].keys())}")
        else:
            print("❌ Documents are not in correct LangChain format")
            print(f"   - Available keys: {list(first_doc.keys())}")
            return
    
    # Process ChromaDB ingestion
    print(f"\n🚀 Processing {len(documents)} documents for ChromaDB ingestion...")
    try:
        process_chroma_ingestion(documents, config)
        print("✅ Successfully appended documents to ChromaDB!")
        
        # Show final stats
        from embeddings import get_collection_stats
        stats = get_collection_stats(config)
        print(f"\n📊 Final ChromaDB collection stats: {stats}")
        
    except Exception as e:
        print(f"❌ Error during ChromaDB ingestion: {e}")
        return

if __name__ == "__main__":
    main()
