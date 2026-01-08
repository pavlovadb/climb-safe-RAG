import re
import os
from typing import List, Dict, Any

def chunk_climbing_accident_report(file_path: str) -> List[Dict[str, Any]]:
    """
    Chunk the North America climbing accident report by individual accident reports.

    Returns a list of chunks with metadata:
    - content_type: "accident_report"
    - location: US state, Canadian province, or Mexico
    - incident_type: extracted from bold heading
    - word_count: number of words in the chunk
    - document_source: filename of the source document
    - content: the actual text content
    """

    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    document_source = os.path.basename(file_path)
    chunks = []

    # Split by location headers (#### STATE/PROVINCE/COUNTRY)
    location_sections = re.split(r'^#### (.+)$', content, flags=re.MULTILINE)

    # Process each location section
    for i in range(1, len(location_sections), 2):
        if i + 1 < len(location_sections):
            location = location_sections[i].strip()
            location_content = location_sections[i + 1].strip()

            if location_content:
                # Find all accident reports in this location
                # Look for pattern: **INCIDENT_TYPE** | Additional_Info followed by _Location_
                accident_pattern = r'\*\*([^*]+?)\*\*(?:\s*\|\s*[^\n]*)?(?:\n_[^_]*_)?'

                # Split by the accident pattern while preserving the matches
                parts = re.split(accident_pattern, location_content)

                # Process each accident report (parts come in groups of: text_before, incident_type, content_after)
                for j in range(1, len(parts), 2):
                    if j + 1 < len(parts):
                        incident_type = parts[j].strip()
                        report_content = parts[j + 1].strip()

                        # Remove the italicized location line from the beginning if present
                        report_content = re.sub(r'^_[^_]*_\s*', '', report_content)

                        if report_content and len(report_content.split()) > 50:  # Skip very short sections
                            chunk = create_accident_chunk(
                                content=report_content,
                                location=clean_location_name(location),
                                incident_type=incident_type,
                                document_source=document_source
                            )
                            chunks.append(chunk)

    # Split any chunks that are too large for embedding
    final_chunks = []
    for chunk in chunks:
        final_chunks.extend(split_large_chunk(chunk, max_words=2500))

    return final_chunks

def create_accident_chunk(content: str, location: str, incident_type: str, document_source: str) -> Dict[str, Any]:
    """Create an accident report chunk dictionary with metadata."""
    return {
        "location": location,
        "incident_type": incident_type,
        "word_count": len(content.split()),
        "content": content,
        "content_type": "accident_report",
        "document_source": document_source
    }

def clean_location_name(location: str) -> str:
    """Clean location name by removing special characters."""
    return re.sub(r'[*]', '', location).strip().lower()

def split_large_chunk(chunk: Dict[str, Any], max_words: int = 2500) -> List[Dict[str, Any]]:
    """
    Split a chunk into smaller chunks if it exceeds max_words.

    Args:
        chunk: The chunk to potentially split
        max_words: Maximum words per chunk (default 2500 to stay under 8k token limit)

    Returns:
        List of chunks (original chunk if small enough, or multiple smaller chunks)
    """
    if chunk['word_count'] <= max_words:
        return [chunk]

    # Split content into smaller pieces
    words = chunk['content'].split()
    sub_chunks = []

    for i in range(0, len(words), max_words):
        sub_content = ' '.join(words[i:i + max_words])

        # Create new chunk with same metadata but updated content
        sub_chunk = chunk.copy()
        sub_chunk['content'] = sub_content
        sub_chunk['word_count'] = len(sub_content.split())

        # Add chunk index to differentiate sub-chunks
        chunk_part = i // max_words + 1
        total_parts = (len(words) + max_words - 1) // max_words
        sub_chunk['chunk_part'] = f"{chunk_part}/{total_parts}"

        sub_chunks.append(sub_chunk)

    return sub_chunks

if __name__ == "__main__":
    # Test the chunking
    file_path = "climbing_report_2024.md"
    chunks = chunk_climbing_accident_report(file_path)

    print(f"Total chunks: {len(chunks)}")
    for i, chunk in enumerate(chunks[:5]):  # Show first 5 chunks
        print(f"\nChunk {i+1}:")
        print(f"  Content type: {chunk['content_type']}")
        print(f"  Location: {chunk['location']}")
        print(f"  Incident type: {chunk['incident_type']}")
        print(f"  Word count: {chunk['word_count']}")
        print(f"  Content preview: {chunk['content'][:100]}...")

    for chunk in chunks:
        estimated_token_size = chunk["word_count"] * 1.3
        
        if estimated_token_size > 8000:
            print(chunk["content_type"], chunk["word_count"])