import os
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import json
import time
from datetime import datetime
import re
from pypdf import PdfReader

# Configuration
XML_NAMESPACE = {'atom': 'http://www.w3.org/2005/Atom', 'arxiv': 'http://arxiv.org/schemas/atom'}
CORPUS_FILE = 'corpus.json'
PDF_DIR = 'data/pdfs'

def clean_text(text):
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_arxiv_id(url):
    # Extracts ID from URL, e.g. "http://arxiv.org/abs/2406.11200v1" -> "2406.11200"
    match = re.search(r'/abs/([^v/]+)(v\d+)?$', url)
    if match:
        return match.group(1)
    # Try alternative matching
    match = re.search(r'/pdf/([^v/]+)(v\d+)?(\.pdf)?$', url)
    if match:
        return match.group(1)
    return url

def fetch_arxiv_metadata(queries, categories, max_results=1000):
    """
    Fetches paper metadata from arXiv API based on queries and categories.
    """
    print("Fetching metadata from arXiv API...")
    base_url = "http://export.arxiv.org/api/query?"
    
    # Construct search query
    # E.g. (cat:cs.CL OR cat:cs.AI OR cat:cs.LG) AND (ti:"LLM agent" OR abs:"LLM agent" ...)
    cat_query = " OR ".join([f"cat:{cat}" for cat in categories])
    
    term_queries = []
    for q in queries:
        term_queries.append(f'ti:"{q}"')
        term_queries.append(f'abs:"{q}"')
    
    terms_query = " OR ".join(term_queries)
    search_query = f"({cat_query}) AND ({terms_query})"
    
    params = {
        'search_query': search_query,
        'start': 0,
        'max_results': max_results,
        'sortBy': 'submittedDate',
        'sortOrder': 'descending'
    }
    
    url = base_url + urllib.parse.urlencode(params)
    print(f"Querying URL: {url}")
    
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'AIMS-DTU-Research-Agent/1.0'})
        with urllib.request.urlopen(req) as response:
            xml_data = response.read()
    except Exception as e:
        print(f"Error fetching data from arXiv: {e}")
        return []
        
    # Parse XML
    root = ET.fromstring(xml_data)
    papers = []
    
    for entry in root.findall('atom:entry', XML_NAMESPACE):
        # Extract title
        title_elem = entry.find('atom:title', XML_NAMESPACE)
        title = clean_text(title_elem.text) if title_elem is not None else ""
        
        # Extract ID
        id_elem = entry.find('atom:id', XML_NAMESPACE)
        id_url = id_elem.text if id_elem is not None else ""
        paper_id = extract_arxiv_id(id_url)
        
        # Extract abstract
        summary_elem = entry.find('atom:summary', XML_NAMESPACE)
        abstract = clean_text(summary_elem.text) if summary_elem is not None else ""
        
        # Extract published date
        published_elem = entry.find('atom:published', XML_NAMESPACE)
        published_str = published_elem.text if published_elem is not None else ""
        
        # Parse published date
        # Format: 2024-06-18T18:00:00Z
        published_date = None
        if published_str:
            try:
                published_date = datetime.strptime(published_str[:10], "%Y-%m-%d")
            except ValueError:
                pass
        
        # Extract authors
        authors = []
        for author in entry.findall('atom:author', XML_NAMESPACE):
            name_elem = author.find('atom:name', XML_NAMESPACE)
            if name_elem is not None:
                authors.append(name_elem.text.strip())
                
        # Extract categories
        primary_cat_elem = entry.find('arxiv:primary_category', XML_NAMESPACE)
        primary_cat = primary_cat_elem.attrib.get('term', '') if primary_cat_elem is not None else ""
        
        papers.append({
            'id': paper_id,
            'title': title,
            'abstract': abstract,
            'authors': authors,
            'primary_category': primary_cat,
            'published': published_str,
            'published_date': published_date,
            'pdf_url': f"https://arxiv.org/pdf/{paper_id}.pdf"
        })
        
    print(f"Found {len(papers)} papers from API.")
    return papers

def filter_papers(papers, start_date, end_date):
    """
    Filters papers by date range (Jan 2024 to Apr 2026).
    """
    filtered = []
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    
    for paper in papers:
        p_date = paper.get('published_date')
        if p_date and start_dt <= p_date <= end_dt:
            filtered.append(paper)
            
    print(f"Filtered to {len(filtered)} papers in range [{start_date} to {end_date}].")
    return filtered

def download_and_parse_pdf(paper_id, pdf_url):
    """
    Downloads PDF file and parses its text content using pypdf.
    """
    os.makedirs(PDF_DIR, exist_ok=True)
    pdf_path = os.path.join(PDF_DIR, f"{paper_id}.pdf")
    
    # Download PDF if not already present
    if not os.path.exists(pdf_path):
        try:
            print(f"Downloading PDF for {paper_id}...")
            urllib.request.urlretrieve(pdf_url, pdf_path)
            # Sleep to respect arXiv rate limits
            time.sleep(1.0)
        except Exception as e:
            print(f"Failed to download PDF for {paper_id}: {e}")
            return ""
            
    # Parse PDF using pypdf
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        print(f"Error parsing PDF for {paper_id}: {e}")
        return ""

def run_scraper(limit_pdfs=30):
    """
    Runs the scraper pipeline.
    limit_pdfs: maximum number of PDFs to fully download and parse (for testing and efficiency).
    The rest will rely on their metadata & abstract.
    """
    queries = [
        "LLM agent", "agentic RAG", "tool use", "agent memory", 
        "agent benchmark", "computer-use agent", "deep research agent", "multi-agent system"
    ]
    categories = ["cs.CL", "cs.AI", "cs.LG"]
    
    # Query arXiv
    raw_papers = fetch_arxiv_metadata(queries, categories, max_results=1000)
    
    # Filter by date range: Jan 2024 through Apr 2026
    filtered_papers = filter_papers(raw_papers, "2024-01-01", "2026-04-30")
    
    # Let's sort filtered papers by date (descending)
    filtered_papers.sort(key=lambda x: x.get('published_date') or datetime.min, reverse=True)
    
    # Process papers
    corpus = []
    for idx, paper in enumerate(filtered_papers):
        # Convert date to string for JSON serialization
        if 'published_date' in paper:
            del paper['published_date']
            
        paper_id = paper['id']
        pdf_url = paper['pdf_url']
        
        full_text = ""
        # Only download full PDF text for top papers up to the limit
        if idx < limit_pdfs:
            print(f"[{idx+1}/{limit_pdfs}] Processing full text for {paper_id}")
            full_text = download_and_parse_pdf(paper_id, pdf_url)
        
        # If full text extraction failed or was skipped, use the abstract as text content
        paper['full_text'] = full_text if full_text else paper['abstract']
        paper['has_full_text'] = bool(full_text)
        corpus.append(paper)
        
    # Write to file
    with open(CORPUS_FILE, 'w', encoding='utf-8') as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)
        
    print(f"Scraped and saved {len(corpus)} papers to {CORPUS_FILE}.")
    return corpus

if __name__ == "__main__":
    run_scraper(limit_pdfs=10) # Default limit to 10 for testing
