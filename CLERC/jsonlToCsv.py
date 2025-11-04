import json
import pandas as pd
import re
from dateutil.parser import parse as dateparse
import textwrap

def plausible_party(text):
    """Validate if extracted party name looks legitimate"""
    if not text or len(text) > 150 or len(text) < 2:
        return False
    # Should have at least some alpha characters
    if not re.search(r'[A-Za-z]', text):
        return False
    # Should not look like a judgment excerpt (long sentences with multiple periods)
    if len(text.split('.')) > 3 and len(text) > 50:
        return False
    # Should not be only numbers or special characters
    if re.match(r'^[\d\s\W]+$', text):
        return False
    return True

def plausible_date(val):
    """Validate if extracted date is reasonable"""
    if not val or len(val) > 20:
        return False
    try:
        dt = dateparse(val, fuzzy=True)
        if not (1950 <= dt.year <= 2030):
            return False
        return True
    except Exception:
        return False

def plausible_bench(text):
    """Validate if extracted bench information looks legitimate"""
    if not text or len(text) > 300:
        return False
    # Must contain judge-related keywords or multiple capitalized names
    if re.search(r'\b(?:justice|judge|coram|bench|hon(?:\'?ble)?)\b', text, re.I):
        return True
    # Or look like a list of judge names (multiple capitalized words)
    if len(re.findall(r'\b[A-Z][a-z]{2,}\b', text)) >= 2:
        return True
    return False

def plausible_act(text):
    """Validate if extracted act information looks legitimate"""
    if not text or len(text) > 200:
        return False
    # Should reference legal terms
    if re.search(r'\b(?:act|section|article|code|constitution|rule|regulation)\b', text, re.I):
        return True
    # Or contain section/article numbers
    if re.search(r'\b(?:section|article|rule)\s*\d+', text, re.I):
        return True
    return False

def clean_text_for_csv(text):
    """Clean text for CSV format - remove excessive whitespace, normalize line breaks"""
    if not text:
        return ""
    # Normalize whitespace and line breaks
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    # Limit extremely long text to prevent CSV issues
    if len(text) > 50000:  # Reasonable limit for CSV cells
        text = text[:50000] + "... [TRUNCATED]"
    return text

def extract_judgment_text(casebody):
    """Extract the main judgment text from casebody structure"""
    if not casebody:
        return ""
    
    try:
        # Navigate the nested structure: casebody -> data -> opinions -> text
        data = casebody.get('data', {})
        opinions = data.get('opinions', [])
        
        judgment_texts = []
        for opinion in opinions:
            if isinstance(opinion, dict) and 'text' in opinion:
                judgment_texts.append(opinion['text'])
        
        return '\n\n'.join(judgment_texts) if judgment_texts else ""
    except:
        return ""

def clean_metadata(record):
    """Clean and validate all metadata fields"""
    # Clean basic string fields
    for field in ['petitioner', 'respondent', 'date_of_judgment', 'bench', 'act', 'headnote']:
        record[field] = record.get(field, '').strip()
    
    # Validate and clean each field
    if not plausible_party(record['petitioner']):
        record['petitioner'] = ''
    if not plausible_party(record['respondent']):
        record['respondent'] = ''
    if not plausible_date(record['date_of_judgment']):
        record['date_of_judgment'] = ''
    if not plausible_bench(record['bench']):
        record['bench'] = ''
    if not plausible_act(record['act']):
        record['act'] = ''
    
    # Clean headnote (less strict validation)
    if len(record['headnote']) > 2000:
        record['headnote'] = record['headnote'][:2000] + "... [TRUNCATED]"
    
    # Process citations - convert list to semicolon-separated string
    citations = record.get('citations', [])
    if isinstance(citations, list):
        record['citations'] = '; '.join([str(c).strip() for c in citations if str(c).strip()])
    else:
        record['citations'] = str(citations) if citations else ''
    
    # Extract and clean judgment text from casebody
    casebody = record.get('casebody', {})
    judgment_text = extract_judgment_text(casebody)
    record['judgment_text'] = clean_text_for_csv(judgment_text)
    
    # Clean raw text
    raw_text = record.get('raw_text', '')
    record['raw_text'] = clean_text_for_csv(raw_text)
    
    return record

def jsonl_to_clean_csv(jsonl_path, csv_output_path):
    """Convert JSONL to clean CSV with full text preservation"""
    print(f"Processing {jsonl_path}...")
    
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        lines = list(f)
    
    clean_rows = []
    skipped_rows = 0
    
    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
            cleaned_record = clean_metadata(record)
            clean_rows.append(cleaned_record)
        except Exception as e:
            print(f"Skipping malformed line {i+1}: {e}")
            skipped_rows += 1
            continue
    
    # Define CSV columns - including the crucial text fields
    csv_columns = [
        'id',
        'petitioner', 
        'respondent', 
        'date_of_judgment', 
        'bench', 
        'act', 
        'headnote', 
        'citations',
        'judgment_text',  # Extracted from casebody - the heart of your dataset!
        'raw_text'        # Complete PDF text - also very valuable!
    ]
    
    # Create DataFrame
    df = pd.DataFrame(clean_rows)
    
    # Ensure all required columns exist
    for col in csv_columns:
        if col not in df.columns:
            df[col] = ''
    
    # Select and reorder columns
    df = df[csv_columns]
    
    # Generate statistics
    stats = {
        'total_rows': len(df),
        'rows_with_judgment_text': len(df[df['judgment_text'].str.len() > 0]),
        'rows_with_raw_text': len(df[df['raw_text'].str.len() > 0]),
        'rows_with_petitioner': len(df[df['petitioner'].str.len() > 0]),
        'rows_with_respondent': len(df[df['respondent'].str.len() > 0]),
        'rows_with_citations': len(df[df['citations'].str.len() > 0]),
        'rows_with_date': len(df[df['date_of_judgment'].str.len() > 0]),
        'skipped_malformed': skipped_rows
    }
    
    # Save CSV
    df.to_csv(csv_output_path, index=False, encoding='utf-8')
    
    print(f"✅ Conversion completed!")
    print(f"   📄 Output: {csv_output_path}")
    print(f"   📊 Statistics:")
    for key, value in stats.items():
        print(f"      {key}: {value}")
    
    # Calculate and display text coverage
    text_coverage = (stats['rows_with_judgment_text'] / stats['total_rows']) * 100
    print(f"   📈 Text Coverage: {text_coverage:.1f}% of rows have judgment text")
    
    return df, stats

def process_multiple_jsonl_files(input_dir, output_csv_path):
    """Process multiple JSONL batch files and combine into single CSV"""
    import os
    import glob
    
    jsonl_files = glob.glob(os.path.join(input_dir, "rich_batch_*.jsonl"))
    
    if not jsonl_files:
        print(f"No JSONL files found in {input_dir}")
        return
    
    print(f"Found {len(jsonl_files)} JSONL files to process...")
    
    all_rows = []
    total_stats = {'total_rows': 0, 'skipped_malformed': 0}
    
    for jsonl_file in sorted(jsonl_files):
        print(f"\n Processing {os.path.basename(jsonl_file)}...")
        
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            lines = list(f)
        
        for i, line in enumerate(lines):
            try:
                record = json.loads(line)
                cleaned_record = clean_metadata(record)
                all_rows.append(cleaned_record)
                total_stats['total_rows'] += 1
            except Exception as e:
                total_stats['skipped_malformed'] += 1
                continue
    
    # Create final DataFrame
    csv_columns = [
        'id', 'petitioner', 'respondent', 'date_of_judgment', 
        'bench', 'act', 'headnote', 'citations',
        'judgment_text', 'raw_text'
    ]
    
    df = pd.DataFrame(all_rows)
    for col in csv_columns:
        if col not in df.columns:
            df[col] = ''
    
    df = df[csv_columns]
    df.to_csv(output_csv_path, index=False, encoding='utf-8')
    
    print(f"\n✅ Combined CSV created: {output_csv_path}")
    print(f"   📊 Total rows: {len(df)}")
    print(f"   📈 Rows with judgment text: {len(df[df['judgment_text'].str.len() > 0])}")
    
    return df


df, stats = jsonl_to_clean_csv('Indian/archive/processed_batches/Kaggle-data/rich_batch_1.jsonl', 'Kaggle/indian_supreme_court_judgments.csv')

# For multiple batch files:
#df = process_multiple_jsonl_files('Indian/archive/processed_batches/Kaggle-data', 'Kaggle/indian_supreme_court_judgments.csv')
