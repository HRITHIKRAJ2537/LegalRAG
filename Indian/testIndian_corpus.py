import PyPDF2

pdf_path = 'archive\pdfs\-0___jonew__judis__5734.pdf'

def extract_text(pdf_path):
    try:
        with open(pdf_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            text = ' '.join([page.extract_text() or '' for page in reader.pages])
        return text
    except Exception as e:
        print(f"Failed: {e}")
        return ''

sample_text = extract_text(pdf_path)
print(f"Sample text length: {len(sample_text)}")
print(sample_text[:500])  # First 500 characters
