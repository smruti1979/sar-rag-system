# test.py
from src.ingest import ingest_all_pdfs_from_folder

# Simply trigger folder ingestion
ingest_all_pdfs_from_folder(batch_size=15)
