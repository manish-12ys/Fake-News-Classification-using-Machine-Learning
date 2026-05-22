import re
import csv
import gzip
import struct
import pickle
import urllib.request
from pathlib import Path
import spacy
import numpy as np

# Define paths
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "Models"
TRAIN_CSV = BASE_DIR / "Training Dataset" / "Training.csv"
TEST_CSV = BASE_DIR / "Training Dataset" / "test.csv"
OUTPUT_PKL = MODELS_DIR / "vocab_embeddings.pkl"

# Import keywords from utils
try:
    from fake_news_detector.utils import (
        CLICKBAIT_PHRASES,
        EMOTIONAL_WORDS,
        SUSPICIOUS_WORDS
    )
    KEYWORDS = CLICKBAIT_PHRASES + EMOTIONAL_WORDS + SUSPICIOUS_WORDS
except ImportError:
    KEYWORDS = []

def extract_raw_words():
    print("Extracting raw words from datasets...")
    word_counts = {}
    
    # Match alphabetical/numerical words, allowing internal dots/hyphens (e.g. U.S., anti-virus)
    word_pattern = re.compile(r"\b[A-Za-z0-9.-]{2,}\b")
    
    # 1. Read Training.csv
    if TRAIN_CSV.exists():
        with TRAIN_CSV.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None) # skip header
            for row in reader:
                if not row:
                    continue
                for w in word_pattern.findall(row[0]):
                    word_counts[w] = word_counts.get(w, 0) + 1
                    
    # 2. Read test.csv
    if TEST_CSV.exists():
        with TEST_CSV.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None) # skip header
            for row in reader:
                if not row:
                    continue
                for w in word_pattern.findall(row[0]):
                    word_counts[w] = word_counts.get(w, 0) + 1

    # 3. Add keywords from utils
    for kw in KEYWORDS:
        for w in word_pattern.findall(kw):
            word_counts[w] = word_counts.get(w, 0) + 10 # high priority

    # Filter out rare words to keep vocab clean and compact (must appear >= 2 times)
    vocab_raw = {w for w, count in word_counts.items() if count >= 2}
    print(f"Total raw words: {len(word_counts)}, filtered (count >= 2): {len(vocab_raw)}")
    return vocab_raw

def get_target_words(raw_words, nlp):
    print("Lemmatizing raw words with SpaCy to build target vocabulary...")
    targets = set()
    for w in raw_words:
        targets.add(w)
        targets.add(w.lower())
        
    # Batch processing for speed
    raw_list = list(raw_words)
    for doc in nlp.pipe(raw_list, batch_size=5000):
        for token in doc:
            if not token.is_stop and not token.is_punct:
                targets.add(token.lemma_)
                targets.add(token.lemma_.lower())
                
    print(f"Total unique target keys: {len(targets)}")
    return targets

class BufferedStreamReader:
    def __init__(self, stream):
        self.stream = stream
        self.buffer = b""

    def read_until_space(self):
        parts = self.buffer.split(b' ', 1)
        while len(parts) < 2:
            chunk = self.stream.read(65536) # 64KB
            if not chunk:
                if self.buffer:
                    res = self.buffer
                    self.buffer = b""
                    return res
                return None
            self.buffer += chunk
            parts = self.buffer.split(b' ', 1)
        word = parts[0]
        self.buffer = parts[1]
        return word

    def read_bytes(self, n):
        while len(self.buffer) < n:
            chunk = self.stream.read(max(65536, n - len(self.buffer)))
            if not chunk:
                break
            self.buffer += chunk
        res = self.buffer[:n]
        self.buffer = self.buffer[n:]
        return res

def download_and_extract_vectors(targets, nlp):
    url = "https://github.com/RaRe-Technologies/gensim-data/releases/download/word2vec-google-news-300/word2vec-google-news-300.gz"
    print(f"Opening Word2Vec stream from {url}...")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    
    embeddings = {}
    try:
        with urllib.request.urlopen(req) as response:
            print("Response received, Gzip decompression starting...")
            with gzip.GzipFile(fileobj=response) as gfile:
                reader = BufferedStreamReader(gfile)
                # read header
                header = reader.read_until_space()
                rest_header = b""
                while True:
                    char = reader.read_bytes(1)
                    if char == b'\n' or not char:
                        break
                    rest_header += char
                
                num_words = int(header.decode('utf-8'))
                vec_size = int(rest_header.decode('utf-8'))
                print(f"Word2Vec File Info: {num_words} total words, dimension {vec_size}")
                
                # Scan top 500,000 words
                word_limit = 500000
                print(f"Scanning the first {word_limit:,} words in Word2Vec for matches...")
                for i in range(num_words):
                    if i >= word_limit:
                        break
                        
                    word_bytes = reader.read_until_space()
                    if word_bytes is None:
                        break
                        
                    vector_data = reader.read_bytes(vec_size * 4)
                    word = word_bytes.decode('utf-8', errors='ignore')
                    
                    if word in targets or word.lower() in targets:
                        vector = np.frombuffer(vector_data, dtype=np.float32).tolist()
                        embeddings[word] = vector
                        embeddings[word.lower()] = vector
                        
                        # Also lemmatize the word and add its lemma to embeddings
                        doc = nlp(word)
                        for token in doc:
                            embeddings[token.lemma_] = vector
                            embeddings[token.lemma_.lower()] = vector
                        
                    if (i + 1) % 50000 == 0:
                        print(f"Scanned {i+1:,}/{word_limit:,} words. Embeddings size: {len(embeddings)}")
                
                print(f"Scan complete. Collected {len(embeddings)} word/lemma vector mappings.")
    except Exception as e:
        print("Error during streaming/downloading:", e)
        
    return embeddings

def main():
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    
    raw_words = extract_raw_words()
    targets = get_target_words(raw_words, nlp)
    
    # Ensure standard fallback tokens are included
    targets.add("real")
    targets.add("fake")
    targets.add("reuters")
    targets.add("reuter")
    
    embeddings = download_and_extract_vectors(targets, nlp)
    
    if embeddings:
        print(f"Saving {len(embeddings)} word vectors to {OUTPUT_PKL}...")
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with OUTPUT_PKL.open("wb") as f:
            pickle.dump(embeddings, f, protocol=pickle.HIGHEST_PROTOCOL)
        print("Vocabulary embeddings built successfully!")
    else:
        print("No embeddings found. Dictionary was not saved.")

if __name__ == "__main__":
    main()
