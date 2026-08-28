import sys
import numpy as np
import argparse
from sentence_transformers import SentenceTransformer


def cos_similarity(a, b):
    dot_prod = np.dot(a, b)
    mag_prod = np.linalg.norm(a) * np.linalg.norm(b)
    if mag_prod != 0:
        return dot_prod/mag_prod
    else:
        return 0

def main():
    parser = argparse.ArgumentParser("Provide a document for chunking and embedding")

    parser.add_argument("filename", type = str, help = "Path of the text file required")

    args = parser.parse_args()

    try:
        with open(args.filename, 'r', encoding = 'utf-8') as file:
            doc_text = file.read()
            doc_text = doc_text.replace('\n', ' ')
            doc_text = ' '.join(doc_text.split())
            print(f"File {args.filename} read")
            print(f"Character count: {len(doc_text)}")

    except FileNotFoundError:
        print("File wasnt found")
        sys.exit(1)

    sentences = []
    endings = ['.', '?', '!']
    sentence = ""

    for i in range((len(doc_text))):
        if doc_text[i] in endings:
            sentences.append(sentence.strip() + doc_text[i])
            sentence = ""
        else:
            sentence += doc_text[i]

    if len(sentence.strip()) > 0:
        sentences.append(sentence.strip())


    chunks = []
    for i in range(0, len(sentences), 3):
        chunk_group = sentences[i: i+5]
        chunk = " ".join(chunk_group)
        chunks.append(chunk)

    model = SentenceTransformer('all-MiniLM-L6-v2')
    chunk_embeddings = model.encode(chunks)

    query_embedding = model.encode(input("Enter your query: "))

    results = []

    for i in range(len(chunk_embeddings)):
        score = cos_similarity(chunk_embeddings[i], query_embedding)
        results.append((score, i))

    results.sort(reverse = True)

    diffs = []
    for i in range(len(results) - 1):
        diffs.append(results[i][0] - results[i+1][0])

    mean = np.mean(diffs)
    std = np.std(diffs)
    cutoff = len(results)
    boundary = mean + std

    for i,drop in enumerate(diffs):
        if drop > boundary:
            cutoff = i + 1
            break

    filtered_results = results[:cutoff]

    print(f"Retrieved {len(filtered_results)} relevant chunk(s):\n")
    for score, i in filtered_results:
        print(f"[Score: {score}]")
        print(chunks[i])



if __name__ == "__main__":
    main()