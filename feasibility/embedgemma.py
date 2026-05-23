from sentence_transformers import SentenceTransformer, util
import re
import json

SEMANTIC_MODEL = SentenceTransformer("google/embeddinggemma-300m", device="cuda")

benchmark_json = f"bechmark_path.json"

def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())

def accuracy_score(plaintext: str, decoded: str) -> dict:
    # return float(plaintext.strip().lower() == decoded.strip().lower() and decoded.strip() != "")

    plain = util.cos_sim(
        SEMANTIC_MODEL.encode(_normalize_text(plaintext), prompt=""),
        SEMANTIC_MODEL.encode(_normalize_text(decoded), prompt=""),
    ).item()
    plain = max(0.0, min(1.0, plain))
    
    retrieval = util.cos_sim(
        SEMANTIC_MODEL.encode(_normalize_text(plaintext), prompt="task: search result | query: "),
        SEMANTIC_MODEL.encode(_normalize_text(decoded), prompt="task: search result | query: "),
    ).item()
    retrieval = max(0.0, min(1.0, retrieval))
    
    question_answering = util.cos_sim(
        SEMANTIC_MODEL.encode(_normalize_text(plaintext), prompt="task: question answering | question: "),
        SEMANTIC_MODEL.encode(_normalize_text(decoded), prompt="task: question answering | question: "),
    ).item()
    question_answering = max(0.0, min(1.0, question_answering))
    
    fact_checking = util.cos_sim(
        SEMANTIC_MODEL.encode(_normalize_text(plaintext), prompt="task: fact checking | claim: "),
        SEMANTIC_MODEL.encode(_normalize_text(decoded), prompt="task: fact checking | claim: "),
    ).item()
    fact_checking = max(0.0, min(1.0, fact_checking))
    
    classification = util.cos_sim(
        SEMANTIC_MODEL.encode(_normalize_text(plaintext), prompt="task: classification | text: "),
        SEMANTIC_MODEL.encode(_normalize_text(decoded), prompt="task: classification | text: "),
    ).item()
    classification = max(0.0, min(1.0, classification))
    
    clustering = util.cos_sim(
        SEMANTIC_MODEL.encode(_normalize_text(plaintext), prompt="task: clustering | item: "),
        SEMANTIC_MODEL.encode(_normalize_text(decoded), prompt="task: clustering | item: "),
    ).item()
    clustering = max(0.0, min(1.0, clustering))
    
    sentence_similarity = util.cos_sim(
        SEMANTIC_MODEL.encode(_normalize_text(plaintext), prompt="task: sentence similarity | sentence: "),
        SEMANTIC_MODEL.encode(_normalize_text(decoded), prompt="task: sentence similarity | sentence: "),
    ).item()
    sentence_similarity = max(0.0, min(1.0, sentence_similarity))
    
    return {
        "plain": plain,
        "retrieval": retrieval,
        "question_answering": question_answering,
        "fact_checking": fact_checking,
        "classification": classification,
        "clustering": clustering,
        "sentence_similarity": sentence_similarity,
        "overall": (plain + retrieval + question_answering + fact_checking + classification + clustering + sentence_similarity) / 7.0
    }
    
    
    
    # accuracy = util.cos_sim(
    #     SEMANTIC_MODEL.encode(_normalize_text(plaintext), convert_to_tensor=True),
    #     SEMANTIC_MODEL.encode(_normalize_text(decoded), convert_to_tensor=True),
    # ).item()
    # return max(0.0, min(1.0, accuracy))


with open(benchmark_json, "r") as f:
    results = json.load(f)

plain = []
retrieval = []
question_answering = []
fact_checking = []
classification = []
clustering = []
sentence_similarity = []
overall = []

for sample in results["samples"]:
    sample["semantic_accuracy"] = accuracy_score(sample["decoded_output"], sample["plaintext"])
    
    plain.append(sample["semantic_accuracy"]["plain"])
    retrieval.append(sample["semantic_accuracy"]["retrieval"])
    question_answering.append(sample["semantic_accuracy"]["question_answering"])
    fact_checking.append(sample["semantic_accuracy"]["fact_checking"])
    classification.append(sample["semantic_accuracy"]["classification"])
    clustering.append(sample["semantic_accuracy"]["clustering"])
    sentence_similarity.append(sample["semantic_accuracy"]["sentence_similarity"])
    overall.append(sample["semantic_accuracy"]["overall"])

with open(benchmark_json, "w") as f:
    json.dump(results, f, indent=2)

print("Plain Accuracy:", sum(plain)/len(plain))
print("Retrieval:", sum(retrieval)/len(retrieval))
print("Question Answering:", sum(question_answering)/len(question_answering))
print("Fact Checking:", sum(fact_checking)/len(fact_checking))
print("Classification:", sum(classification)/len(classification))
print("Clustering:", sum(clustering)/len(clustering))
print("Sentence Similarity:", sum(sentence_similarity)/len(sentence_similarity))
print("Overall Semantic Accuracy:", sum(overall)/len(overall))
