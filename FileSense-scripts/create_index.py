import time
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import json
from pathlib import Path

# --------- Config ---------
BASE_DIR = Path(__file__).resolve().parent.parent  # parent of /scripts
FAISS_INDEX_FILE = BASE_DIR / "folder_embeddings.faiss"
LABELS_FILE = BASE_DIR / "folder_labels.json"
MODEL_NAME = "all-mpnet-base-v2"

def create_faiss_index():
    try:
        with open(LABELS_FILE, "r", encoding="utf-8") as f:
            folder_data = json.load(f)

        FOLDER_LABELS = list(folder_data.keys())
        FOLDER_DESC = list(folder_data.values())
        extra_examples = {
            "Physics": "Keywords: velocity, prism, ohm, current, resistance, focal length, refraction, Rotational Dynamics, Mechanical Properties of Fluids, Kinetic Theory of Gases and Radiation, Thermodynamics, Oscillations, Superposition of Waves, Wave Optics, Electrostatics, Current Electricity, Magnetic Fields due to Electric Current, Magnetic Materials, Electromagnetic induction, AC Circuits, Dual Nature of Radiation and Matter, Structure of Atoms and Nuclei, Semiconductor Devices",
            
            "Mathematics": "Keywords: calculus, differentiation, trigonometry, probability, matrix, Mathematical Logic, Matrices, Trigonometric Functions, Pair of Straight Lines, Vectors, Line and Plane, Linear Programming, Differentiation, Applications of Derivatives, Indefinite Integration, Definite Integration, Application of Definite Integration, Differential Equations, Probability Distributions, Binomial Distribution",
            
            "Chemistry": "Keywords: titration, molarity, acid-base, kinetics, organic, inorganic, Solid State, Solutions, Ionic Equilibria, Chemical Thermodynamics, Electrochemistry, Chemical Kinetics, Elements of Group 16 17 and 18, d and f Block Elements, Coordination Compounds, Halogen Derivatives, Alcohols Phenols and Ethers, Aldehydes Ketones and Carboxylic Acids, Amines, Biomolecules, Polymers, Green Chemistry",
            
            "Informatic Practices": "Keywords: python, pandas, matplotlib, sql, database, csv, Data Handling Using Pandas, Data Visualization, Database Query using SQL, Introduction to Computer Networks, Social Impacts",
            
            "English": "Keywords: essay, poem, grammar, literature, asl, comprehension, An Astrologer's Day, On Saying 'Please', The Cop and the Anthem, Big Data-Big Insights, Into the Wild, Why We Travel, Voyaging Towards Excellence, Song of the Open Road, Indian Weavers, The Inchcape Rock, Have You Earned Your Tomorrow, Father Returning Home, Money, She Walks in Beauty, History of Novel, To Sir with Love, Around the World in Eighty Days, The Sign of Four"
        }
        for label in folder_data:
            folder_data[label] += " " + extra_examples.get(label, "")

        combined_desc = [f"{label} {desc}" for label, desc in zip(FOLDER_LABELS, FOLDER_DESC)]
        print(f'Found {len(FOLDER_LABELS)} folder labels for indexing.')

        model = SentenceTransformer(MODEL_NAME, device="cpu")
        print(f"Generating Embeddings with {MODEL_NAME} model...")
        start = time.time()
        folder_embeddings = model.encode(combined_desc, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
        folder_embeddings = folder_embeddings / np.linalg.norm(folder_embeddings, axis=1, keepdims=True)

        end = time.time()
        print(f'Embeddings generated in {end - start:.2f} seconds.')

        print("Creating FAISS index...")
        dimension = folder_embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(folder_embeddings)

        faiss.write_index(index, str(FAISS_INDEX_FILE))
        with open(LABELS_FILE, "w", encoding="utf-8") as f:
            json.dump(folder_data, f, indent=2)

        print(f"✅ FAISS index saved to {FAISS_INDEX_FILE} for labels: {FOLDER_LABELS}")
    except Exception as e:
        print(f"[!] Error creating FAISS index: {e}")

if __name__ == "__main__":
    print("Creating FAISS index with model:", MODEL_NAME)
    create_faiss_index()
