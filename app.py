from flask import Flask, render_template, request, send_file, send_from_directory
import fitz #import name for PyMuPDF
import csv
from enhanced_extraction import EnhancedResumeExtractor
import os
from flask.cli import load_dotenv

#The Deep Learning & AI Core:
from sentence_transformers import SentenceTransformer, util
import torch
import multiprocessing


load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('FLASK_SECRET_KEY')

# Initialize the enhanced extractor
extractor = EnhancedResumeExtractor()

# --- LOAD LONG-CONTEXT EMBEDDING MODEL GLOBALLY ---
# 1. Optimize CPU threads so PyTorch doesn't choke the Flask server
optimal_threads = max(1, multiprocessing.cpu_count() // 2)
torch.set_num_threads(optimal_threads)

# 2. Detect hardware acceleration automatically
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🚀 Initializing AI engine on: {device.upper()} with {optimal_threads} threads")

# 3. Swap to the "small" model for 3x faster inference
print("Loading semantic embedding model (Optimized version)...")
embedding_model = SentenceTransformer(
    'jinaai/jina-embeddings-v2-small-en',
    trust_remote_code=True,
    device=device
)

# Hard-cap the token limit to prevent Out-Of-Memory (OOM) crashes
embedding_model.max_seq_length = 2048

def extract_text_from_pdf(pdf_path):
    try:
        text = ""
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text()
        return text
    except Exception as e:
        print(f"[PyMuPDF Error] {e}")
        return ""


@app.route('/', methods=['GET', 'POST'])
def index():
    results = []

    if request.method == 'POST':
        job_description = request.form['job_description'].lower()
        resume_files = request.files.getlist('resume_files')

        # Ensure upload folder exists
        if not os.path.exists("uploads"):
            os.makedirs("uploads")

        scanned_resumes = []
        processing_errors = []

        # 1. PARSE ALL RESUMES
        for resume_file in resume_files:
            try:
                filename = resume_file.filename
                save_path = os.path.join("uploads", filename)
                resume_file.save(save_path)

                # Extract text
                resume_text = extract_text_from_pdf(save_path)

                if not resume_text.strip():
                    processing_errors.append(f"Could not extract text from {filename}")
                    continue

                # Enhanced entity extraction
                name, email, phone = extractor.extract_entities_multi_approach(save_path, resume_text)

                # Extract additional info
                skills = extractor.extract_skills(resume_text)
                experience_years = extractor.extract_experience_years(resume_text)

                scanned_resumes.append({
                    'filename': filename,
                    'name': name,
                    'email': email,
                    'phone': phone,
                    'skills': skills,
                    'experience_years': experience_years,
                    'resume_text': resume_text.lower()
                })

            except Exception as e:
                processing_errors.append(f"Error processing {filename}: {str(e)}")

        # --- 2. ENHANCED BULK SEMANTIC RANKING ---
        ranked_resumes = []

        if scanned_resumes:
            # Encode the Job Description EXACTLY ONCE
            jd_embedding = embedding_model.encode(job_description, convert_to_tensor=True)

            # Extract all resume texts into a single list for batch processing
            all_resume_texts = [data['resume_text'] for data in scanned_resumes]

            # Encode all resumes IN BULK (Significantly faster for multiple files)
            print(f"Batch processing {len(all_resume_texts)} resumes...")
            resume_embeddings = embedding_model.encode(
                all_resume_texts,
                batch_size=2,
                convert_to_tensor=True,
                show_progress_bar=True
            )
            # Calculate cosine similarity for all resumes against the JD simultaneously
            cosine_scores = util.cos_sim(jd_embedding, resume_embeddings)[0]

            # Extract JD skills once for hard-skill matching
            job_skills = extractor.extract_skills(job_description)
            total_job_skills = len(set(job_skills))

            for i, resume_data in enumerate(scanned_resumes):
                # Get the semantic score from our batch calculation
                semantic_similarity = max(0.0, cosine_scores[i].item())

                # Hard-skill exact matching
                resume_skills = resume_data['skills']
                matching_skills = set(job_skills) & set(resume_skills) if job_skills else set()
                skills_score = len(matching_skills) / total_job_skills if total_job_skills > 0 else 0

                # Combine scores (70% Semantic Meaning, 30% Exact Skill Match)
                skills_weight = 0.3
                final_score = ((1 - skills_weight) * semantic_similarity) + (skills_weight * skills_score)

                ranked_resumes.append({
                    'name': resume_data['name'],
                    'email': resume_data['email'],
                    'phone': resume_data['phone'],
                    'similarity_score': round(final_score * 100, 2),
                    'matching_skills': len(matching_skills),
                    'total_job_skills': total_job_skills,
                    'skills_match_rate': round(
                        (len(matching_skills) / total_job_skills * 100) if total_job_skills > 0 else 0, 1),
                    'experience_years': resume_data['experience_years'],
                    'top_skills': resume_data['skills'][:10],  # Top 10 skills
                    'filename': resume_data['filename']  # Add filename for PDF viewing
                })

        # Sort by similarity score
        ranked_resumes.sort(key=lambda x: x['similarity_score'], reverse=True)
        results = ranked_resumes

        # Save enhanced results to CSV
        with open("ranked_resumes.csv", "w", newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                "Rank", "Name", "Email", "Phone", "Similarity_Score", "Filename"
            ])
            for i, resume in enumerate(results, 1):
                writer.writerow([
                    i, resume['name'], resume['email'], resume['phone'],
                    resume['similarity_score'],
                    resume['filename']
                ])

        # Log processing errors
        if processing_errors:
            print("Processing errors:", processing_errors)

    return render_template("index.html", results=results)


@app.route('/download_csv')
def download_csv():
    csv_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), "ranked_resumes.csv")
    return send_file(csv_path, as_attachment=True, download_name="ranked_resumes.csv")


# Route to serve and display PDF resumes directly in the browser
@app.route('/view_resume/<filename>')
def view_resume(filename):
    try:
        # Security check - ensure filename doesn't contain path traversal
        if '..' in filename or filename.startswith('/'):
            return "Invalid filename", 400

        # Check if file exists
        file_path = os.path.join("uploads", filename)
        if not os.path.exists(file_path):
            return "Resume not found", 404

        # Send the PDF file with inline display
        return send_from_directory("uploads", filename, as_attachment=False)

    except Exception as e:
        return f"Error opening resume: {str(e)}", 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))