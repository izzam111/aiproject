import spacy

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")

# Keywords to check for domain/technical skills
TECH_KEYWORDS = ["python", "sql", "java", "c++", "machine learning", 
                 "deep learning", "html", "css", "javascript", "excel", "project"]

def extract_features(resume_text):
    """
    Converts resume text into a feature vector for the ML model
    Returns a list of numeric features
    """
    doc = nlp(resume_text)

    # Feature 1: Total number of words
    total_words = len([token.text for token in doc if token.is_alpha])

    # Feature 2: Total number of sentences
    total_sentences = len(list(doc.sents))

    # Feature 3: Average sentence length
    avg_sentence_length = total_words / total_sentences if total_sentences > 0 else 0

    # Feature 4: Count of technical keywords
    keyword_count = sum(resume_text.lower().count(kw) for kw in TECH_KEYWORDS)

    # Feature 5: Count of verbs (action verbs are important in resumes)
    verb_count = len([token for token in doc if token.pos_ == "VERB"])

    # Feature 6: Count of nouns (skills, projects, titles)
    noun_count = len([token for token in doc if token.pos_ == "NOUN"])

    return [total_words, total_sentences, avg_sentence_length, keyword_count, verb_count, noun_count]
