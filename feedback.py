def generate_feedback(resume_text):
    """
    Generates a list of suggestions for improving the resume
    """
    suggestions = []

    text_lower = resume_text.lower()

    # Check for important sections
    if "experience" not in text_lower:
        suggestions.append("Add an Experience section.")
    if "projects" not in text_lower:
        suggestions.append("Add a Projects section.")
    if "education" not in text_lower:
        suggestions.append("Add an Education section.")

    # Action verbs improvement
    if "developed" not in text_lower and "implemented" not in text_lower and "designed" not in text_lower:
        suggestions.append("Use professional action verbs like Developed, Implemented, or Designed.")

    # Technical skills
    keywords = ["python", "sql", "java", "c++", "machine learning", "html", "css", "javascript"]
    found = any(kw in text_lower for kw in keywords)
    if not found:
        suggestions.append("Include technical or domain-specific keywords like Python, SQL, Machine Learning, etc.")

    # Optional: grammar/spelling reminder
    if len(resume_text.split()) < 50:
        suggestions.append("Consider expanding your resume to include more details about projects, skills, and experience.")

    return suggestions

