"""Builds Project_Report.pdf. Put your screenshots (.png/.jpg) in the screenshots folder, then run."""
from pathlib import Path
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Spacer

here = Path(__file__).parent
s = getSampleStyleSheet()
story = [Paragraph("AI-Powered Study Assistant / Educational Chatbot", s["Title"]),
         Paragraph("Kyuri Hirani | Enrollment No. 2402031000034", s["Normal"])]
for head, body in [
    ("Overview", "A Streamlit application that answers study questions, gives multiple-choice quizzes and shows progress by subject."),
    ("Method", "Stored questions are converted to TF-IDF vectors. A typed question is compared using cosine similarity, and the closest answer is returned if the score is at least 0.3."),
    ("Dataset", "study_data.csv: 20 question-answer pairs across Python, Machine Learning, Deep Learning and Networks."),
    ("Technologies", "Python, Pandas, Scikit-learn, Streamlit."),
    ("Limitations", "It answers only topics in the dataset. It retrieves stored answers and does not generate new text."),
    ("UI and Output Screenshots", "")]:
    story += [Paragraph(head, s["Heading2"]), Paragraph(body, s["Normal"])]
shots = sorted(p for p in (here / "screenshots").glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
for p in shots:
    w, h = ImageReader(str(p)).getSize()
    k = min(450 / w, 600 / h)
    story += [Spacer(1, 12), Image(str(p), w * k, h * k)]
if not shots:
    story.append(Paragraph("[Screenshots not added yet]", s["Normal"]))
SimpleDocTemplate(str(here / "Project_Report.pdf")).build(story)
print(f"Report created with {len(shots)} screenshot(s)")
