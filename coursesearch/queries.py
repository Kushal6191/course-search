"""The 30 benchmark queries, ten per learner segment.

Each query is written the way that kind of learner might type it, and
carries a structured intent that the relevance labels are computed from:

- ``targets``: the subtopics that answer the query.
- ``level``: the level the learner asked for, or empty if they did not say.
- ``related``: extra topics or subtopics that are partly useful. The topics of
  the targets are always partly useful, so they are added automatically.

The text and the intent were written together, before any retriever was run,
and were not changed to favour one retriever.
"""

import pandas as pd

SEGMENTS = {
    "career_switcher": "Career switchers",
    "upskiller": "Upskilling professionals",
    "student": "Students",
}

# (query_id, segment, text, targets, level, related)
QUERIES = [
    # Career switchers: plain language, career goals, mostly beginners
    ("Q01", "career_switcher", "become a data analyst learning sql from zero", "data_analysis.sql", "beginner", ""),
    ("Q02", "career_switcher", "make a website for my portfolio", "web_development.frontend;web_development.fullstack", "", ""),
    ("Q03", "career_switcher", "ux designer career change figma", "ux_design.figma", "", ""),
    ("Q04", "career_switcher", "pmp certification prep", "project_management.pmp", "", ""),
    ("Q05", "career_switcher", "entry level cybersecurity soc analyst", "cybersecurity.soc", "beginner", ""),
    ("Q06", "career_switcher", "how to become a product manager", "product_management.discovery;product_management.roadmaps", "beginner", ""),
    ("Q07", "career_switcher", "aws cloud practitioner for beginners", "cloud.aws", "beginner", ""),
    ("Q08", "career_switcher", "switch careers into digital marketing seo", "digital_marketing.seo", "", ""),
    ("Q09", "career_switcher", "financial analyst valuation dcf", "finance.modeling", "", ""),
    ("Q10", "career_switcher", "teach computers to recognize images", "machine_learning.deep", "", ""),
    # Upskilling professionals: tool names and job tasks
    ("Q11", "upskiller", "advanced excel pivot tables and lookups", "data_analysis.excel", "advanced", ""),
    ("Q12", "upskiller", "scrum master training for my team", "project_management.agile", "", ""),
    ("Q13", "upskiller", "power bi dashboards", "data_analysis.dashboards", "", "digital_marketing.analytics"),
    ("Q14", "upskiller", "docker and kubernetes for engineers", "cloud.kubernetes", "intermediate", "cloud.devops"),
    ("Q15", "upskiller", "terraform infrastructure as code", "cloud.devops", "", ""),
    ("Q16", "upskiller", "marketing attribution and conversion tracking", "digital_marketing.analytics", "", "product_management.metrics"),
    ("Q17", "upskiller", "budget variance analysis for managers", "finance.fpa", "", ""),
    ("Q18", "upskiller", "putting ml models into production", "machine_learning.mlops", "advanced", "cloud.devops"),
    ("Q19", "upskiller", "wcag compliance audit", "ux_design.accessibility", "", ""),
    ("Q20", "upskiller", "prioritize the backlog with rice and okrs", "product_management.roadmaps", "", ""),
    # Students: course-style wording, coursework and first internships
    ("Q21", "student", "intro to machine learning with scikit-learn", "machine_learning.intro", "beginner", "data_analysis.statistics"),
    ("Q22", "student", "statistics for my thesis regression", "data_analysis.statistics", "", "machine_learning.intro"),
    ("Q23", "student", "react components and state management", "web_development.react", "", ""),
    ("Q24", "student", "deep learning with pytorch", "machine_learning.deep", "intermediate", ""),
    ("Q25", "student", "accounting 101 debits and credits", "finance.accounting", "beginner", ""),
    ("Q26", "student", "user interviews and usability testing", "ux_design.research", "", "product_management.discovery"),
    ("Q27", "student", "chatbot language models", "machine_learning.nlp", "", ""),
    ("Q28", "student", "ctf hacking practice", "cybersecurity.pentest", "", ""),
    ("Q29", "student", "investing in index funds as a student", "finance.investing", "", ""),
    ("Q30", "student", "rest api backend with node", "web_development.backend", "", ""),
]


def load_queries() -> pd.DataFrame:
    df = pd.DataFrame(QUERIES, columns=["query_id", "segment", "text", "targets", "level", "related"])
    return df
