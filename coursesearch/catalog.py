"""Generate the synthetic 200-course catalog.

Every course is invented. Each one has structured metadata (topic,
subtopic, level, audience) and free text (title, description). The free
text mixes the vocabulary a provider would use with the phrases learners
type, so a semantic model has something to learn from. The structured
fields are what relevance labels are built from, so labels never depend on
the exact words a retriever sees.
"""

import numpy as np
import pandas as pd

SEED = 2027

TOPICS = {
    "data_analysis": {
        "name": "Data Analysis",
        "subtopics": {
            "sql": ("SQL for Analysts", ["sql", "queries", "joins", "databases"]),
            "excel": ("Spreadsheet Modeling", ["excel", "pivot tables", "spreadsheets", "lookups"]),
            "dashboards": ("Dashboards and BI", ["power bi", "tableau", "dashboards", "reporting"]),
            "statistics": ("Applied Statistics", ["statistics", "hypothesis testing", "regression", "a/b tests"]),
        },
        "learner_phrases": ["make sense of numbers", "work with data", "analyst skills", "business insights"],
    },
    "web_development": {
        "name": "Web Development",
        "subtopics": {
            "frontend": ("Front-End Development", ["html", "css", "javascript", "responsive layouts"]),
            "react": ("React Applications", ["react", "components", "state management", "single page apps"]),
            "backend": ("Back-End APIs", ["node.js", "rest apis", "servers", "authentication"]),
            "fullstack": ("Full-Stack Projects", ["full stack", "deployment", "databases", "portfolio site"]),
        },
        "learner_phrases": ["build websites", "make a website", "coding for the web", "first web app"],
    },
    "project_management": {
        "name": "Project Management",
        "subtopics": {
            "pmp": ("PMP Exam Preparation", ["pmp", "pmbok", "exam prep", "35 contact hours"]),
            "agile": ("Agile and Scrum", ["agile", "scrum", "sprints", "kanban"]),
            "planning": ("Schedules and Budgets", ["gantt charts", "critical path", "budgets", "risk registers"]),
            "stakeholders": ("Stakeholder Leadership", ["stakeholders", "communication plans", "status reports", "change management"]),
        },
        "learner_phrases": ["run projects", "lead a team project", "keep projects on time", "become a project manager"],
    },
    "digital_marketing": {
        "name": "Digital Marketing",
        "subtopics": {
            "seo": ("Search Engine Optimization", ["seo", "keywords", "backlinks", "organic traffic"]),
            "social": ("Social Media Marketing", ["instagram", "linkedin ads", "content calendars", "social media"]),
            "email": ("Email Campaigns", ["email marketing", "newsletters", "segmentation", "open rates"]),
            "analytics": ("Marketing Analytics", ["google analytics", "attribution", "conversion tracking", "campaign metrics"]),
        },
        "learner_phrases": ["grow an audience", "promote a business online", "get more customers", "marketing career"],
    },
    "finance": {
        "name": "Finance and Accounting",
        "subtopics": {
            "accounting": ("Accounting Fundamentals", ["bookkeeping", "balance sheets", "journal entries", "gaap"]),
            "modeling": ("Financial Modeling", ["dcf", "three statement model", "valuation", "forecasting"]),
            "investing": ("Investing Basics", ["stocks", "portfolios", "index funds", "risk and return"]),
            "fpa": ("FP&A and Budgeting", ["fp&a", "variance analysis", "budgeting", "rolling forecasts"]),
        },
        "learner_phrases": ["understand money", "read financial statements", "finance career", "manage budgets"],
    },
    "ux_design": {
        "name": "UX Design",
        "subtopics": {
            "research": ("User Research", ["user interviews", "usability testing", "personas", "surveys"]),
            "figma": ("Figma Prototyping", ["figma", "wireframes", "prototypes", "design systems"]),
            "ui": ("Visual Interface Design", ["typography", "color", "layout grids", "ui patterns"]),
            "accessibility": ("Accessible Design", ["accessibility", "wcag", "screen readers", "inclusive design"]),
        },
        "learner_phrases": ["design apps people like", "make products easy to use", "design portfolio", "ux career"],
    },
    "cloud": {
        "name": "Cloud Computing",
        "subtopics": {
            "aws": ("AWS Foundations", ["aws", "ec2", "s3", "iam"]),
            "kubernetes": ("Containers and Kubernetes", ["docker", "kubernetes", "containers", "helm"]),
            "devops": ("DevOps Pipelines", ["ci/cd", "github actions", "terraform", "infrastructure as code"]),
            "azure": ("Azure Administration", ["azure", "virtual machines", "active directory", "az-104"]),
        },
        "learner_phrases": ["run apps in the cloud", "cloud certification", "deploy servers", "cloud career"],
    },
    "machine_learning": {
        "name": "Machine Learning",
        "subtopics": {
            "intro": ("Machine Learning Foundations", ["supervised learning", "scikit-learn", "classification", "model evaluation"]),
            "deep": ("Deep Learning", ["neural networks", "pytorch", "cnns", "training loops"]),
            "nlp": ("Natural Language Processing", ["nlp", "text classification", "embeddings", "transformers"]),
            "mlops": ("Deploying ML Models", ["mlops", "model serving", "monitoring", "feature stores"]),
        },
        "learner_phrases": ["teach computers to predict", "ai skills", "build smart models", "data science career"],
    },
    "cybersecurity": {
        "name": "Cybersecurity",
        "subtopics": {
            "fundamentals": ("Security Fundamentals", ["security+", "threats", "encryption", "network security"]),
            "pentest": ("Ethical Hacking", ["penetration testing", "kali linux", "vulnerabilities", "capture the flag"]),
            "soc": ("Security Operations", ["siem", "incident response", "log analysis", "soc analyst"]),
            "grc": ("Governance and Compliance", ["iso 27001", "risk assessment", "compliance", "security policies"]),
        },
        "learner_phrases": ["protect computers from hackers", "stay safe online", "security career", "stop cyber attacks"],
    },
    "product_management": {
        "name": "Product Management",
        "subtopics": {
            "discovery": ("Product Discovery", ["customer interviews", "jobs to be done", "problem validation", "opportunity trees"]),
            "roadmaps": ("Roadmaps and Prioritization", ["roadmaps", "rice scoring", "prioritization", "okrs"]),
            "metrics": ("Product Analytics", ["product metrics", "retention", "funnels", "experiments"]),
            "launch": ("Go-to-Market Launches", ["launch plans", "positioning", "pricing", "release notes"]),
        },
        "learner_phrases": ["decide what to build", "become a product manager", "ship features users want", "pm interviews"],
    },
}

LEVELS = ("beginner", "intermediate", "advanced")
LEVEL_PHRASES = {
    "beginner": ["no experience needed", "start from zero", "for complete beginners"],
    "intermediate": ["for learners with some basics", "build on your foundations", "next step after an intro course"],
    "advanced": ["for experienced practitioners", "deep dive", "expert techniques"],
}
AUDIENCES = ("career_switcher", "upskiller", "student")
AUDIENCE_PHRASES = {
    "career_switcher": ["ideal if you are changing careers", "built for career changers", "portfolio projects for a new job"],
    "upskiller": ["for working professionals", "apply it in your current role", "evening schedule for busy professionals"],
    "student": ["for university students", "complements your degree", "great before your first internship"],
}
FORMATS = ("self-paced", "live cohort", "bootcamp")


def build_catalog(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    cid = 0
    for topic_key, topic in TOPICS.items():
        for sub_key, (sub_name, skills) in topic["subtopics"].items():
            for j in range(5):
                cid += 1
                level = LEVELS[j % 3] if j < 3 else LEVELS[int(rng.integers(0, 3))]
                audience = AUDIENCES[int(rng.integers(0, 3))]
                fmt = FORMATS[int(rng.integers(0, 3))]
                hours = int(rng.choice([6, 10, 16, 24, 40, 60]))
                picked = list(rng.choice(skills, size=3, replace=False))
                learner = str(rng.choice(topic["learner_phrases"]))
                level_phrase = str(rng.choice(LEVEL_PHRASES[level]))
                aud_phrase = str(rng.choice(AUDIENCE_PHRASES[audience]))
                prefix = {"beginner": "Intro to", "intermediate": "Practical", "advanced": "Advanced"}[level]
                title = f"{prefix} {sub_name}" + ("" if j < 3 else f" {['Lab', 'Studio'][j - 3]}")
                description = (
                    f"A {fmt} {topic['name'].lower()} course on {picked[0]}, {picked[1]} and {picked[2]}. "
                    f"Learner goal: {learner}. {level_phrase.capitalize()}; {aud_phrase}. About {hours} hours."
                )
                rows.append(
                    {
                        "course_id": f"C{cid:03d}",
                        "title": title,
                        "description": description,
                        "topic": topic_key,
                        "subtopic": f"{topic_key}.{sub_key}",
                        "level": level,
                        "audience": audience,
                        "format": fmt,
                        "hours": hours,
                    }
                )
    return pd.DataFrame(rows)
