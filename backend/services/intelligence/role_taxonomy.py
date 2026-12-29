"""Role taxonomy & transferable capability graph for Module 2 (Hidden Potential Detector)."""

from __future__ import annotations

from typing import Dict, List


# Each role defines core required capabilities, common technologies, and
# adjacent transferable concepts so candidates aren't penalized purely for
# using an equivalent ecosystem (e.g., Java/Spring Boot vs Python/Flask).
TARGET_ROLES: Dict[str, Dict] = {
    "Software Developer": {
        "description": "Designs, builds, tests, and maintains reliable software applications.",
        "core_capabilities": [
            "Software Development",
            "Problem Solving",
            "Data Structures & Algorithms",
            "Version Control",
            "Testing & Debugging",
            "API Development",
            "Database Management",
            "Technical Documentation",
        ],
        "expected_skills": [
            "python", "java", "c++", "javascript", "git", "sql",
            "rest api", "unit testing", "docker", "oop",
        ],
    },
    "Backend Developer": {
        "description": "Builds server-side services, APIs, databases, and scalable infrastructure.",
        "core_capabilities": [
            "Backend Development",
            "API Development",
            "Database Management",
            "Authentication & Security",
            "System Design",
            "Data Processing",
            "Performance Optimization",
            "Automation",
        ],
        "expected_skills": [
            "python", "java", "node.js", "go", "flask", "django", "fastapi",
            "spring boot", "sql", "postgresql", "mongodb", "redis", "rest api", "docker",
        ],
    },
    "Frontend Developer": {
        "description": "Creates responsive, accessible, interactive user interfaces on the web.",
        "core_capabilities": [
            "Frontend Development",
            "UI/UX Implementation",
            "State Management",
            "Responsive Design",
            "API Integration",
            "Performance Optimization",
            "Testing & Debugging",
            "Accessibility",
        ],
        "expected_skills": [
            "html", "css", "javascript", "typescript", "react", "vue",
            "angular", "next.js", "tailwind", "rest api", "git",
        ],
    },
    "Full Stack Developer": {
        "description": "Delivers end-to-end features across client interfaces, APIs, and databases.",
        "core_capabilities": [
            "Frontend Development",
            "Backend Development",
            "API Development",
            "Database Management",
            "Full Stack Integration",
            "Deployment & DevOps",
            "System Design",
            "Testing & Debugging",
        ],
        "expected_skills": [
            "javascript", "typescript", "react", "node.js", "python",
            "fastapi", "django", "sql", "postgresql", "mongodb", "docker", "git", "rest api",
        ],
    },
    "Data Analyst": {
        "description": "Transforms raw data into actionable insights, dashboards, and reports.",
        "core_capabilities": [
            "Data Analysis",
            "Data Processing",
            "Data Visualization",
            "Reporting & Automation",
            "Database Querying",
            "Statistical Reasoning",
            "Problem Solving",
            "Communication",
        ],
        "expected_skills": [
            "sql", "python", "excel", "pandas", "numpy", "tableau",
            "power bi", "matplotlib", "statistics", "etl",
        ],
    },
    "Machine Learning Engineer": {
        "description": "Trains, evaluates, deploys, and monitors ML/AI models in production.",
        "core_capabilities": [
            "Machine Learning",
            "Data Processing",
            "Model Evaluation",
            "Feature Engineering",
            "Backend/API Serving",
            "Mathematical Reasoning",
            "Experimentation",
            "Software Development",
        ],
        "expected_skills": [
            "python", "scikit-learn", "pytorch", "tensorflow", "pandas",
            "numpy", "sql", "nlp", "docker", "fastapi", "deep learning",
        ],
    },
    "DevOps Engineer": {
        "description": "Automates CI/CD pipelines, infrastructure, observability, and deployments.",
        "core_capabilities": [
            "Automation",
            "CI/CD Pipelines",
            "Containerization",
            "Cloud Infrastructure",
            "Monitoring & Logging",
            "System Administration",
            "Security Best Practices",
            "Process Optimization",
        ],
        "expected_skills": [
            "docker", "kubernetes", "aws", "gcp", "azure", "linux",
            "ci/cd", "github actions", "terraform", "bash", "python", "git",
        ],
    },
}


# Indirect phrasing patterns → inferred capabilities (used alongside semantic
# similarity and optional LLM reasoning). Every trigger requires actual text
# from the candidate's resume to be cited verbatim.
CAPABILITY_SIGNAL_RULES: List[Dict] = [
    {
        "capability": "Backend Development",
        "type": "technical_capability",
        "triggers": [
            "rest api", "api endpoint", "server-side", "backend", "spring boot",
            "django", "flask", "fastapi", "express", "node.js", "microservice",
            "attendance management", "crud", "authentication", "jwt", "oauth",
            "graphql", "route handler", "middleware",
        ],
        "roles": ["Backend Developer", "Full Stack Developer", "Software Developer"],
        "reasoning": "Statement describes building server-side logic, APIs, or application services.",
        "recommendation": "Explicitly describe API architecture, request volume, auth flow, and framework responsibilities.",
    },
    {
        "capability": "Database Management",
        "type": "technical_capability",
        "triggers": [
            "database", "sql", "mysql", "postgresql", "postgres", "mongodb",
            "sqlite", "schema", "query optimization", "indexing", "orm",
            "sqlalchemy", "prisma", "firebase", "supabase", "attendance management",
            "inventory system", "stored procedure", "migration",
        ],
        "roles": ["Backend Developer", "Full Stack Developer", "Data Analyst", "Software Developer"],
        "reasoning": "Statement implies structured data storage, retrieval, or schema design.",
        "recommendation": "Specify database engine, schema normalization, query optimization, or data volume handled.",
    },
    {
        "capability": "Automation",
        "type": "transferable_skill",
        "triggers": [
            "automated", "automation", "script", "cron", "scheduled", "pipeline",
            "ci/cd", "workflow", "bot", "auto-", "batch job", "scraper", "scraping",
            "automated reporting", "github actions", "jenkins",
        ],
        "roles": ["DevOps Engineer", "Backend Developer", "Data Analyst", "Software Developer"],
        "reasoning": "Statement shows reducing manual effort through scripted or automated workflows.",
        "recommendation": "Quantify manual hours saved, frequency of execution, or reliability improvements.",
    },
    {
        "capability": "Data Processing",
        "type": "technical_capability",
        "triggers": [
            "etl", "data pipeline", "parsing", "preprocessing", "data cleaning",
            "pandas", "numpy", "csv", "json", "reporting", "aggregation",
            "stream", "batch processing", "transformation", "feature engineering",
            "sentiment", "nlp", "classification",
        ],
        "roles": ["Data Analyst", "Machine Learning Engineer", "Backend Developer"],
        "reasoning": "Statement indicates ingesting, transforming, or summarizing structured/unstructured data.",
        "recommendation": "Mention dataset size, data validation checks, and processing speed/accuracy.",
    },
    {
        "capability": "Application Development",
        "type": "technical_capability",
        "triggers": [
            "developed a", "built a", "created an app", "web application",
            "mobile app", "desktop app", "management system", "portal",
            "platform", "dashboard", "full-stack", "full stack", "e-commerce",
        ],
        "roles": ["Software Developer", "Full Stack Developer", "Frontend Developer", "Backend Developer"],
        "reasoning": "Statement describes delivering a complete end-to-end software application.",
        "recommendation": "Clarify your specific role, architecture decisions, deployment status, and user impact.",
    },
    {
        "capability": "API Development",
        "type": "technical_capability",
        "triggers": [
            "rest", "restful", "api", "endpoint", "graphql", "webhook",
            "swagger", "openapi", "postman", "fastapi", "flask", "spring boot",
            "express", "django rest",
        ],
        "roles": ["Backend Developer", "Full Stack Developer", "Software Developer"],
        "reasoning": "Statement indicates designing, implementing, or consuming structured service APIs.",
        "recommendation": "Document API design conventions, error handling, auth, and latency/throughput metrics.",
    },
    {
        "capability": "Frontend Development",
        "type": "technical_capability",
        "triggers": [
            "react", "vue", "angular", "next.js", "html", "css", "tailwind",
            "ui", "ux", "responsive", "frontend", "front-end", "streamlit",
            "component", "interactive dashboard",
        ],
        "roles": ["Frontend Developer", "Full Stack Developer", "Software Developer"],
        "reasoning": "Statement demonstrates building user-facing interfaces or interactive views.",
        "recommendation": "Highlight accessibility, responsiveness, state management, and UX/load-time metrics.",
    },
    {
        "capability": "System Design",
        "type": "transferable_skill",
        "triggers": [
            "architecture", "scalable", "microservice", "distributed", "caching",
            "redis", "queue", "message broker", "load balancer", "modular",
            "design pattern", "multi-tier", "real-time", "websocket",
        ],
        "roles": ["Backend Developer", "Full Stack Developer", "DevOps Engineer", "Software Developer"],
        "reasoning": "Statement indicates thinking about component boundaries, scalability, or reliability.",
        "recommendation": "Add architecture trade-offs, bottlenecks solved, and scaling metrics.",
    },
    {
        "capability": "Problem Solving",
        "type": "transferable_skill",
        "triggers": [
            "solved", "debugged", "resolved", "troubleshoot", "root cause",
            "hackathon", "competitive programming", "leetcode", "algorithm",
            "optimized", "bottleneck", "reduced", "improved", "fixed",
        ],
        "roles": ["Software Developer", "Backend Developer", "Data Analyst", "Machine Learning Engineer"],
        "reasoning": "Statement shows diagnosing technical problems or improving outcomes systematically.",
        "recommendation": "Frame bullets using Problem → Approach → Measurable Result.",
    },
    {
        "capability": "Data Analysis",
        "type": "transferable_skill",
        "triggers": [
            "analysis", "analytics", "insights", "visualization", "dashboard",
            "matplotlib", "seaborn", "tableau", "power bi", "eda", "excel",
            "statistical", "kpi", "metrics", "reporting",
        ],
        "roles": ["Data Analyst", "Machine Learning Engineer", "Backend Developer"],
        "reasoning": "Statement suggests deriving insights or tracking metrics from data.",
        "recommendation": "State what decisions or outcomes your analysis enabled.",
    },
    {
        "capability": "Machine Learning",
        "type": "technical_capability",
        "triggers": [
            "machine learning", "deep learning", "neural network", "model",
            "trained", "bert", "transformer", "classification", "regression",
            "clustering", "recommendation", "nlp", "computer vision",
            "scikit-learn", "pytorch", "tensorflow", "xgboost", "accuracy", "f1",
        ],
        "roles": ["Machine Learning Engineer", "Data Analyst", "Software Developer"],
        "reasoning": "Statement describes building, training, or evaluating predictive/AI models.",
        "recommendation": "Specify dataset size, validation split, baseline comparison, and evaluation metrics.",
    },
    {
        "capability": "Testing & Debugging",
        "type": "transferable_skill",
        "triggers": [
            "pytest", "unittest", "junit", "jest", "cypress", "selenium",
            "unit test", "integration test", "tdd", "qa", "test coverage",
            "bug fix", "debugging",
        ],
        "roles": ["Software Developer", "Backend Developer", "Frontend Developer", "DevOps Engineer"],
        "reasoning": "Statement indicates commitment to software verification and quality assurance.",
        "recommendation": "Include coverage percentage, test types written, or bugs prevented.",
    },
    {
        "capability": "Technical Documentation",
        "type": "transferable_skill",
        "triggers": [
            "documentation", "readme", "documented", "api docs", "openapi",
            "swagger", "technical writing", "wiki", "runbook", "user guide",
            "specification", "report",
        ],
        "roles": ["Software Developer", "DevOps Engineer", "Backend Developer", "Data Analyst"],
        "reasoning": "Statement implies communicating technical designs or workflows clearly in writing.",
        "recommendation": "Link to public documentation samples or describe onboarding/support impact.",
    },
    {
        "capability": "Collaboration",
        "type": "transferable_skill",
        "triggers": [
            "collaborated", "team of", "cross-functional", "agile", "scrum",
            "code review", "pair programming", "mentored", "coordinated",
            "open-source", "pull request", "sprint", "stakeholder", "led a team",
        ],
        "roles": ["Software Developer", "Full Stack Developer", "Backend Developer", "Frontend Developer", "DevOps Engineer"],
        "reasoning": "Statement shows working effectively with peers, teams, or stakeholders.",
        "recommendation": "Specify team size, your contribution, and delivery outcomes.",
    },
    {
        "capability": "Process Optimization",
        "type": "transferable_skill",
        "triggers": [
            "optimized", "streamlined", "reduced latency", "reduced time",
            "improved performance", "caching", "faster", "efficiency",
            "cost reduction", "automated reporting", "scaled",
        ],
        "roles": ["DevOps Engineer", "Backend Developer", "Data Analyst", "Software Developer"],
        "reasoning": "Statement highlights improving speed, efficiency, or resource utilization.",
        "recommendation": "Add before/after numbers where accurate (e.g., latency or build time).",
    },
    {
        "capability": "CI/CD Pipelines",
        "type": "technical_capability",
        "triggers": [
            "ci/cd", "github actions", "gitlab ci", "jenkins", "deployment pipeline",
            "docker", "kubernetes", "terraform", "vercel", "netlify", "aws",
            "azure", "gcp", "render", "heroku", "deployed",
        ],
        "roles": ["DevOps Engineer", "Full Stack Developer", "Backend Developer"],
        "reasoning": "Statement references automated build, containerization, or cloud deployment workflows.",
        "recommendation": "Detail deployment frequency, rollback strategy, or environment setup.",
    },
]


# Adjacent technology transfer map: shows how experience in one technology
# transfers conceptually to another (e.g., Java/Spring Boot → Python/Flask).
ADJACENT_TECH_GROUPS: Dict[str, List[str]] = {
    "backend_frameworks": [
        "django", "flask", "fastapi", "spring boot", "spring", "express",
        "node.js", "nest.js", "asp.net", ".net", "ruby on rails", "gin", "laravel",
    ],
    "frontend_frameworks": [
        "react", "next.js", "vue", "angular", "svelte", "nuxt",
    ],
    "relational_databases": [
        "sql", "postgresql", "mysql", "sqlite", "oracle", "sql server", "mariadb",
    ],
    "nosql_databases": [
        "mongodb", "dynamodb", "firestore", "cassandra", "redis",
    ],
    "oop_backend_languages": [
        "python", "java", "c#", "go", "kotlin", "typescript", "javascript", "ruby",
    ],
    "ml_frameworks": [
        "scikit-learn", "pytorch", "tensorflow", "keras", "xgboost", "lightgbm", "hugging face",
    ],
    "cloud_platforms": [
        "aws", "gcp", "azure", "digitalocean", "render", "vercel", "heroku",
    ],
    "container_orchestration": [
        "docker", "kubernetes", "docker compose", "helm", "podman",
    ],
    "ci_cd_tools": [
        "github actions", "gitlab ci", "jenkins", "circleci", "travis ci",
    ],
    "testing_frameworks": [
        "pytest", "unittest", "junit", "jest", "mocha", "cypress", "playwright", "selenium",
    ],
}


def find_adjacent_technologies(target_skill: str, candidate_skills: List[str]) -> List[str]:
    """Return candidate skills that live in the same ecosystem family as ``target_skill``."""
    target = target_skill.strip().lower()
    cand_lower = {s.strip().lower(): s for s in candidate_skills if s and s.strip()}
    adjacent: List[str] = []
    for members in ADJACENT_TECH_GROUPS.values():
        if target in members:
            for member in members:
                if member != target and member in cand_lower:
                    label = cand_lower[member]
                    if label not in adjacent:
                        adjacent.append(label)
    return adjacent


def list_target_roles() -> List[Dict]:
    return [
        {
            "role": role,
            "description": meta["description"],
            "core_capabilities": meta["core_capabilities"],
            "expected_skills": meta["expected_skills"],
        }
        for role, meta in TARGET_ROLES.items()
    ]
