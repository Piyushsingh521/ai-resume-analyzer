"""Reproduce the curated/synthetic seed files without network access.

Section variants share templates: split by template family for model evaluation.
This is a starter taxonomy, not the proposed 2,000-skill production corpus.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_json(relative, value):
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


SKILLS = {
    'technical': '''Python|Java|JavaScript|TypeScript|C|C++|C#|Go|Rust|Ruby|PHP|Swift|Kotlin|R|MATLAB|Scala|Perl|Bash|PowerShell|SQL|HTML|CSS|Sass|React|Angular|Vue.js|Svelte|Next.js|Node.js|Express.js|Django|Flask|FastAPI|Spring Boot|ASP.NET|Ruby on Rails|Laravel|REST APIs|GraphQL|gRPC|WebSockets|Microservices|Object-oriented programming|Functional programming|Data structures|Algorithms|Dynamic programming|Design patterns|System design|Distributed systems|Concurrency|Multithreading|Asynchronous programming|Memory management|Unit testing|Integration testing|End-to-end testing|Test-driven development|Behavior-driven development|Regression testing|Performance testing|Accessibility testing|API testing|Database design|Data modeling|Normalization|Indexing|Query optimization|Transactions|PostgreSQL|MySQL|SQLite|MongoDB|Redis|Elasticsearch|Cassandra|DynamoDB|Neo4j|Oracle Database|SQL Server|Snowflake|BigQuery|Redshift|Databricks|Data warehousing|ETL|ELT|Data pipelines|Data cleaning|Data visualization|Statistical analysis|Probability|Linear algebra|Calculus|Hypothesis testing|A/B testing|Regression analysis|Classification|Clustering|Dimensionality reduction|Feature engineering|Model evaluation|Cross-validation|Hyperparameter tuning|Machine learning|Deep learning|Natural language processing|Computer vision|Time series analysis|Recommendation systems|Reinforcement learning|Transfer learning|Neural networks|Convolutional neural networks|Recurrent neural networks|Transformers|Word embeddings|TF-IDF|Support vector machines|Random forests|Gradient boosting|Decision trees|Logistic regression|Linear regression|K-means|Principal component analysis|Bayesian inference|MLOps|Model deployment|Model monitoring|Data governance|Data quality|Data privacy|Cybersecurity|Network security|Application security|Penetration testing|Threat modeling|Cryptography|Authentication|Authorization|OAuth|OpenID Connect|JWT|TLS|Public key infrastructure|Secure coding|Incident response|Vulnerability assessment|Risk assessment|Cloud computing|Serverless computing|Containerization|Infrastructure as code|Continuous integration|Continuous delivery|Site reliability engineering|Observability|Load balancing|Caching|Message queues|Event-driven architecture|Linux administration|Windows administration|TCP/IP|DNS|HTTP|DHCP|Routing|Subnetting|Virtualization|Embedded systems|Internet of Things|Robotics|Digital signal processing|Control systems|Circuit design|PCB design|VLSI|Verilog|VHDL|FPGA|CAD|Finite element analysis|Thermodynamics|Fluid mechanics|Manufacturing|Quality assurance|Lean manufacturing|Six Sigma|Supply chain management|Inventory management|Operations research|Financial modeling|Financial analysis|Accounting|Bookkeeping|Budgeting|Forecasting|Valuation|Auditing|Taxation|Risk management|Portfolio management|Marketing analytics|Search engine optimization|Search engine marketing|Content marketing|Email marketing|Social media marketing|Conversion optimization|Market research|Customer segmentation|Product management|Product strategy|User research|Interaction design|Visual design|Prototyping|Wireframing|Usability testing|Information architecture|Technical writing|Requirements analysis|Business analysis|Agile|Scrum|Kanban|Project management|Program management'''.split('|'),
    'soft': '''Communication|Teamwork|Leadership|Problem solving|Critical thinking|Analytical thinking|Creativity|Adaptability|Time management|Conflict resolution|Negotiation|Public speaking|Presentation|Active listening|Empathy|Mentoring|Coaching|Collaboration|Decision making|Attention to detail|Accountability|Stakeholder management|Customer service|Resilience|Prioritization|Planning|Organization|Facilitation|Delegation|Persuasion|Interpersonal skills|Cross-functional collaboration|Written communication|Verbal communication|Learning agility|Resourcefulness|Initiative|Ethical judgment|Cultural awareness|Strategic thinking'''.split('|'),
    'tools': '''Git|GitHub|GitLab|Bitbucket|Docker|Kubernetes|Terraform|Ansible|Jenkins|GitHub Actions|CircleCI|Argo CD|Helm|Vagrant|Packer|AWS|Azure|Google Cloud|Amazon EC2|Amazon S3|AWS Lambda|Amazon RDS|Amazon ECS|Amazon EKS|Azure Functions|Azure DevOps|Google Cloud Run|Google Kubernetes Engine|Firebase|Heroku|Vercel|Netlify|Nginx|Apache HTTP Server|Apache Kafka|RabbitMQ|Apache Spark|Apache Hadoop|Apache Airflow|dbt|Pandas|NumPy|SciPy|scikit-learn|TensorFlow|PyTorch|Keras|XGBoost|LightGBM|CatBoost|spaCy|NLTK|OpenCV|Tesseract|Vosk|Jupyter|Matplotlib|Seaborn|Plotly|Streamlit|Dash|Tableau|Power BI|Looker|Excel|Google Sheets|SAS|SPSS|Stata|RStudio|MLflow|DVC|BentoML|ONNX|Prometheus|Grafana|Datadog|Splunk|OpenTelemetry|Sentry|Postman|Insomnia|Swagger|pytest|unittest|Jest|Vitest|Mocha|Cypress|Playwright|Selenium|JUnit|TestNG|Mockito|JMeter|Locust|k6|SonarQube|ESLint|Prettier|Ruff|Black|mypy|VS Code|IntelliJ IDEA|PyCharm|Eclipse|Android Studio|Xcode|Figma|Sketch|Adobe XD|Photoshop|Illustrator|InDesign|Canva|Blender|Unity|Unreal Engine|AutoCAD|SolidWorks|CATIA|ANSYS|Simulink|Altium Designer|KiCad|Jira|Confluence|Trello|Asana|Notion|Slack|Microsoft Teams|Salesforce|HubSpot|Zendesk|ServiceNow|SAP|Oracle ERP|QuickBooks|Tally|Google Analytics|Google Ads|Search Console|Semrush|Ahrefs|Mailchimp|Hootsuite|Buffer|WordPress|Shopify|Webflow|Wireshark|Nmap|Burp Suite|Metasploit|Nessus|Trivy|Snyk|Vault|Keycloak|Okta'''.split('|'),
}

SECTION_TEMPLATES = {
    'summary': [
        '{role} with experience delivering reliable {area} solutions.',
        'Results-oriented {role} focused on maintainable {area} systems.',
        'Seeking a {role} position applying practical {area} expertise.',
        'Professional profile: {role} combining technical depth and teamwork.',
        'Career objective: contribute as a {role} on a collaborative team.',
        'Detail-oriented {role} passionate about solving {area} challenges.',
    ],
    'education': [
        'Bachelor of Technology in {area}, Example University, class of {year}.',
        'Master of Science in {area}, Sample Institute, graduated {year}.',
        'Academic qualifications: diploma in {area}, completed {year}.',
        'Relevant coursework: {area}, mathematics and statistics.',
        'Education: studied {area} at Demonstration College, {year}.',
        'Honours degree in {area}; final dissertation submitted in {year}.',
    ],
    'experience': [
        '{role} at Example Systems, {year}-present; delivered {area} services.',
        'Work history: {role}, Sample Company; improved {area} workflows.',
        'Employed as {role}; collaborated with clients on {area} delivery.',
        'Professional experience: managed {area} operations as a {role}.',
        'Internship at Demo Labs: supported the {area} team in {year}.',
        'Promoted to {role} after streamlining {area} processes for customers.',
    ],
    'skills': [
        'Technical skills: {stack}.',
        'Core competencies: {stack}; problem solving and communication.',
        'Tools and technologies: {stack}.',
        'Proficient in {stack}, with practical debugging skills.',
        'Programming and frameworks: {stack}.',
        'Skill set includes {stack} and collaborative development.',
    ],
    'projects': [
        'Personal project: built a {area} dashboard using {stack}.',
        'Capstone project: designed a {area} prototype in {year}.',
        'Portfolio: developed an open-source {area} application.',
        'Academic project: implemented a {area} simulator with automated tests.',
        'Side project: created a {area} tracker; code available on GitHub.',
        'Project showcase: deployed a demonstration {area} service using {stack}.',
    ],
    'certifications': [
        'Certification: {credential}, earned in {year}.',
        'Professional certificate in {area}, Example Learning, {year}.',
        'Completed accredited training and passed the {credential} examination.',
        'Licenses and certifications: {credential}.',
        'Credential awarded: {credential}, valid from {year}.',
        'Certified practitioner in {area}; credential verification on request.',
    ],
    'awards': [
        'Winner of the university {area} competition in {year}.',
        'Awards: outstanding {role} recognition, {year}.',
        'Received a merit scholarship for excellence in {area}.',
        'Honors: first place in a national {area} hackathon.',
        'Recognized with the team excellence award for {area} innovation.',
        'Awarded a gold medal for the {area} challenge, {year}.',
    ],
    'contact': [
        'candidate{index}@example.com | +1 202-555-{phone}',
        'Contact: candidate{index}@example.com; linkedin.com/in/demo{index}',
        'GitHub: github.com/example{index} | Portfolio: example.com/demo{index}',
        'Email candidate{index}@example.org for correspondence.',
        'Phone: +1 202-555-{phone}; location: Example City.',
        'Reach me at candidate{index}@example.net or linkedin.com/in/sample{index}.',
    ],
    'other': [
        'Hobbies include hiking, photography and reading fiction; entry {index}.',
        'References available on request; reference list {index}.',
        'Languages spoken: English and Hindi; language profile {index}.',
        'Availability: open to relocation after notice period {index}.',
        'Volunteer interests: community gardening and animal welfare; group {index}.',
        'I declare that the information provided is accurate; declaration {index}.',
    ],
}

DOMAINS = [
    ('software engineer', 'software engineering', 'Python, Django, PostgreSQL', 'AWS Certified Developer'),
    ('data analyst', 'data analytics', 'SQL, Excel, Tableau', 'Microsoft Power BI Data Analyst'),
    ('frontend developer', 'web development', 'JavaScript, React, CSS', 'Meta Front-End Developer'),
    ('ML engineer', 'machine learning', 'Python, scikit-learn, NumPy', 'Google Professional Machine Learning Engineer'),
    ('DevOps engineer', 'cloud infrastructure', 'Docker, Kubernetes, Terraform', 'Certified Kubernetes Administrator'),
    ('security analyst', 'cybersecurity', 'Linux, Wireshark, Nmap', 'CompTIA Security+'),
    ('financial analyst', 'financial modeling', 'Excel, SQL, Power BI', 'CFA Level I'),
    ('marketing analyst', 'digital marketing', 'Google Analytics, Excel, HubSpot', 'Google Analytics Certification'),
    ('QA engineer', 'software testing', 'pytest, Selenium, Postman', 'ISTQB Certified Tester'),
    ('product designer', 'interaction design', 'Figma, Sketch, Adobe XD', 'Google UX Design Certificate'),
]


def main():
    for directory in ['models/training', 'models/trained', 'data/uploads', 'output',
                      'modules', 'nlp', 'utils', 'ui/pages', 'ui/components', 'tests']:
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    write_json('data/training/skills_database.json', SKILLS)
    write_json('data/training/action_verbs.json', sorted(set('''achieved accelerated accomplished adapted administered advanced advised analyzed architected assembled assessed audited automated balanced boosted built calculated coached collaborated communicated compiled completed configured consolidated constructed coordinated created debugged decreased defined delegated delivered deployed designed detected developed directed documented drove educated eliminated enabled engineered enhanced established evaluated executed expanded facilitated forecasted founded generated guided implemented improved increased influenced initiated innovated inspected installed integrated introduced investigated launched led maintained managed measured mentored migrated modeled modernized monitored negotiated operated optimized organized overhauled planned presented prioritized produced programmed proposed prototyped published redesigned reduced refactored researched resolved restored reviewed scaled scheduled secured simplified solved spearheaded standardized streamlined strengthened supervised supported tested trained transformed translated troubleshot validated verified'''.split())))
    write_json('data/training/ats_keywords.json', {
        'software': ['software development', 'REST APIs', 'testing', 'Git', 'Agile', 'CI/CD', 'system design'],
        'data_science': ['Python', 'SQL', 'machine learning', 'statistics', 'feature engineering', 'model evaluation'],
        'cloud': ['AWS', 'Azure', 'Docker', 'Kubernetes', 'Terraform', 'monitoring', 'incident response'],
        'security': ['risk assessment', 'threat modeling', 'vulnerability assessment', 'network security', 'incident response'],
        'marketing': ['SEO', 'campaign management', 'market research', 'conversion optimization', 'Google Analytics'],
        'finance': ['financial analysis', 'budgeting', 'forecasting', 'valuation', 'accounting', 'risk management'],
        'design': ['user research', 'prototyping', 'wireframing', 'usability testing', 'accessibility', 'Figma'],
        'management': ['stakeholder management', 'leadership', 'planning', 'resource allocation', 'Agile', 'communication'],
    })
    with (ROOT / 'data/training/resume_sections.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['text', 'label'])
        writer.writeheader()
        for label, templates in SECTION_TEMPLATES.items():
            for family, template in enumerate(templates):
                for i, (role, area, stack, credential) in enumerate(DOMAINS):
                    writer.writerow({'label': label, 'text': template.format(
                        role=role, area=area, stack=stack, credential=credential,
                        year=2015+i, index=family*10+i+1, phone=f'{100+i:04d}')})
    bank = {'Technical': [], 'Behavioral': [], 'Situational': [], 'Resume-Specific': []}
    topics = ['Python', 'SQL', 'JavaScript', 'React', 'REST APIs', 'Git', 'Docker',
              'Kubernetes', 'AWS', 'Linux', 'data structures', 'algorithms',
              'machine learning', 'statistics', 'testing', 'system design',
              'network security', 'data pipelines', 'accessibility', 'database transactions']
    prompts = [
        ('Explain a core concept in {topic} and demonstrate it with an example.', 'Easy'),
        ('Describe a practical problem you solved using {topic}.', 'Medium'),
        ('How would you diagnose a failure in a solution involving {topic}?', 'Medium'),
        ('What tradeoffs would you evaluate when choosing {topic} for a project?', 'Hard'),
        ('How would you test and measure the reliability of a solution using {topic}?', 'Hard'),
    ]
    for topic in topics:
        for prompt, difficulty in prompts:
            bank['Technical'].append({'question': prompt.format(topic=topic), 'category': 'Technical',
                'difficulty': difficulty, 'skill': topic,
                'tip': 'Explain the concept, a concrete example, tradeoffs, and how you would verify the outcome.'})
    situations = ['a missed deadline', 'a disagreement with a teammate', 'an ambiguous requirement',
                  'a production incident', 'critical feedback', 'a failed experiment',
                  'a difficult stakeholder', 'competing priorities', 'an unfamiliar tool',
                  'a team member needing help', 'a change in project scope', 'a quality issue',
                  'limited resources', 'a communication breakdown', 'a security concern',
                  'a technical debt decision', 'a customer complaint', 'an estimation error',
                  'a handover between teams', 'an unexpected dependency']
    for situation in situations:
        for prompt in ['Tell me about a time you handled {s}.', 'What did you learn from dealing with {s}?']:
            bank['Behavioral'].append({'question': prompt.format(s=situation), 'category': 'Behavioral',
                'difficulty': 'Medium', 'tip': 'Use a truthful STAR example and explain your own contribution.'})
        for prompt in ['How would you respond to {s} during your first month?', 'How would you prioritize actions when facing {s}?']:
            bank['Situational'].append({'question': prompt.format(s=situation), 'category': 'Situational',
                'difficulty': 'Medium', 'tip': 'Clarify constraints, compare options, and explain your next action.'})
    aspects = ['your most recent project', 'your internship', 'your academic coursework',
               'a skill listed on your resume', 'your portfolio', 'your final-year project',
               'your leadership experience', 'your volunteer work', 'your certification',
               'a measurable achievement', 'a collaboration example', 'your career objective']
    for aspect in aspects:
        for prompt in ['Walk me through {a} and your personal contribution.',
                       'What evidence from {a} demonstrates your readiness for this role?']:
            bank['Resume-Specific'].append({'question': prompt.format(a=aspect), 'category': 'Resume-Specific',
                'difficulty': 'Medium', 'tip': 'Only discuss experience you actually have; say when an example does not apply.'})
    write_json('data/interview/common_questions.json', bank)
    write_json('data/interview/answer_templates.json', {
        'STAR': {'situation': 'Describe the context briefly.', 'task': 'State your responsibility and goal.',
                 'action': 'Explain the actions you personally took.', 'result': 'Describe the actual outcome; use verified metrics only.'},
        'technical': ['Definition', 'Example', 'Tradeoffs', 'Verification'],
    })
    print('Seed files written: 540 section examples and 204 interview questions.')


if __name__ == '__main__':
    main()
