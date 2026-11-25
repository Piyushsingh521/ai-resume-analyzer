"""Validate Phase 1 assets locally; no model downloads or network calls."""
import csv
import json
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'summary', 'education', 'experience', 'skills', 'projects',
          'certifications', 'awards', 'contact', 'other'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def validate():
    config = yaml.safe_load((ROOT / 'config/config.yaml').read_text(encoding='utf-8'))
    require(config['app']['local_only'] is True, 'Application must run locally.')
    weights = config['ats']['weights']
    require(all(isinstance(w, (int, float)) and 0 <= w <= 1 for w in weights.values()), 'Invalid ATS weights.')
    require(abs(sum(weights.values()) - 1) < 1e-9, 'ATS weights must sum to one.')
    require(len(config['ats']['feature_names']) == len(set(config['ats']['feature_names'])) == 8,
            'ATS model requires eight distinct features.')
    for key in ['section_classifier', 'tfidf_vectorizer', 'ats_regressor']:
        target = (ROOT / config['models'][key]).resolve()
        require(target.is_relative_to(ROOT), 'Model path must stay inside project.')
        require(target.parent.is_dir(), f'Missing model directory: {target.parent}')
    with (ROOT / 'data/training/resume_sections.csv').open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == ['text', 'label'], 'Section CSV schema mismatch.')
        rows = list(reader)
    counts = Counter(row['label'] for row in rows)
    require(set(counts) == LABELS, 'Missing or unexpected section labels.')
    require(len(rows) >= 500 and min(counts.values()) >= 50, 'Insufficient section examples.')
    texts = [row['text'].strip().casefold() for row in rows]
    require(all(texts) and len(texts) == len(set(texts)), 'Blank or duplicate section examples.')
    skills = load_json('data/training/skills_database.json')
    require(set(skills) == {'technical', 'soft', 'tools'}, 'Unexpected skills categories.')
    for name, values in skills.items():
        require(isinstance(values, list) and all(isinstance(s, str) and s.strip() for s in values), f'Invalid {name} list.')
    all_skills = [s.casefold() for values in skills.values() for s in values]
    require(len(all_skills) == len(set(all_skills)), 'Duplicate skills.')
    verbs = load_json('data/training/action_verbs.json')
    require(len(verbs) >= 80 and len(verbs) == len(set(verbs)), 'Invalid verb inventory.')
    require(all(v.isalpha() and v == v.lower() for v in verbs), 'Verbs must be lowercase words.')
    keywords = load_json('data/training/ats_keywords.json')
    require(len(keywords) >= 4 and all(isinstance(v, list) and v for v in keywords.values()), 'Invalid industry keywords.')
    bank = load_json('data/interview/common_questions.json')
    questions = []
    for category, items in bank.items():
        for item in items:
            require(set(item) >= {'question', 'category', 'difficulty', 'tip'}, 'Incomplete question record.')
            require(item['category'] == category, 'Question category mismatch.')
            require(item['difficulty'] in {'Easy', 'Medium', 'Hard'}, 'Invalid question difficulty.')
            require(all(isinstance(item[k], str) and item[k].strip() for k in ['question', 'tip']), 'Blank question or tip.')
            questions.append(item['question'].casefold())
    require(len(questions) >= 200 and len(questions) == len(set(questions)), 'Insufficient or duplicate interview questions.')
    require(set(load_json('data/interview/answer_templates.json')['STAR']) == {'situation', 'task', 'action', 'result'}, 'Incomplete STAR template.')
    return {'section_examples': len(rows), 'labels': dict(counts),
            'skills': len(all_skills), 'action_verbs': len(verbs), 'questions': len(questions)}


if __name__ == '__main__':
    print(json.dumps(validate(), indent=2))
