"""Pairwise TF-IDF cosine similarity with ranked keyword overlap."""
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from nlp.keyword_extractor import make_vectorizer
from nlp.preprocessor import tokenize


class SimilarityEngine:
    def compute_similarity(self, resume_text: str, jd_text: str) -> dict:
        result = dict(similarity_score=0.0, jd_term_coverage=0.0, matched_keywords=[], missing_keywords=[],
                      resume_top_terms=[], jd_top_terms=[])
        if not any(w not in ENGLISH_STOP_WORDS for w in tokenize(resume_text + "\n" + jd_text)):
            return result
        vectorizer = make_vectorizer()
        matrix = vectorizer.fit_transform([resume_text, jd_text])
        names = vectorizer.get_feature_names_out()
        resume, jd = matrix.toarray()

        def ranked(values):
            return sorted((i for i, value in enumerate(values) if value > 0),
                          key=lambda i: (-values[i], names[i]))

        def terms(indices, scores):
            return [(str(names[i]), float(scores[i])) for i in indices]

        jd_order = ranked(jd)
        # Coverage uses the JD vocabulary and counts each JD term once.
        # Pair-fitted IDF would give greater weight to terms absent from the resume.
        matched_count = sum(resume[i] > 0 for i in jd_order)
        result.update(
            similarity_score=round(100 * float(cosine_similarity(matrix[:1], matrix[1:])[0, 0]), 2),
            jd_term_coverage=round(100 * matched_count / len(jd_order), 2) if jd_order else 0.0,
            matched_keywords=terms([i for i in jd_order if resume[i] > 0][:20], jd),
            missing_keywords=terms([i for i in jd_order if resume[i] == 0][:20], jd),
            resume_top_terms=terms(ranked(resume)[:15], resume),
            jd_top_terms=terms(jd_order[:15], jd),
        )
        return result
